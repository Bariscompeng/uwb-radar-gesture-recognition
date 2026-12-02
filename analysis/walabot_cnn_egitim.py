# -*- coding: utf-8 -*-
"""
walabot_cnn_egitim.py — CNN ve RandomForest karşılaştırmalı değerlendirme
=========================================================================
ÖZELLİKLER:
  - Çok katılımcılı veri setini otomatik tarar (dataset/ altında K01, K02...)
  - İki model: RandomForest (mevcut baseline) ve hafif 3D CNN
  - İki değerlendirme: 5-fold stratified CV + LOSO (kişiden bağımsız)
  - Veri artırma (sadece eğitim katında): ayna simetrisi, zaman esnetme,
    gürültü ekleme — doğru yerde, sızıntı olmadan
  - Sonuçları Studio panosuna kaydedebilir (--kaydet)

KULLANIM:
    python walabot_cnn_egitim.py --dataset dataset
    python walabot_cnn_egitim.py --dataset dataset --kaydet
    python walabot_cnn_egitim.py --dataset dataset --loso   (çok katılımcılı)
    python walabot_cnn_egitim.py --dataset dataset --loso --augment

GEREKLİ:
    pip install torch scikit-learn numpy
    (PyTorch yoksa: pip install torch --index-url https://download.pytorch.org/whl/cpu)
"""

import os
import glob
import json
import argparse
from datetime import datetime

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[UYARI] PyTorch yok — sadece RandomForest çalışır.")
    print("  Kurmak için: pip install torch")

NAMES = {1: "push", 2: "pull", 3: "swipe_right", 4: "swipe_left",
         5: "wave", 6: "circle", 7: "idle"}


# ================================================================== VERİ
def load(root):
    """Tüm katılımcı klasörlerini tarar, kişi başına ayırır."""
    kisiler = {}  # kisi_id -> [(X, y, dosya_adi), ...]
    for f in sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True)):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        if meta.get("mock"):
            continue
        kisi = meta.get("kisi_id", "K01")
        if kisi not in kisiler:
            kisiler[kisi] = []
        kisiler[kisi].append((d["X"], d["y"], os.path.basename(f)))
    if not kisiler:
        raise SystemExit(f"'{root}' altında veri yok.")

    # birleştir
    Xs_all, ys_all, kisi_ids = [], [], []
    for kisi in sorted(kisiler.keys()):
        for X, y, _ in kisiler[kisi]:
            Xs_all.append(X)
            ys_all.append(y)
            kisi_ids.extend([kisi] * len(y))
    X = np.concatenate(Xs_all)
    y = np.concatenate(ys_all)
    kisi_ids = np.array(kisi_ids)
    return X, y, kisi_ids


# ================================================================== ÖZNİTELİK (RF için)
def traj(sample, keep=0.10):
    T, H, W = sample.shape
    ri = np.arange(H, dtype=np.float32)
    pi = np.arange(W, dtype=np.float32)
    cr = np.full(T, np.nan, np.float32)
    cp = np.full(T, np.nan, np.float32)
    k = max(4, int(H * W * keep))
    for t in range(T):
        fr = sample[t]
        pk = fr.max()
        if pk < 0.05:
            continue
        thr = np.partition(fr.ravel(), -k)[-k]
        m = fr >= max(thr, 0.3 * pk)
        w = fr * m
        s = w.sum()
        if s < 1e-6:
            continue
        cr[t] = (w.sum(axis=1) * ri).sum() / s
        cp[t] = (w.sum(axis=0) * pi).sum() / s
    for arr, mid in ((cr, H / 2), (cp, W / 2)):
        ok = ~np.isnan(arr)
        if ok.sum() == 0:
            arr[:] = mid
        else:
            arr[:] = np.interp(np.arange(T), np.flatnonzero(ok), arr[ok])
    en = np.concatenate([[0.0], np.abs(np.diff(sample, axis=0)).mean(axis=(1, 2))])
    return cr, cp, en


def extract_features(X):
    rows = []
    for i in range(len(X)):
        cr, cp, en = traj(X[i])
        f = {}
        for s, p in ((cr, "R"), (cp, "PHI"), (en, "E")):
            n = len(s)
            t = np.arange(n, dtype=np.float32)
            slope = np.polyfit(t, s, 1)[0] if s.std() > 1e-9 else 0.0
            d = np.diff(s)
            zc = int(np.sum(np.sign(d[:-1]) != np.sign(d[1:])))
            q = max(2, n // 4)
            f.update({f"{p}_mean": float(s.mean()), f"{p}_std": float(s.std()),
                      f"{p}_slope": float(slope), f"{p}_range": float(np.ptp(s)),
                      f"{p}_net": float(s[-q:].mean() - s[:q].mean()),
                      f"{p}_zc": float(zc)})
        f["R_vs_PHI"] = f["R_range"] / (f["PHI_range"] + 1e-6)
        f["toplam_enerji"] = float(en.sum())
        rows.append(list(f.values()))
    return np.array(rows, np.float32)


# ================================================================== VERİ ARTIRMA
def augment_batch(X_batch, y_batch, rng=None):
    """Eğitim katında veri artırma (ayna + zaman esnetme + gürültü).
    SADECE eğitim setinde çağrılır, test setine DOKUNULMAZ."""
    if rng is None:
        rng = np.random.default_rng()
    aug_X, aug_y = [X_batch], [y_batch]

    for i in range(len(X_batch)):
        x = X_batch[i]  # (T, H, W)

        # 1) Ayna simetrisi (Phi eksenini çevir)
        #    swipe_right <-> swipe_left etiketlerini de değiştir
        xm = x[:, :, ::-1].copy()
        ym = y_batch[i]
        if ym == 3:
            ym = 4  # swipe_right -> swipe_left
        elif ym == 4:
            ym = 3
        aug_X.append(xm[np.newaxis])
        aug_y.append(np.array([ym]))

        # 2) Zaman esnetme (%85-%115 hız)
        scale = rng.uniform(0.85, 1.15)
        T = x.shape[0]
        new_T = max(10, int(T * scale))
        idx = np.linspace(0, T - 1, new_T).astype(int)
        xs = x[idx]
        # 30 kareye geri getir (kırp veya pad)
        if len(xs) >= 30:
            xs = xs[:30]
        else:
            pad = np.zeros((30 - len(xs), x.shape[1], x.shape[2]), dtype=x.dtype)
            xs = np.concatenate([xs, pad])
        aug_X.append(xs[np.newaxis])
        aug_y.append(np.array([y_batch[i]]))

        # 3) Gürültü
        xn = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
        xn = np.clip(xn, 0, 1)
        aug_X.append(xn[np.newaxis])
        aug_y.append(np.array([y_batch[i]]))

    return np.concatenate(aug_X), np.concatenate(aug_y)


# ================================================================== CNN MODELİ
if HAS_TORCH:
    class GestureCNN(nn.Module):
        """Hafif 3D CNN — (batch, 1, 30, 21, 19) girdisi alır.
        ~15K parametre, küçük veri için tasarlandı."""

        def __init__(self, n_classes=7):
            super().__init__()
            # 3D conv blokları: zaman + mekan birlikte
            self.features = nn.Sequential(
                # (1, 30, 21, 19) -> (16, 15, 10, 9)
                nn.Conv3d(1, 16, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=1),
                nn.BatchNorm3d(16),
                nn.ReLU(),
                nn.Dropout3d(0.2),
                # (16, 15, 10, 9) -> (32, 7, 5, 4)
                nn.Conv3d(16, 32, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=1),
                nn.BatchNorm3d(32),
                nn.ReLU(),
                nn.Dropout3d(0.3),
                # (32, 7, 5, 4) -> (64, 3, 2, 2)
                nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=1),
                nn.BatchNorm3d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool3d((1, 1, 1)),  # (64, 1, 1, 1)
            )
            self.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(64, n_classes),
            )

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            return self.classifier(x)

    def count_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ================================================================== EĞİTİM
def train_cnn(X_train, y_train, X_test, y_test, n_classes=7,
              epochs=60, lr=1e-3, batch_size=32, augment=False, verbose=False):
    """Tek bir fold için CNN eğit ve test doğruluğunu döndür."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # veri artırma (sadece eğitim)
    if augment:
        X_train, y_train = augment_batch(X_train, y_train)

    # etiketleri 0-tabanlı yap
    labels_sorted = sorted(set(y_train.tolist()) | set(y_test.tolist()))
    label_map = {l: i for i, l in enumerate(labels_sorted)}
    y_tr = np.array([label_map[v] for v in y_train])
    y_te = np.array([label_map[v] for v in y_test])

    # tensörlere çevir: (N, 1, 30, 21, 19)
    X_tr_t = torch.from_numpy(X_train[:, np.newaxis]).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_te_t = torch.from_numpy(X_test[:, np.newaxis]).float().to(device)

    ds = TensorDataset(X_tr_t, y_tr_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = GestureCNN(n_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.from_numpy(
            len(y_tr) / (n_classes * np.bincount(y_tr, minlength=n_classes).astype(np.float32) + 1e-6)
        ).float().to(device)
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        for xb, yb in dl:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if verbose and (epoch + 1) % 20 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(X_te_t).argmax(dim=1).cpu().numpy()
            acc = accuracy_score(y_te, pred)
            print(f"    epoch {epoch+1:3d} — test acc: {acc*100:.1f}%")
            model.train()

    model.eval()
    with torch.no_grad():
        pred = model(X_te_t).argmax(dim=1).cpu().numpy()

    # geri etiketle
    inv_map = {v: k for k, v in label_map.items()}
    pred_orig = np.array([inv_map[p] for p in pred])
    return pred_orig, model


# ================================================================== DEĞERLENDİRME
def eval_cv(X_raw, y, X_feat, n_splits=5, augment=False):
    """5-fold stratified CV: hem RF hem CNN."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    labels = sorted(np.unique(y).tolist())
    n_classes = len(labels)

    # --- RF ---
    print("\n  RandomForest (baseline)...")
    clf = RandomForestClassifier(n_estimators=500, random_state=0,
                                 class_weight="balanced", n_jobs=-1)
    pred_rf = cross_val_predict(clf, X_feat, y, cv=cv)
    acc_rf = accuracy_score(y, pred_rf)

    # --- CNN ---
    if HAS_TORCH:
        print("  CNN (3D Conv)...")
        pred_cnn = np.zeros_like(y)
        for fold, (tr_idx, te_idx) in enumerate(cv.split(X_feat, y)):
            print(f"    fold {fold+1}/{n_splits}...", end=" ", flush=True)
            p, _ = train_cnn(X_raw[tr_idx], y[tr_idx], X_raw[te_idx], y[te_idx],
                             n_classes=n_classes, augment=augment)
            pred_cnn[te_idx] = p
            acc_fold = accuracy_score(y[te_idx], p)
            print(f"{acc_fold*100:.1f}%")
        acc_cnn = accuracy_score(y, pred_cnn)
    else:
        pred_cnn = None
        acc_cnn = None

    return acc_rf, pred_rf, acc_cnn, pred_cnn


def eval_loso(X_raw, y, X_feat, kisi_ids, augment=False):
    """Leave-One-Subject-Out: her kişiyi sırayla test olarak ayır."""
    kisiler = sorted(np.unique(kisi_ids))
    if len(kisiler) < 2:
        print("  [!] LOSO için en az 2 katılımcı gerekli.")
        return None, None, None, None

    n_classes = len(np.unique(y))
    results_rf, results_cnn = [], []

    for kisi in kisiler:
        te_mask = kisi_ids == kisi
        tr_mask = ~te_mask
        X_tr_raw, y_tr = X_raw[tr_mask], y[tr_mask]
        X_te_raw, y_te = X_raw[te_mask], y[te_mask]
        X_tr_feat, X_te_feat = X_feat[tr_mask], X_feat[te_mask]

        # RF
        clf = RandomForestClassifier(n_estimators=500, random_state=0,
                                     class_weight="balanced", n_jobs=-1)
        clf.fit(X_tr_feat, y_tr)
        pred_rf = clf.predict(X_te_feat)
        acc_rf = accuracy_score(y_te, pred_rf)
        results_rf.append((kisi, acc_rf, len(y_te)))

        # CNN
        if HAS_TORCH:
            print(f"    LOSO test={kisi} (n={len(y_te)})...", end=" ", flush=True)
            pred_cnn, _ = train_cnn(X_tr_raw, y_tr, X_te_raw, y_te,
                                    n_classes=n_classes, augment=augment,
                                    epochs=80)
            acc_cnn = accuracy_score(y_te, pred_cnn)
            results_cnn.append((kisi, acc_cnn, len(y_te)))
            print(f"RF {acc_rf*100:.1f}% | CNN {acc_cnn*100:.1f}%")
        else:
            print(f"    LOSO test={kisi}: RF {acc_rf*100:.1f}%")

    return results_rf, results_cnn


def print_results(y, pred, label, n_classes_hint=None):
    labels = sorted(np.unique(np.concatenate([y, pred])).tolist())
    acc = accuracy_score(y, pred)
    cm = confusion_matrix(y, pred, labels=labels)
    print(f"\n  {label}: {acc*100:.1f}%")
    print(f"  {'':12s}", end="")
    for l in labels:
        print(f"{NAMES.get(l, str(l)):>10s}", end="")
    print(f"{'doğruluk':>10s}")
    for i, l in enumerate(labels):
        tot = cm[i].sum()
        d = cm[i][i] / tot if tot else 0
        print(f"  {NAMES.get(l, str(l)):12s}", end="")
        for j in range(len(labels)):
            v = cm[i][j]
            if i == j:
                print(f"\033[92m{v:10d}\033[0m", end="")
            elif v > 0:
                print(f"\033[93m{v:10d}\033[0m", end="")
            else:
                print(f"{v:10d}", end="")
        print(f"{d*100:9.1f}%")
    print(f"\n{classification_report(y, pred, labels=labels, target_names=[NAMES.get(l,str(l)) for l in labels], zero_division=0, digits=2)}")


# ================================================================== ANA
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--loso", action="store_true", help="Leave-One-Subject-Out değerlendirmesi")
    ap.add_argument("--augment", action="store_true", help="Eğitim katında veri artırma")
    ap.add_argument("--kaydet", action="store_true", help="Sonucu sonuclar/analizler.json'a yaz")
    ap.add_argument("--epochs", type=int, default=60, help="CNN eğitim epoch sayısı")
    ap.add_argument("--birlesik", action="store_true",
                    help="wave+circle -> tek sınıf (oscillatory), 6 sınıflı değerlendirme")
    args = ap.parse_args()

    X, y, kisi_ids = load(args.dataset)

    # [--birlesik] wave(5) ve circle(6) tek sınıfta birleştirilir.
    # Gerekçe: daire dikey düzlemde icra edildiğinden R-PHI kesitinde
    # wave ile ayrışmıyor (ölçüldü). Bkz. walabot_daire_oturum.py
    if args.birlesik:
        y = y.copy()
        y[y == 6] = 5
        NAMES[5] = "oscillatory"
        print("\n[BİRLEŞİK MOD] wave + circle -> 'oscillatory' (6 sınıf)")
    kisiler = sorted(np.unique(kisi_ids))
    print(f"\nVeri: X{X.shape}")
    print(f"Katılımcılar: {kisiler} ({len(kisiler)} kişi)")
    for k in sorted(np.unique(y)):
        print(f"  {NAMES[k]:12s}: {int((y==k).sum()):4d}")
    print(f"  {'TOPLAM':12s}: {len(y):4d}")

    # öznitelik çıkarımı (RF için)
    print("\nÖznitelikler çıkarılıyor...")
    X_feat = extract_features(X)
    print(f"Öznitelik matrisi: {X_feat.shape}")

    # CNN parametre sayısı
    if HAS_TORCH:
        tmp_model = GestureCNN(n_classes=len(np.unique(y)))
        print(f"CNN parametre sayısı: {count_params(tmp_model):,}")

    # ---- 5-fold CV ----
    print("\n" + "=" * 78)
    print("5-FOLD STRATIFIED ÇAPRAZ DOĞRULAMA")
    print("=" * 78)
    acc_rf, pred_rf, acc_cnn, pred_cnn = eval_cv(
        X, y, X_feat, augment=args.augment)

    print_results(y, pred_rf, "RandomForest (baseline)")
    if pred_cnn is not None:
        print_results(y, pred_cnn, "CNN (3D Conv)")

    print("\n" + "-" * 78)
    print("KARŞILAŞTIRMA (5-fold CV)")
    print("-" * 78)
    print(f"  RandomForest : {acc_rf*100:5.1f}%")
    if acc_cnn is not None:
        print(f"  CNN          : {acc_cnn*100:5.1f}%")
        fark = (acc_cnn - acc_rf) * 100
        print(f"  Fark         : {fark:+.1f} puan")
        if args.augment:
            print(f"  (veri artırma AÇIK — ayna + zaman esnetme + gürültü)")

    # ---- LOSO ----
    if args.loso and len(kisiler) >= 2:
        print("\n" + "=" * 78)
        print("LEAVE-ONE-SUBJECT-OUT (LOSO)")
        print("=" * 78)
        results_rf, results_cnn = eval_loso(
            X, y, X_feat, kisi_ids, augment=args.augment)

        if results_rf:
            print("\n  LOSO sonuçları:")
            print(f"  {'Kişi':>8s}{'n':>6s}{'RF':>10s}", end="")
            if results_cnn:
                print(f"{'CNN':>10s}", end="")
            print()
            for i, (kisi, acc, n) in enumerate(results_rf):
                print(f"  {kisi:>8s}{n:6d}{acc*100:9.1f}%", end="")
                if results_cnn:
                    print(f"{results_cnn[i][1]*100:9.1f}%", end="")
                print()
            mean_rf = np.mean([r[1] for r in results_rf])
            std_rf = np.std([r[1] for r in results_rf])
            print(f"  {'Ort±std':>8s}{'':6s}{mean_rf*100:8.1f}% ± {std_rf*100:.1f}", end="")
            if results_cnn:
                mean_cnn = np.mean([r[1] for r in results_cnn])
                std_cnn = np.std([r[1] for r in results_cnn])
                print(f"{mean_cnn*100:8.1f}% ± {std_cnn*100:.1f}", end="")
            print()
    elif args.loso:
        print(f"\n  [!] LOSO atlandı: tek katılımcı ({kisiler})")

    # ---- KAYDET ----
    if args.kaydet:
        os.makedirs("sonuclar", exist_ok=True)
        p = os.path.join("sonuclar", "analizler.json")
        hist = []
        if os.path.exists(p):
            try:
                hist = json.load(open(p, encoding="utf-8"))
            except Exception:
                hist = []
        labels = sorted(np.unique(y).tolist())
        best_pred = pred_cnn if (acc_cnn and acc_cnn > acc_rf) else pred_rf
        best_acc = max(acc_rf, acc_cnn or 0)
        best_name = "CNN" if (acc_cnn and acc_cnn > acc_rf) else "RandomForest"
        cm = confusion_matrix(y, best_pred, labels=labels).tolist()
        kayit = {
            "ok": True,
            "zaman": datetime.now().isoformat(timespec="seconds"),
            "dataset": args.dataset,
            "model": best_name,
            "n_ornek": int(len(y)),
            "n_katilimci": len(kisiler),
            "siniflar": [NAMES[l] for l in labels],
            "dogruluk": round(float(best_acc), 4),
            "cm": cm,
            "karsilastirma": {
                "RandomForest": round(float(acc_rf), 4),
                "CNN": round(float(acc_cnn), 4) if acc_cnn else None,
            },
            "augment": args.augment,
            "birlesik_6sinif": args.birlesik,
        }
        hist.append(kayit)
        json.dump(hist, open(p, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(f"\n  [kaydedildi] {p}")

    print("\n" + "#" * 78)
    if acc_cnn and acc_cnn > acc_rf + 0.02:
        print("  CNN belirgin üstünlük sağladı — CNN'e geçiş önerilir.")
    elif acc_cnn and acc_cnn > acc_rf:
        print("  CNN küçük bir üstünlük sağladı; veri büyüdükçe fark açılabilir.")
    else:
        print("  RandomForest hâlâ rekabetçi; CNN'in farkı veri büyüdükçe ortaya çıkar.")
    if not args.loso and len(kisiler) >= 2:
        print("  Çok katılımcılı veri var — --loso ekleyerek LOSO değerlendirmesi yapın.")
    print()


if __name__ == "__main__":
    main()
