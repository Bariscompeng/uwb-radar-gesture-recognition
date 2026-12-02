# -*- coding: utf-8 -*-
"""
cnn_rf_loso_7k.py — 7 katılımcılık veri (../dataset) üzerinde RF ve CNN değerlendirmeleri.

walabot_cnn_egitim.py içindeki GestureCNN, train_cnn, extract_features
fonksiyonları DEĞİŞTİRİLMEDEN içe aktarılır. Tek ekleme: her eğitimden önce seed sabitlenir
ve sonuçlar CSV/JSON olarak kaydedilir.

Bölümler:
  --enerji   : K05 ve diğerleri için Studio enerji ölçüleri
  --rf       : RF karışık 5-fold (jest), RF kişi kimliği 5-fold, RF LOSO (3 seed)
  --cnn      : 3D CNN LOSO (7 kat x seed listesi), hiperparametreler kodda önceden sabit
"""
import sys, os, time, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import walabot_cnn_egitim as W
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

DATA = os.path.join(HERE, "..", "dataset")
OUT = os.path.join(HERE, "..", "results", "cnn_rf_loso")
os.makedirs(OUT, exist_ok=True)


def log(s):
    print(s, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(s + "\n")


def enerji(X, kisi):
    # Studio: kayıt anındaki "enerji" = mean(|diff|) (server.py:305)
    #         RF özniteliği "toplam_enerji" = sum_t mean(|X[t]-X[t-1]|) (server.py:789)
    res = {}
    for k in sorted(set(kisi)):
        Xi = X[kisi == k]
        d = np.abs(np.diff(Xi, axis=1)).mean(axis=(2, 3))  # (N, 29)
        res[k] = {"studio_enerji_mean_abs_diff": float(d.mean()),
                  "toplam_enerji_ort": float(d.sum(axis=1).mean()),
                  "toplam_enerji_medyan": float(np.median(d.sum(axis=1))),
                  "ort_piksel": float(Xi.mean())}
    return res


def rf_part(X, y, kisi, F):
    out = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for nt in (400, 500):
        clf = RandomForestClassifier(n_estimators=nt, random_state=0,
                                     class_weight="balanced", n_jobs=-1)
        p = cross_val_predict(clf, F, y, cv=cv)
        out[f"karisik_5fold_jest_{nt}agac"] = accuracy_score(y, p)
        log(f"  karışık 5-fold jest RF{nt}: {accuracy_score(y, p)*100:.1f}%")
    ki = np.array([int(k[1:]) for k in kisi])
    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced", n_jobs=-1)
    p = cross_val_predict(clf, F, ki, cv=cv)
    out["kisi_kimligi_5fold_400agac"] = accuracy_score(ki, p)
    log(f"  kişi kimliği 5-fold RF400: {accuracy_score(ki, p)*100:.1f}% (şans {100/7:.1f}%)")
    rows = []
    for seed in (0, 1, 2):
        for k in sorted(set(kisi)):
            te = kisi == k
            clf = RandomForestClassifier(n_estimators=500, random_state=seed,
                                         class_weight="balanced", n_jobs=-1)
            clf.fit(F[~te], y[~te])
            p = clf.predict(F[te])
            rows.append({"seed": seed, "kisi": k, "acc": accuracy_score(y[te], p),
                         "macro_f1": f1_score(y[te], p, average="macro")})
    accs = np.array([r["acc"] for r in rows])
    out["rf_loso"] = rows
    per_seed = [np.mean([r["acc"] for r in rows if r["seed"] == s]) for s in (0, 1, 2)]
    log(f"  RF LOSO (500 ağaç, 3 seed): ort {accs.mean()*100:.1f}%, kat SD "
        f"{np.std([np.mean([r['acc'] for r in rows if r['kisi']==k]) for k in sorted(set(kisi))])*100:.1f}, "
        f"seed ortalamaları {[round(v*100,1) for v in per_seed]}")
    return out


def cnn_part(X, y, kisi, seeds, epochs, augment):
    import torch
    torch.set_num_threads(os.cpu_count())
    n_classes = len(np.unique(y))
    nparam = W.count_params(W.GestureCNN(n_classes=n_classes))
    log(f"  CNN parametre sayısı: {nparam}  epochs={epochs} augment={augment} seeds={seeds}")
    path = os.path.join(OUT, f"cnn_loso_e{epochs}{'_aug' if augment else ''}.csv")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8").read().splitlines()[1:]:
            s, k = line.split(",")[:2]
            done.add((int(s), k))
    else:
        open(path, "w", encoding="utf-8").write("seed,kisi,acc,macro_f1,sure_sn\n")
    for seed in seeds:
        for k in sorted(set(kisi)):
            if (seed, k) in done:
                continue
            te = kisi == k
            torch.manual_seed(seed); np.random.seed(seed)
            t0 = time.time()
            p, _ = W.train_cnn(X[~te], y[~te], X[te], y[te], n_classes=n_classes,
                               epochs=epochs, augment=augment)
            dt = time.time() - t0
            a, f = accuracy_score(y[te], p), f1_score(y[te], p, average="macro")
            open(path, "a", encoding="utf-8").write(f"{seed},{k},{a:.4f},{f:.4f},{dt:.0f}\n")
            log(f"  CNN seed={seed} test={k}: acc {a*100:.1f}%  macroF1 {f*100:.1f}%  ({dt/60:.1f} dk)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enerji", action="store_true")
    ap.add_argument("--rf", action="store_true")
    ap.add_argument("--cnn", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=80)  # orijinal eval_loso'daki sabit değer
    ap.add_argument("--augment", action="store_true")
    a = ap.parse_args()

    # W.load ile aynı mantık; yalnızca K*/ altındaki oturum dosyaları okunur
    import glob
    Xs, ys, ks = [], [], []
    for f in sorted(glob.glob(os.path.join(DATA, "K*", "*.npz"))):
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        if m.get("mock"):
            continue
        Xs.append(d["X"]); ys.append(d["y"]); ks += [m["kisi_id"]] * len(d["y"])
    X, y, kisi = np.concatenate(Xs), np.concatenate(ys), np.array(ks)
    log(f"Veri: X{X.shape}, kişiler {sorted(set(kisi))}, sınıflar {np.bincount(y)[1:].tolist()}")
    if a.enerji:
        r = enerji(X, kisi)
        json.dump(r, open(os.path.join(OUT, "enerji.json"), "w", encoding="utf-8"), indent=2)
        for k, v in r.items():
            log(f"  {k}: " + ", ".join(f"{n}={x:.4f}" for n, x in v.items()))
    if a.rf:
        F = W.extract_features(X)
        r = rf_part(X, y, kisi, F)
        json.dump(r, open(os.path.join(OUT, "rf.json"), "w", encoding="utf-8"), indent=2)
    if a.cnn:
        seeds = [int(s) for s in a.seeds.split(",")]
        cnn_part(X, y, kisi, seeds, a.epochs, a.augment)


if __name__ == "__main__":
    main()
