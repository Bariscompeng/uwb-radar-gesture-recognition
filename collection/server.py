# -*- coding: utf-8 -*-
"""
Walabot Gesture Studio — sunucu
================================
Tarayıcı tabanlı arayüzün arkasındaki Python sunucusu.
Sensörü yönetir, canlı görüntüyü yayınlar, toplama akışını yürütür,
veri setini ve analiz sonuçlarını diskten servis eder.

KURULUM (bir kez):
    python -m pip install fastapi uvicorn

ÇALIŞTIR:
    python server.py
    -> http://localhost:8077          (bu bilgisayar)
    -> http://<bu-pc-ip>:8077         (aynı ağdaki herkes; Windows
       güvenlik duvarı sorarsa izin ver)

Veriler her zaman diskte:  dataset/*.npz, dataset/index.json,
sonuclar/analizler.json, sonuclar/bulgular.json
Sunucu kapanıp açılınca hiçbir şey kaybolmaz.
"""

import os
import json
import time
import glob
import random
import threading
from datetime import datetime

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import uvicorn

# ---------------------------------------------------------------- sabitler
GESTURES = {
    1: {"ad": "push",        "baslangic": "El UZAKTA (~40 cm), avuç sensöre dönük",
        "yap": "Eli sensöre doğru ~20 cm İT"},
    2: {"ad": "pull",        "baslangic": "El YAKINDA (~20 cm), avuç sensöre dönük",
        "yap": "Eli sensörden ~20 cm GERİ ÇEK"},
    3: {"ad": "swipe_right", "baslangic": "El SOLDA, 30 cm mesafede",
        "yap": "Eli soldan SAĞA süpür"},
    4: {"ad": "swipe_left",  "baslangic": "El SAĞDA, 30 cm mesafede",
        "yap": "Eli sağdan SOLA süpür"},
    5: {"ad": "wave",        "baslangic": "El ORTADA, 30 cm mesafede",
        "yap": "Bilekten 2-3 kez SALLA (kayıt boyunca)"},
    6: {"ad": "circle",      "baslangic": "El ORTADA, 30 cm mesafede, avuç AŞAĞI",
        "yap": "YATAY düzlemde daire çiz — 'masayı silermiş gibi' / "
               "'kaşıkla karıştırır gibi'. El hem sağa-sola HEM İLERİ-GERİ "
               "gitmeli (dikey daire sensöre sallama gibi görünür!)"},
    7: {"ad": "idle",        "baslangic": "El sabit veya kucakta",
        "yap": "Jest YAPMA (sabit dur / kaşın / masaya vur)"},
}
NAMES = {k: g["ad"] for k, g in GESTURES.items()}

CONFIG = {
    "profile": "PROF_SENSOR",
    "r_min": 10.0, "r_max": 50.0, "r_res": 2.0,
    "theta_min": -20.0, "theta_max": 20.0, "theta_res": 10.0,
    "phi_min": -45.0, "phi_max": 45.0, "phi_res": 5.0,
    "threshold": 5.0, "mti": True,
    "window": 30,
}
DATASET_DIR = "dataset"
SONUC_DIR = "sonuclar"
DATASET_VERSION = "5.0-studio"

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(SONUC_DIR, exist_ok=True)


# ---------------------------------------------------------------- Walabot
class Walabot:
    """Walabot sensör bağlantısı. Sensör yoksa bağlantı denemesi hata döndürür;
    sensörsüz arayüz testi için --mock bayrağı kullanılır."""

    def __init__(self, allow_mock=False):
        self.wb = None
        self.mock = False
        self.connected = False
        self.allow_mock = allow_mock
        self._t = 0.0
        self._api = None            # Init edilmiş API modülü (süreç başına 1 kez)
        self.paused = False         # [FIX] profil değişimi sırasında okumayı durdur
        self._fail = 0              # [FIX] ardışık okuma hatası sayacı
        self.mode = "jest"          # aktif profil: "jest" | "el"
        self.lock = threading.Lock()

    def _get_api(self):
        """WalabotAPI'yi yükle ve Init'i YALNIZCA BİR KEZ çağır.
        (Walabot_Initialize, araya Clean olmadan ikinci kez çağrılamaz.)"""
        if self._api is None:
            import WalabotAPI as wb
            wb.Init()
            wb.SetSettingsFolder()
            self._api = wb
        return self._api

    def connect(self):
        with self.lock:
            if self.connected:
                return {"ok": True, "mock": self.mock}
            try:
                wb = self._get_api()
                wb.ConnectAny()
                self.wb = wb
                self._apply_gesture_profile(calibrate=True)
                self.mock = False
                self.connected = True
                return {"ok": True, "mock": False}
            except Exception as e:
                # Yarıda kalan bağlantıyı temizle ki sonraki deneme çalışsın
                if self._api is not None:
                    for fn in ("Stop", "Disconnect"):
                        try:
                            getattr(self._api, fn)()
                        except Exception:
                            pass
                if self.allow_mock:
                    self.mock = True
                    self.connected = True
                    return {"ok": True, "mock": True}
                return {"ok": False, "hata": str(e)}

    def _apply_gesture_profile(self, calibrate=True):
        """Jest toplama profili (varsayılan mod). El ölçümünden geri dönüş
        için de kullanılır."""
        wb = self.wb
        try:
            wb.Stop()
        except Exception:
            pass
        wb.SetProfile(getattr(wb, CONFIG["profile"]))
        wb.SetArenaR(CONFIG["r_min"], CONFIG["r_max"], CONFIG["r_res"])
        wb.SetArenaTheta(CONFIG["theta_min"], CONFIG["theta_max"],
                         CONFIG["theta_res"])
        wb.SetArenaPhi(CONFIG["phi_min"], CONFIG["phi_max"], CONFIG["phi_res"])
        wb.SetThreshold(CONFIG["threshold"])
        if CONFIG["mti"]:
            wb.SetDynamicImageFilter(wb.FILTER_TYPE_MTI)
        wb.Start()
        if calibrate:
            wb.StartCalibration()
            while wb.GetStatus()[0] == wb.STATUS_CALIBRATING:
                wb.Trigger()
        self.mode = "jest"
        self._fail = 0

    def disconnect(self):
        with self.lock:
            if self.wb is not None:
                try:
                    self.wb.Stop()
                    self.wb.Disconnect()
                except Exception:
                    pass
            # DİKKAT: Clean/Init döngüsüne girmiyoruz; _api yüklü kalır,
            # yeniden bağlanmada sadece ConnectAny çağrılır.
            self.wb = None
            self.connected = False
            self.mock = False

    def frame(self):
        """(H,W) float32 [0,1] veya None."""
        with self.lock:
            if not self.connected:
                return None
            if self.mock:
                self._t += 0.12
                h, w = 21, 19
                yy, xx = np.mgrid[0:h, 0:w]
                cy = h / 2 + 6 * np.sin(self._t)
                cx = w / 2 + 6 * np.cos(self._t * 0.7)
                img = np.exp(-((yy - cy) ** 2 / 10 + (xx - cx) ** 2 / 5))
                time.sleep(0.045)
                return np.clip(img + 0.02 * np.random.rand(h, w), 0, 1).astype(np.float32)
            if self.paused:          # [FIX] profil değişimi sırasında okuma yapma
                return None
            try:
                self.wb.Trigger()
                if self.mode == "el":
                    # [FIX] El modunda slice yerine 3B görüntünün Z izdüşümü;
                    # böylece canlı akış el modunda da çalışır (eskiden
                    # duraklatılıp bir daha açılmıyordu -> ekran boş kalıyordu)
                    # [FIX] GetRawImage dönüş sayısı sürüme göre değişebilir
                    # (5 veya 6); sabit sayıda açmak yerine ilk öğeyi al.
                    res = self.wb.GetRawImage()
                    vol = np.array(res[0], dtype=np.float32)
                    proj = vol.max(axis=2)
                    mx = proj.max()
                    self._fail = 0
                    return (proj / mx) if mx > 0 else proj
                res = self.wb.GetRawImageSlice()   # [FIX] esnek açma
                self._fail = 0
                return np.array(res[0], dtype=np.float32) / 255.0
            except Exception:
                # [FIX] Tek bir hatalı okuma bağlantıyı DÜŞÜRMEZ. Profil
                # değişimi/geçici hata sırasında birkaç kare kaçabilir.
                self._fail = getattr(self, "_fail", 0) + 1
                if self._fail >= 15:
                    self.connected = False
                return None


WB = Walabot(allow_mock=("--mock" in __import__("sys").argv))


# ---------------------------------------------------------------- yakalama döngüsü
class Capture(threading.Thread):
    """Tek arka plan döngüsü: son kareyi tutar, kayıt sırasında tampona yazar."""

    def __init__(self):
        super().__init__(daemon=True)
        self.last = None            # (frame, energy, fps, seq)
        self.seq = 0
        self.fps = 0.0
        self.recording = False
        self.rec_buf = []
        self.rec_target = CONFIG["window"]
        self.rec_done = threading.Event()
        self._prev = None

    def run(self):
        t_last = time.time()
        while True:
            f = WB.frame()
            if f is None:
                time.sleep(0.15)
                self._prev = None
                continue
            now = time.time()
            dt, t_last = now - t_last, now
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
            e = 0.0
            if self._prev is not None and self._prev.shape == f.shape:
                e = float(np.mean(np.abs(f - self._prev)))
            self._prev = f
            self.seq += 1
            self.last = (f, e, self.fps, self.seq)
            if self.recording:
                self.rec_buf.append(f)
                if len(self.rec_buf) >= self.rec_target:
                    self.recording = False
                    self.rec_done.set()

    def record(self, n):
        self.rec_buf = []
        self.rec_target = n
        self.rec_done.clear()
        self.recording = True
        ok = self.rec_done.wait(timeout=max(10.0, n * 0.3))
        self.recording = False
        return list(self.rec_buf[:n]) if ok else None


CAP = Capture()
CAP.start()


# ---------------------------------------------------------------- toplama oturumu
class Session:
    def __init__(self):
        self.active = False
        self.cfg = {}
        self.samples = {k: [] for k in GESTURES}
        self.meta = {k: [] for k in GESTURES}
        self.queue = []
        self.current = None
        self.last = None
        self.started = None
        self._oturum_no = None      # [FIX] her yeni oturumda yeniden belirlenir

    def start(self, cfg):
        self.__init__()
        self.active = True
        self.cfg = cfg
        self.started = datetime.now()
        self._refill()
        self._next()
        return self.state()

    def _refill(self):
        pool = []
        for k in self.cfg["siniflar"]:
            pool += [k] * max(0, self.cfg["hedef"] - len(self.samples[k]))
        random.shuffle(pool)
        self.queue = pool

    def _next(self):
        if not self.queue:
            self._refill()
        self.current = self.queue.pop() if self.queue else None

    def record(self):
        if not self.active or self.current is None:
            return {"ok": False, "hata": "Aktif oturum veya sıradaki jest yok."}
        frames = CAP.record(CONFIG["window"])
        if frames is None or len(frames) < CONFIG["window"]:
            return {"ok": False, "hata": "Kayıt tamamlanamadı — sensör bağlantısını kontrol edin."}
        sample = np.stack(frames)
        k = self.current
        mean_e = float(np.mean(np.abs(np.diff(sample, axis=0))))
        self.samples[k].append(sample)
        self.meta[k].append({"ts": datetime.now().isoformat(timespec="seconds"),
                             "mean_energy": round(mean_e, 5),
                             "fps": round(CAP.fps, 1),
                             "tetikleme": "studio_manuel"})
        self.last = (k, len(self.samples[k]) - 1)
        weak = (k != 7 and mean_e < 0.005)
        done_k = k
        self._next()
        return {"ok": True, "sinif": done_k, "ad": NAMES[done_k],
                "n": len(self.samples[done_k]), "enerji": round(mean_e, 4),
                "zayif": weak, "durum": self.state()}

    def undo(self):
        if not self.last:
            return {"ok": False, "hata": "Silinecek örnek yok."}
        k, i = self.last
        if i < len(self.samples[k]):
            self.samples[k].pop(i)
            self.meta[k].pop(i)
        self.last = None
        self.current = k        # aynı jesti tekrar iste
        return {"ok": True, "durum": self.state()}

    def last_sample(self):
        if not self.last:
            return None
        k, i = self.last
        if i >= len(self.samples[k]):
            return None
        return {"sinif": k, "ad": NAMES[k],
                "kareler": [np.round(f, 3).tolist() for f in self.samples[k][i]]}

    def save(self):
        if not any(self.samples.values()):
            return {"ok": False, "hata": "Kaydedilecek örnek yok."}
        X, y, sm = [], [], []
        for k in GESTURES:
            for s, m in zip(self.samples[k], self.meta[k]):
                X.append(s); y.append(k)
                sm.append(json.dumps(m, ensure_ascii=False))
        X = np.stack(X).astype(np.float32)
        y = np.array(y, dtype=np.int64)
        kisi = self.cfg["kisi"]
        kdir = os.path.join(DATASET_DIR, kisi)
        os.makedirs(kdir, exist_ok=True)
        # Oturum numarası oturum başına bir kez belirlenir; aynı oturum
        # tekrar kaydedilirse aynı dosyanın üzerine yazılır.
        if getattr(self, "_oturum_no", None) is None:
            self._oturum_no = 1 + sum(
                1 for f in os.listdir(kdir)
                if f.endswith(".npz") and f"_{self.cfg['mesafe']}cm_" in f)
        oturum = self._oturum_no
        ts = self.started.strftime("%Y%m%d_%H%M%S")
        fname = os.path.join(kdir, f"walabot_{kisi}_{self.cfg['mesafe']}cm_"
                                   f"S{oturum:02d}_{ts}.npz")
        meta = {"dataset_version": DATASET_VERSION,
                "collector": "studio-web",
                "gestures": NAMES,
                "kisi_id": kisi, "el": self.cfg["el"],
                "mesafe_cm": self.cfg["mesafe"],
                "sensor_yonelim": self.cfg.get("yonelim", "yatay"),
                "ortam": self.cfg.get("ortam", ""), "oturum": oturum,
                "session_start": ts, "window": CONFIG["window"],
                "arena": {k: CONFIG[k] for k in
                          ("r_min", "r_max", "r_res", "theta_min", "theta_max",
                           "theta_res", "phi_min", "phi_max", "phi_res",
                           "threshold", "mti")},
                "profil": CONFIG["profile"],
                "veri_formati": "GetRawImageSlice, float32 [0,1], (N,T,H,W)",
                "session_avg_fps": round(CAP.fps, 2),
                "tetikleme_modu": "studio_manuel",
                "eksen_esleme": "PHI=yatay (ayna: ekran sol = fiziksel sag), R=mesafe",
                "mock": WB.mock,
                "sinif_dagilimi": {NAMES[k]: len(self.samples[k]) for k in GESTURES}}
        np.savez_compressed(fname, X=X, y=y,
                            sample_meta=np.array(sm, dtype=object),
                            meta=json.dumps(meta, ensure_ascii=False))
        _update_index(fname, meta, len(y))
        self.active = False
        return {"ok": True, "dosya": os.path.relpath(fname).replace("\\", "/"),
                "n": len(y), "dagilim": meta["sinif_dagilimi"]}

    def state(self):
        if not self.active:
            return {"aktif": False}
        g = GESTURES.get(self.current, None)
        return {"aktif": True, "cfg": self.cfg,
                "siradaki": ({"sinif": self.current, "ad": g["ad"],
                              "baslangic": g["baslangic"], "yap": g["yap"]}
                             if g else None),
                "kalan": len(self.queue) + (1 if self.current else 0),
                "sayilar": {NAMES[k]: len(self.samples[k]) for k in GESTURES},
                "toplam": sum(len(v) for v in self.samples.values()),
                "mock": WB.mock}


SES = Session()


def _update_index(fname, meta, n):
    p = os.path.join(DATASET_DIR, "index.json")
    idx = {"dataset_version": DATASET_VERSION, "sessions": []}
    if os.path.exists(p):
        try:
            idx = json.load(open(p, encoding="utf-8"))
        except Exception:
            pass
    base = os.path.basename(fname)
    idx["sessions"] = [s for s in idx.get("sessions", []) if s.get("dosya") != base]
    idx["sessions"].append({"dosya": base, "kisi": meta["kisi_id"],
                            "mesafe_cm": meta["mesafe_cm"], "oturum": meta["oturum"],
                            "n_ornek": n, "mock": meta["mock"],
                            "tetikleme_modu": meta["tetikleme_modu"],
                            "avg_fps": meta["session_avg_fps"],
                            "sinif_dagilimi": meta["sinif_dagilimi"],
                            "tarih": meta["session_start"]})
    idx["toplam_ornek"] = sum(s["n_ornek"] for s in idx["sessions"])
    json.dump(idx, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- analiz
def _masked_traj(sample, keep=0.10):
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


def _stats(s, p):
    t = np.arange(len(s), dtype=np.float32)
    slope = np.polyfit(t, s, 1)[0] if s.std() > 1e-9 else 0.0
    d = np.diff(s)
    zc = int(np.sum(np.sign(d[:-1]) != np.sign(d[1:])))
    return {f"{p}_mean": float(s.mean()), f"{p}_std": float(s.std()),
            f"{p}_slope": float(slope), f"{p}_range": float(np.ptp(s)),
            f"{p}_net": float(s[-1] - s[0]), f"{p}_zc": float(zc)}


def run_analysis(dataset_dir):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.metrics import confusion_matrix, accuracy_score
    except ImportError:
        return {"ok": False, "hata": "scikit-learn kurulu değil: "
                                     "python -m pip install scikit-learn"}
    files = sorted(glob.glob(os.path.join(dataset_dir, "**", "*.npz"),
                             recursive=True))
    Xs, ys = [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        if json.loads(str(d["meta"])).get("mock"):
            continue
        Xs.append(d["X"]); ys.append(d["y"])
    if not Xs:
        return {"ok": False, "hata": f"'{dataset_dir}' altında gerçek veri yok."}
    X = np.concatenate(Xs); y = np.concatenate(ys)

    F, trajs = [], []
    for i in range(len(X)):
        cr, cp, en = _masked_traj(X[i])
        trajs.append((cr, cp))
        f = {}
        f.update(_stats(cr, "R")); f.update(_stats(cp, "PHI")); f.update(_stats(en, "E"))
        f["R_vs_PHI"] = f["R_range"] / (f["PHI_range"] + 1e-6)
        f["toplam_enerji"] = float(en.sum())
        F.append(list(f.values()))
    feat_names = list(f.keys())
    F = np.array(F, np.float32)

    labels = sorted(np.unique(y).tolist())
    n_splits = min(5, int(min(np.bincount(y)[np.bincount(y) > 0])))
    if n_splits < 2:
        return {"ok": False, "hata": "Sınıf başına en az 2 örnek gerekli."}
    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced", n_jobs=-1)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    pred = cross_val_predict(clf, F, y, cv=cv)
    acc = float(accuracy_score(y, pred))
    cm = confusion_matrix(y, pred, labels=labels).tolist()

    tut = {}
    for c in labels:
        idx = np.flatnonzero(y == c)
        row = {}
        for comp, lbl in ((0, "R"), (1, "PHI")):
            net = np.array([trajs[i][comp][-1] - trajs[i][comp][0] for i in idx])
            if abs(net.mean()) < 1e-6:
                row[lbl] = None
            else:
                row[lbl] = {"ort": round(float(net.mean()), 2),
                            "tutarlilik": round(float(
                                (np.sign(net) == np.sign(net.mean())).mean()), 2)}
        tut[NAMES.get(c, str(c))] = row

    clf.fit(F, y)
    imp = sorted(zip(feat_names, clf.feature_importances_.tolist()),
                 key=lambda t: -t[1])[:10]

    sonuc = {"ok": True,
             "zaman": datetime.now().isoformat(timespec="seconds"),
             "dataset": dataset_dir, "n_ornek": int(len(y)),
             "siniflar": [NAMES.get(l, str(l)) for l in labels],
             "dogruluk": round(acc, 4), "cm": cm,
             "tutarlilik": tut,
             "oznitelik_onemi": [{"ad": n, "onem": round(v, 4)} for n, v in imp]}

    p = os.path.join(SONUC_DIR, "analizler.json")
    hist = []
    if os.path.exists(p):
        try:
            hist = json.load(open(p, encoding="utf-8"))
        except Exception:
            pass
    hist.append(sonuc)
    json.dump(hist, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return sonuc


# ---------------------------------------------------------------- bulgular günlüğü
def _init_bulgular():
    p = os.path.join(SONUC_DIR, "bulgular.json")
    if os.path.exists(p):
        return
    bulgular = [
        {"tarih": "2026-07-15", "baslik": "Sensör doğrulama ve arena ayarı",
         "detay": "PROF_SHORT_RANGE_IMAGING profili havadaki el için sıfır veri "
                  "verdi; teşhis testi ile PROF_SENSOR + R 10-50cm/2, Theta ±20°/10, "
                  "Phi ±45°/5, threshold 5, MTI açık ayarları doğrulandı (FPS ≈ 19)."},
        {"tarih": "2026-07-15", "baslik": "İlk pilot: %42.3 — etiket kirliliği",
         "detay": "Enerji tetiklemeli 168 örnekte doğruluk %42.3. Karışma dağınıktı: "
                  "pull örneklerine elin yaklaşma (geri dönüş) hareketi karışıyor, "
                  "kayıt yanlış anda tetikleniyordu."},
        {"tarih": "2026-07-15", "baslik": "Eksen keşfi: Phi dikeydeydi",
         "detay": "Eksen testi: yatay hareket PHI'de yalnızca 2.4 bin, dikey harekette "
                  "11.4 bin oynama — sensör dikey konumdayken Phi düşey eksene denk "
                  "geliyordu. Sensör 90° çevrildi (yatay/landscape); test tekrarında "
                  "yatay hareket PHI'de 10.0 bin ile doğrulandı. AirPiano resmi örneği "
                  "de aynı yerleşimi kullanıyor (Theta yok sayılır, Phi bilgi taşır)."},
        {"tarih": "2026-07-15", "baslik": "Manuel sayaçlı toplama: %83.3",
         "detay": "Otomatik tetikleme kaldırıldı; SPACE → 3-2-1 → BAŞLA akışıyla "
                  "210 örnek (7×30). Doğruluk %42.3 → %83.3. push/pull %96.7'ye "
                  "çıktı (karışma %3.3). idle %96.7."},
        {"tarih": "2026-07-15", "baslik": "Swipe yeniden toplama: %86.7",
         "detay": "Bozuk swipe'lar tahribatsız küratörlükle analiz dışı bırakıldı "
                  "(haric_raporu.json), 60 yeni swipe toplandı. Genel doğruluk %86.7; "
                  "push %100, idle %100, wave %93.3. Swipe çifti hâlâ %67-70 "
                  "(karşılıklı karışma ~%30) — PHI_range/std yüksek ama PHI_net "
                  "zayıf: yön bilgisi net yer değiştirmeye yansımıyor. Açık soru."},
        {"tarih": "2026-07-15", "baslik": "Eksen konvansiyonu",
         "detay": "Phi, sensöre bakan kişinin SOLUNA doğru artar (ekran ayna gibi: "
                  "fiziksel sağ = ekranda sol). Makalede eksen tanımı bu şekilde "
                  "raporlanacak."},
    ]
    json.dump(bulgular, open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


_init_bulgular()

# ---------------------------------------------------------------- API
app = FastAPI(title="Walabot Gesture Studio")


@app.get("/api/durum")
def durum():
    return {"bagli": WB.connected, "mock": WB.mock, "mod": WB.mode,
            "fps": round(CAP.fps, 1) if WB.connected else 0,
            "arena": CONFIG, "jestler": GESTURES,
            "oturum": SES.state()}


@app.post("/api/baglan")
def baglan():
    r = WB.connect()
    return r


@app.post("/api/kes")
def kes():
    WB.disconnect()
    return {"ok": True}


@app.get("/api/dataset")
def dataset():
    files = sorted(glob.glob(os.path.join(DATASET_DIR, "**", "*.npz"),
                             recursive=True))
    out = []
    for f in files:
        try:
            d = np.load(f, allow_pickle=True)
            meta = json.loads(str(d["meta"]))
            y = d["y"]
            out.append({"dosya": os.path.relpath(f, DATASET_DIR).replace("\\", "/"),
                        "kisi": meta.get("kisi_id"),
                        "mesafe": meta.get("mesafe_cm"),
                        "oturum": meta.get("oturum"),
                        "tetikleme": meta.get("tetikleme_modu"),
                        "fps": meta.get("session_avg_fps"),
                        "mock": meta.get("mock", False),
                        "el": meta.get("el"),
                        "tarih": meta.get("session_start"),
                        "n": int(len(y)),
                        "dagilim": {NAMES[k]: int((y == k).sum()) for k in GESTURES}})
        except Exception as e:
            out.append({"dosya": os.path.relpath(f, DATASET_DIR), "hata": str(e)})
    toplam = {NAMES[k]: 0 for k in GESTURES}
    for o in out:
        for ad, n in o.get("dagilim", {}).items():
            toplam[ad] += n
    return {"oturumlar": out, "toplam": toplam,
            "toplam_ornek": sum(toplam.values())}


@app.get("/api/ornekler")
def ornekler(dosya: str, sinif: int = 0):
    p = os.path.join(DATASET_DIR, dosya)
    if not os.path.abspath(p).startswith(os.path.abspath(DATASET_DIR)):
        return JSONResponse({"hata": "geçersiz yol"}, status_code=400)
    d = np.load(p, allow_pickle=True)
    y = d["y"]
    idx = np.flatnonzero(y == sinif) if sinif else np.arange(len(y))
    return {"dosya": dosya, "sinif": sinif,
            "indisler": idx.tolist(),
            "adlar": [NAMES[int(y[i])] for i in idx]}


@app.get("/api/ornek")
def ornek(dosya: str, i: int):
    p = os.path.join(DATASET_DIR, dosya)
    if not os.path.abspath(p).startswith(os.path.abspath(DATASET_DIR)):
        return JSONResponse({"hata": "geçersiz yol"}, status_code=400)
    d = np.load(p, allow_pickle=True)
    if i < 0 or i >= len(d["y"]):
        return JSONResponse({"hata": "indis aralık dışı"}, status_code=400)
    sm = {}
    try:
        sm = json.loads(str(d["sample_meta"][i]))
    except Exception:
        pass
    return {"sinif": int(d["y"][i]), "ad": NAMES[int(d["y"][i])],
            "meta": sm,
            "kareler": np.round(d["X"][i], 3).tolist()}


@app.post("/api/analiz")
def analiz():
    return run_analysis(DATASET_DIR)


@app.get("/api/analizler")
def analizler():
    p = os.path.join(SONUC_DIR, "analizler.json")
    if not os.path.exists(p):
        return []
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return []


@app.get("/api/bulgular")
def bulgular():
    p = os.path.join(SONUC_DIR, "bulgular.json")
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return []


@app.post("/api/bulgu")
def bulgu_ekle(b: dict):
    p = os.path.join(SONUC_DIR, "bulgular.json")
    lst = []
    if os.path.exists(p):
        try:
            lst = json.load(open(p, encoding="utf-8"))
        except Exception:
            pass
    lst.append({"tarih": b.get("tarih") or datetime.now().strftime("%Y-%m-%d"),
                "baslik": str(b.get("baslik", ""))[:200],
                "detay": str(b.get("detay", ""))[:2000]})
    json.dump(lst, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return {"ok": True, "n": len(lst)}


# ---- toplama akışı ----
@app.post("/api/toplama/baslat")
def toplama_baslat(cfg: dict):
    if not WB.connected:
        return {"ok": False, "hata": "Önce sensörü bağlayın."}
    c = {"kisi": str(cfg.get("kisi", "K01"))[:16] or "K01",
         "mesafe": int(cfg.get("mesafe", 30)),
         "el": cfg.get("el", "sag"),
         "yonelim": cfg.get("yonelim", "yatay"),
         "ortam": str(cfg.get("ortam", ""))[:200],
         "hedef": max(1, min(500, int(cfg.get("hedef", 30)))),
         "siniflar": [k for k in (cfg.get("siniflar") or list(GESTURES))
                      if k in GESTURES] or list(GESTURES)}
    return {"ok": True, "durum": SES.start(c)}


@app.get("/api/toplama/durum")
def toplama_durum():
    return SES.state()


@app.post("/api/toplama/kayit")
def toplama_kayit():
    if not WB.connected:
        return {"ok": False, "hata": "Sensör bağlı değil."}
    return SES.record()


@app.post("/api/toplama/geri")
def toplama_geri():
    return SES.undo()


@app.get("/api/toplama/son-ornek")
def toplama_son():
    s = SES.last_sample()
    return s or {"hata": "örnek yok"}


@app.post("/api/toplama/kaydet")
def toplama_kaydet():
    return SES.save()


# ---- canlı yayın ----
@app.websocket("/ws/canli")
async def ws_canli(ws: WebSocket):
    await ws.accept()
    import asyncio
    last_seq = -1
    try:
        while True:
            item = CAP.last
            if item is None or not WB.connected:
                await ws.send_json({"bagli": WB.connected})
                await asyncio.sleep(0.3)
                continue
            f, e, fps, seq = item
            if seq == last_seq:
                await asyncio.sleep(0.02)
                continue
            last_seq = seq
            await ws.send_json({"bagli": True, "mock": WB.mock,
                                "fps": round(fps, 1),
                                "enerji": round(e, 4),
                                "kare": np.round(f, 3).tolist()})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__) or ".",
                                                  "static"), html=True), name="static")

if __name__ == "__main__":
    print("=" * 60)
    print("  Walabot Gesture Studio")
    print("  http://localhost:8077   (ağdaki diğer cihazlar: http://<ip>:8077)")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8077, log_level="warning")
