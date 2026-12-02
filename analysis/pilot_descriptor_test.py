#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pilot_descriptor_test.py
========================

Pilot Walabot verisinde (K01-K07, 7 sınıf, R x Phi kesiti) izdüşüm farkındalıklı
tanımlayıcıların ve icra stili normalizasyonunun RF + LOSO ile ön testi.

Soru: Makale taslağındaki yöntem (Bölüm 5.1-5.4), mevcut pilot veride
  (a) wave <-> circle karışmasını azaltıyor mu,
  (b) küçük genlikli / yavaş katılımcılarda (K05, K07) kazanç sağlıyor mu,
  (c) circle'ın kişiden kişiye değişen tanınırlığı, dairenin menzil-azimut
      düzlemindeki bileşeniyle (derinlik hareketi) açıklanıyor mu?

Bu bir ön testtir: n = 7 katılımcı, tek kurulum. Sonuçlar karar vermek içindir;
makaleye girip girmemesi etik kurulun pilot veri kararına bağlıdır.

Kullanım
--------
  python pilot_descriptor_test.py --selftest                 # ortam kontrolü (sentetik veri)
  python pilot_descriptor_test.py --inspect VERI.npz         # dosya içeriğini göster
  python pilot_descriptor_test.py --data VERI.npz --out results_pilot
  python pilot_descriptor_test.py --data VERI_KLASORU --meta meta.csv --out results_pilot
  python pilot_descriptor_test.py --data VERI.npz --kin-module ozgun_oznitelik.py --out results_pilot

Veri formatları için `load_dataset` fonksiyonuna ve dataset/README.md dosyasına bakın.

Bağımlılıklar: numpy, scipy, pandas, scikit-learn, matplotlib
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import sys
import tempfile
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.signal.windows import tukey
from scipy.stats import spearmanr, wilcoxon

# ---------------------------------------------------------------------------
# Sabitler ve yapılandırma
# ---------------------------------------------------------------------------

DEFAULT_CLASSES = ["push", "pull", "swipe_right", "swipe_left", "wave", "circle", "idle"]

BASELINE_REPORT = {  # pilot rapordaki değerler (RF, 7 sınıf, LOSO) — yeniden üretim kontrolü
    "acc_mean": 83.5,
    "per_participant": {"K01": 83.3, "K02": 84.2, "K03": 90.8, "K04": 86.4,
                        "K05": 77.6, "K06": 81.8, "K07": 80.3},
}

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


@dataclass
class Config:
    # arena (pilot protokolü)
    r_min_cm: float = 10.0
    r_step_cm: float = 2.0
    phi_min_deg: float = -45.0
    phi_step_deg: float = 5.0
    # ön işleme (makale Tablo 10 / spesifikasyon 1.3)
    T: int = 24             # aktif segmentin yeniden örnekleme uzunluğu
    alpha: float = 0.2      # aktivite eşiği
    guard: int = 2          # koruma payı (kare)
    smooth: int = 3         # enerji yumuşatma (kare)
    energy_floor_pct: float = 10.0  # aktivite eşiğinden önce çıkarılan gürültü tabanı (enerji yüzdeliği); -1 = kapalı
    q: float = 0.10         # centroid için üst piksel oranı
    q_min_pixels: int = 4
    beta: float = 2.0       # tanımlayıcı centroid'i için keskinleştirme üssü
    beta_kin: float = 1.0   # temel (kinematik) centroid için üs — pilot kod
    peak_min: float = 0.05  # bu tepenin altındaki kareler atlanır
    tukey_alpha: float = 0.0  # 0 = pencere yok; ör. 0.2
    # değerlendirme
    seeds: tuple = (0, 1, 2)
    n_trees: int = 500
    n_boot: int = 10000
    n_jobs: int = -1
    wave_label: str = "wave"
    circle_label: str = "circle"


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------

LABEL_KEYS = ["y", "labels", "label", "class", "classes", "cls", "sinif", "sınıf", "gesture", "gestures", "jest"]
PART_KEYS = ["participant", "participants", "subject", "subjects", "kisi", "kişi", "person", "pid", "groups",
             "group", "user", "users", "katilimci", "katılımcı"]
SESS_KEYS = ["session", "sessions", "oturum", "sess"]
CLASSNAME_KEYS = ["class_names", "classes_names", "label_names", "sinif_isimleri", "classes"]


def _find_key(keys_available, candidates, explicit=None):
    if explicit:
        if explicit not in keys_available:
            raise KeyError(f"'{explicit}' anahtarı bulunamadı. Mevcut: {sorted(keys_available)}")
        return explicit
    low = {k.lower(): k for k in keys_available}
    for c in candidates:
        if c in low:
            return low[c]
    return None


def _orient_tensor(X: np.ndarray, n_r: int = 21, n_phi: int = 19) -> np.ndarray:
    """(N, ?, ?, ?) dizisini (N, T0, n_r, n_phi) biçimine getirir."""
    if X.ndim == 5 and 1 in X.shape[1:]:
        X = X.reshape([s for i, s in enumerate(X.shape) if not (i > 0 and s == 1)])
    if X.ndim != 4:
        raise ValueError(f"Tensör 4 boyutlu olmalı (N, T0, R, Phi); gelen şekil {X.shape}")
    shp = list(X.shape[1:])
    if n_r not in shp or n_phi not in shp:
        raise ValueError(f"Şekilde {n_r} (R) ve {n_phi} (Phi) eksenleri bulunamadı: {X.shape}. "
                         f"--n-r / --n-phi ile belirtin.")
    ax_r = 1 + shp.index(n_r)
    rest = [i for i in (1, 2, 3) if i != ax_r]
    ax_phi = [i for i in rest if X.shape[i] == n_phi][0]
    ax_t = [i for i in (1, 2, 3) if i not in (ax_r, ax_phi)][0]
    return np.transpose(X, (0, ax_t, ax_r, ax_phi))


def _decode_labels(y, class_names):
    y = np.asarray(y)
    if y.dtype.kind in "iu" or (y.dtype.kind == "f" and np.all(np.mod(y, 1) == 0)):
        y = y.astype(int)
        names = list(class_names) if class_names is not None else DEFAULT_CLASSES
        if class_names is None:
            print(f"[UYARI] Etiketler tamsayı; sınıf adları varsayılan sırayla eşlendi: {names}. "
                  f"Yanlışsa --class-names ile verin.", file=sys.stderr)
        if y.max() >= len(names):
            raise ValueError(f"Etiket {y.max()} için sınıf adı yok ({names}).")
        return np.array([names[i] for i in y])
    return np.array([str(v.decode() if isinstance(v, bytes) else v) for v in y])


def load_dataset(path: str, meta_csv: str | None = None, x_key=None, y_key=None, p_key=None, s_key=None,
                 class_names=None, label_map=None, n_r=21, n_phi=19):
    """
    Desteklenen biçimler
    --------------------
    1) Tek .npz dosyası: 4B tensör (N, T0, 21, 19) + etiket + katılımcı (+ oturum) dizileri.
       Anahtar adları otomatik aranır; bulunamazsa --x-key/--y-key/--p-key/--s-key ile verin.
       Meta bilgileri ayrı bir CSV'de ise --meta ile verin (satır sırası tensörle aynı olmalı).
    2) .npy tensör + --meta CSV (sütunlar: class/label, participant, [session]).
    3) Klasör + --meta CSV: CSV'de her örnek için dosya yolu sütunu (path/file/filename) olmalı;
       her dosya tek bir (T0, 21, 19) .npy dizisidir.
    4) .pkl/.pickle: {'X':..., 'y':..., 'participant':...} sözlüğü.

    Dönüş: X (N, T0, n_r, n_phi) float32, meta DataFrame [sample_id, participant, session, class]
    """
    p = Path(path)
    meta = None
    arrays = {}
    if p.is_dir():
        if meta_csv is None:
            cands = [c for c in ["index.csv", "meta.csv", "metadata.csv", "labels.csv"] if (p / c).exists()]
            if not cands:
                raise FileNotFoundError("Klasör verildi ama meta CSV bulunamadı; --meta ile verin.")
            meta_csv = str(p / cands[0])
        meta = pd.read_csv(meta_csv)
        fcol = _find_key(meta.columns, ["path", "file", "filename", "dosya", "npy"])
        if fcol is None:
            raise KeyError(f"Meta CSV'de dosya yolu sütunu yok. Sütunlar: {list(meta.columns)}")
        X = np.stack([np.load(p / f if not os.path.isabs(f) else f) for f in meta[fcol]])
    elif p.suffix == ".npz":
        with np.load(p, allow_pickle=True) as z:
            arrays = {k: z[k] for k in z.files}
        xk = x_key or next((k for k, v in arrays.items() if v.ndim in (4, 5) and v.shape[0] > 10), None)
        if xk is None:
            raise KeyError(f"4B tensör bulunamadı. Anahtarlar: {[(k, v.shape) for k, v in arrays.items()]}")
        X = arrays[xk]
    elif p.suffix == ".npy":
        X = np.load(p, allow_pickle=False)
    elif p.suffix in (".pkl", ".pickle"):
        import pickle
        with open(p, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, dict):
            raise TypeError("Pickle bir sözlük olmalı.")
        arrays = {k: np.asarray(v) for k, v in obj.items() if hasattr(v, "__len__")}
        xk = x_key or next((k for k, v in arrays.items() if np.asarray(v).ndim in (4, 5)), None)
        X = arrays[xk]
    else:
        raise ValueError(f"Desteklenmeyen biçim: {p}")

    X = _orient_tensor(np.asarray(X, dtype=np.float32), n_r, n_phi)
    N = X.shape[0]

    if meta is None and meta_csv is not None:
        meta = pd.read_csv(meta_csv)
    if meta is not None:
        if len(meta) != N:
            raise ValueError(f"Meta satır sayısı ({len(meta)}) tensörle ({N}) uyuşmuyor.")
        src = {c: meta[c].values for c in meta.columns}
    else:
        src = arrays

    yk = _find_key(src.keys(), LABEL_KEYS, y_key)
    pk = _find_key(src.keys(), PART_KEYS, p_key)
    sk = _find_key(src.keys(), SESS_KEYS, s_key)
    if yk is None or pk is None:
        raise KeyError(f"Etiket ({yk}) veya katılımcı ({pk}) alanı bulunamadı. Mevcut: {sorted(src.keys())}. "
                       f"--y-key / --p-key ile belirtin.")
    if class_names is None:
        ck = _find_key(arrays.keys(), CLASSNAME_KEYS) if arrays else None
        if ck is not None and ck != yk and np.asarray(arrays[ck]).ndim == 1 and len(arrays[ck]) < 50:
            class_names = [str(c) for c in arrays[ck]]
    y = _decode_labels(src[yk], class_names)
    if label_map:
        y = np.array([label_map.get(v, v) for v in y])
    y = np.array([v.strip().lower() for v in y])

    part = np.array([str(v.decode() if isinstance(v, bytes) else v) for v in src[pk]])
    if np.all([s.isdigit() for s in part]):
        part = np.array([f"K{int(s):02d}" for s in part])
    sess = np.array([str(v) for v in src[sk]]) if sk is not None else np.array(["NA"] * N)

    meta_out = pd.DataFrame({"sample_id": np.arange(N), "participant": part, "session": sess, "class": y})
    return X, meta_out


def inspect_file(path):
    p = Path(path)
    print(f"Dosya: {p}  ({p.stat().st_size / 1e6:.1f} MB)" if p.is_file() else f"Klasör: {p}")
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=True) as z:
            for k in z.files:
                v = z[k]
                ex = v.ravel()[:8] if v.ndim <= 1 or v.size < 30 else ""
                print(f"  {k:24s} shape={v.shape} dtype={v.dtype} {ex}")
                if v.ndim == 1 and v.size < 100000 and v.dtype.kind in "OUSiu":
                    u, c = np.unique(v, return_counts=True)
                    if len(u) <= 40:
                        print(f"      benzersiz: {dict(zip([str(x) for x in u], c.tolist()))}")
    elif p.suffix == ".npy":
        v = np.load(p, mmap_mode="r")
        print(f"  shape={v.shape} dtype={v.dtype}")
    elif p.is_dir():
        files = sorted(p.rglob("*"))[:40]
        for f in files:
            print("  ", f.relative_to(p))
    elif p.suffix == ".csv":
        df = pd.read_csv(p)
        print(df.head(10).to_string())
        print(df.dtypes)


# ---------------------------------------------------------------------------
# Sinyal işleme (makale Bölüm 5.1-5.4)
# ---------------------------------------------------------------------------

class Grid:
    def __init__(self, cfg: Config, n_r: int, n_phi: int):
        self.r = cfg.r_min_cm + cfg.r_step_cm * np.arange(n_r)                       # cm
        self.phi = np.deg2rad(cfg.phi_min_deg + cfg.phi_step_deg * np.arange(n_phi))  # rad
        RR, PP = np.meshgrid(self.r, self.phi, indexing="ij")
        self.RR = RR.ravel()
        self.PP = PP.ravel()


def resample_time(A: np.ndarray, T: int) -> np.ndarray:
    """İlk eksen boyunca doğrusal yeniden örnekleme."""
    L = A.shape[0]
    if L == T:
        return A.copy()
    if L == 1:
        return np.repeat(A, T, axis=0)
    pos = np.linspace(0, L - 1, T)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, L - 1)
    w = (pos - i0).reshape([-1] + [1] * (A.ndim - 1))
    return A[i0] * (1 - w) + A[i1] * w


def active_segment(S: np.ndarray, cfg: Config):
    """Spesifikasyon 2.1. Dönüş: (ts, te, truncated, n_active) — ts/te koruma payı dahil, uçlar dahil."""
    T0 = S.shape[0]
    e = S.reshape(T0, -1).sum(axis=1)
    if cfg.energy_floor_pct is not None and cfg.energy_floor_pct >= 0:
        # Gürültü tabanı (MTI artığı, termal gürültü) tüm kareleri eşiğin üstüne taşımasın diye
        # pencere içi düşük yüzdelik çıkarılır. Spesifikasyon 2.1'den sapma: config'e yazılır.
        e = np.clip(e - np.percentile(e, cfg.energy_floor_pct), 0, None)
    k = max(1, cfg.smooth)
    e_s = np.convolve(e, np.ones(k) / k, mode="same")
    if e_s.max() <= 0:
        return 0, T0 - 1, True, T0
    mask = e_s > cfg.alpha * e_s.max()
    best_len, best_s, cur_s = 0, 0, None
    for t in range(T0 + 1):
        on = t < T0 and mask[t]
        if on and cur_s is None:
            cur_s = t
        elif not on and cur_s is not None:
            if t - cur_s > best_len:
                best_len, best_s = t - cur_s, cur_s
            cur_s = None
    s0, s1 = best_s, best_s + best_len - 1
    truncated = (s0 == 0) or (s1 == T0 - 1)
    ts, te = max(0, s0 - cfg.guard), min(T0 - 1, s1 + cfg.guard)
    return ts, te, bool(truncated), int(best_len)


def centroid_track(S: np.ndarray, grid: Grid, cfg: Config, beta: float):
    """Kare başına üst %q piksel, w = S^beta. Dönüş r [cm], phi [rad], e (kare enerjisi), valid maskesi."""
    T = S.shape[0]
    F = S.reshape(T, -1).astype(np.float64)
    k = max(cfg.q_min_pixels, int(math.ceil(cfg.q * F.shape[1])))
    idx = np.argpartition(-F, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(F, idx, axis=1)
    w = np.clip(vals, 0, None) ** beta
    wsum = w.sum(axis=1)
    valid = (F.max(axis=1) >= cfg.peak_min) & (wsum > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (w * grid.RR[idx]).sum(axis=1) / wsum
        phi = (w * grid.PP[idx]).sum(axis=1) / wsum
    r[~valid] = np.nan
    phi[~valid] = np.nan
    r, phi = _fill_nan(r), _fill_nan(phi)
    if np.all(np.isnan(r)):
        r = np.full(T, grid.r.mean())
        phi = np.zeros(T)
    return r, phi, F.sum(axis=1), valid


def _fill_nan(v):
    v = v.copy()
    ok = ~np.isnan(v)
    if ok.sum() == 0:
        return v
    if ok.sum() == 1:
        v[:] = v[ok][0]
        return v
    t = np.arange(len(v))
    v[~ok] = np.interp(t[~ok], t[ok], v[ok])
    return v


def projection_descriptors(u, v, cfg: Config, eps=1e-9):
    """Spesifikasyon 2.3 — makale Bölüm 5.3."""
    ut, vt = u - u.mean(), v - v.mean()
    if cfg.tukey_alpha > 0:
        win = tukey(len(ut), cfg.tukey_alpha)
        hu, hv = ut * win, vt * win
    else:
        hu, hv = ut, vt
    zu, zv = hilbert(hu), hilbert(hv)
    c = np.sum(zu * np.conj(zv))
    dpsi = np.angle(c)
    rho = np.abs(c) / np.sqrt(np.sum(np.abs(zu) ** 2) * np.sum(np.abs(zv) ** 2) + eps)

    C = np.cov(np.vstack([ut, vt]))
    lam, V = np.linalg.eigh(C)
    l2, l1 = max(lam[0], 0.0), max(lam[1], 0.0)
    kappa = np.sqrt(l2 / (l1 + eps))
    a = np.arctan2(V[1, 1], V[0, 1])

    A = 0.5 * np.sum(ut * np.roll(vt, -1) - np.roll(ut, -1) * vt)
    eta = A / (2 * np.pi * np.sqrt(l1 * l2) + eps)
    eta = float(np.clip(eta, -2.0, 2.0))  # dejenere (çizgisel) izlerde sayısal patlamayı sınırla

    return {
        "sin_dpsi": float(np.sin(dpsi)), "cos_dpsi": float(np.cos(dpsi)), "rho": float(rho),
        "kappa": float(kappa), "sin2a": float(np.sin(2 * a)), "cos2a": float(np.cos(2 * a)),
        "eta": eta, "rms_radius": float(np.sqrt(l1 + l2)),
        "dpsi_deg": float(np.degrees(dpsi)), "alpha_deg": float(np.degrees(a)),
        "std_x": float(np.std(u)), "std_y": float(np.std(v)),
    }


DESC_FEATURES = ["sin_dpsi", "cos_dpsi", "rho", "kappa", "sin2a", "cos2a", "eta"]
DESC_GROUPS = {
    "phase": ["sin_dpsi", "cos_dpsi", "rho"],
    "ellip": ["kappa", "sin2a", "cos2a"],
    "area": ["eta"],
}


def _series_feats(name, s):
    L = len(s)
    t = np.arange(L)
    slope = np.polyfit(t, s, 1)[0] if L > 1 and np.ptp(s) > 0 else 0.0
    c = s - s.mean()
    zc = np.sum(np.signbit(c[1:]) != np.signbit(c[:-1])) / max(1, L - 1)
    return {f"{name}_mean": s.mean(), f"{name}_std": s.std(), f"{name}_slope": slope,
            f"{name}_range": np.ptp(s), f"{name}_net": s[-1] - s[0], f"{name}_zc": zc}


def kinematic_features_default(S: np.ndarray, grid: Grid, cfg: Config):
    """
    Pilot rapordaki 20 özniteliğin yeniden uygulaması:
    R, PHI ve enerji serileri için mean, std, slope, range, net, zc (18) + R_vs_PHI + toplam_enerji.
    R [cm], PHI [derece]. R_vs_PHI = R aralığı / (R aralığı + yanal aralık [cm]).
    NOT: Özgün kod farklı tanımlar kullanıyorsa --kin-module ile özgün fonksiyonu verin.
    """
    r, phi, e, _ = centroid_track(S, grid, cfg, beta=cfg.beta_kin)
    feats = {}
    feats.update(_series_feats("R", r))
    feats.update(_series_feats("PHI", np.degrees(phi)))
    feats.update(_series_feats("E", e))
    lat = r * np.sin(phi)
    feats["R_vs_PHI"] = np.ptp(r) / (np.ptp(r) + np.ptp(lat) + 1e-9)
    feats["toplam_enerji"] = e.sum()
    return feats


DISPLACEMENT_SUFFIXES = ("_std", "_range", "_net", "_slope")


def amplitude_normalize(feats: dict, rms_radius_cm: float, mean_r_cm: float):
    """Yer değiştirme tabanlı R ve PHI özniteliklerini rms_radius'a böler (spesifikasyon 2.4)."""
    out = dict(feats)
    rr = max(rms_radius_cm, 0.25)
    phi_scale_deg = math.degrees(rr / max(mean_r_cm, 1.0))
    n_done = 0
    for k, v in feats.items():
        if not k.endswith(DISPLACEMENT_SUFFIXES):
            continue
        if k.upper().startswith("R_"):
            out[k] = v / rr
            n_done += 1
        elif k.upper().startswith("PHI_"):
            out[k] = v / phi_scale_deg
            n_done += 1
    return out, n_done


def load_kin_module(path):
    spec = importlib.util.spec_from_file_location("kin_module_user", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "features"):
        raise AttributeError(f"{path} içinde `features(S) -> dict` fonksiyonu yok.")
    return mod.features


def extract_all(X: np.ndarray, meta: pd.DataFrame, cfg: Config, kin_fn=None, verbose=True):
    """Her örnek için temel öznitelikler, tanımlayıcılar ve normalize öznitelikler."""
    N, T0, n_r, n_phi = X.shape
    grid = Grid(cfg, n_r, n_phi)
    rows_kin_full, rows_kin_seg, rows_desc = [], [], []
    amp_counts = []
    t_start = time.time()
    for i in range(N):
        S_raw = X[i]
        m = S_raw.max()
        S0 = S_raw / m if m > 0 else S_raw

        kin_full = kin_fn(S_raw) if kin_fn else kinematic_features_default(S_raw, grid, cfg)

        ts, te, trunc, n_act = active_segment(S0, cfg)
        seg = S0[ts:te + 1]
        Sseg = resample_time(seg, cfg.T)
        Sseg_for_kin = resample_time(S_raw[ts:te + 1], cfg.T)
        kin_seg = kin_fn(Sseg_for_kin) if kin_fn else kinematic_features_default(Sseg_for_kin, grid, cfg)

        r, phi, _, valid = centroid_track(Sseg, grid, cfg, beta=cfg.beta)
        x = r * np.sin(phi)
        y = r * np.cos(phi)
        d = projection_descriptors(x, y, cfg)
        d.update({"active_frames": n_act, "segment_frames": te - ts + 1, "truncated": int(trunc),
                  "valid_frac": float(valid.mean()), "mean_r_cm": float(r.mean()),
                  "ts": ts, "te": te})
        rows_kin_full.append(kin_full)
        rows_kin_seg.append(kin_seg)
        rows_desc.append(d)
        if verbose and (i + 1) % 500 == 0:
            el = time.time() - t_start
            print(f"  öznitelik çıkarımı {i + 1}/{N}  ({el:.0f} s)", flush=True)

    KF = pd.DataFrame(rows_kin_full).astype(float)
    KS = pd.DataFrame(rows_kin_seg).astype(float)
    D = pd.DataFrame(rows_desc)
    # genlik normalizasyonu
    KF_amp, KS_amp = [], []
    for i in range(N):
        a1, n1 = amplitude_normalize(KF.iloc[i].to_dict(), D.at[i, "rms_radius"], D.at[i, "mean_r_cm"])
        a2, _ = amplitude_normalize(KS.iloc[i].to_dict(), D.at[i, "rms_radius"], D.at[i, "mean_r_cm"])
        KF_amp.append(a1)
        KS_amp.append(a2)
        amp_counts.append(n1)
    KF_amp = pd.DataFrame(KF_amp)
    KS_amp = pd.DataFrame(KS_amp)
    n_amp = int(np.median(amp_counts)) if amp_counts else 0
    if n_amp == 0:
        print("[UYARI] Genlik normalizasyonu hiçbir özniteliğe uygulanamadı (R_*/PHI_* adları bulunamadı). "
              "'amp' varyantları 'none' ile aynı olacak.", file=sys.stderr)
    feats = {
        "kin_none": KF, "kin_amp": KF_amp, "kin_speed": KS, "kin_both": KS_amp,
        "desc": D[DESC_FEATURES].astype(float),
    }
    D = pd.concat([meta.reset_index(drop=True), D], axis=1)
    return feats, D, n_amp


# ---------------------------------------------------------------------------
# Varyantlar ve görevler
# ---------------------------------------------------------------------------

VARIANTS = {
    # ad: (kinematik öznitelik seti, tanımlayıcı grupları)
    "kin":              ("kin_none",  []),
    "kin+desc":         ("kin_none",  ["phase", "ellip", "area"]),
    "kin+desc+amp":     ("kin_amp",   ["phase", "ellip", "area"]),
    "kin+desc+speed":   ("kin_speed", ["phase", "ellip", "area"]),
    "kin+desc+norm":    ("kin_both",  ["phase", "ellip", "area"]),
    "kin+norm":         ("kin_both",  []),
    "kin+norm+phase":   ("kin_both",  ["phase"]),
    "kin+norm+ellip":   ("kin_both",  ["ellip"]),
    "kin+norm+area":    ("kin_both",  ["area"]),
    "desc":             (None,        ["phase", "ellip", "area"]),
}

TASK_VARIANTS = {
    "7class": list(VARIANTS.keys()),
    "wave_vs_circle": list(VARIANTS.keys()),
    "6class_osc": ["kin", "kin+desc+norm"],
}


def build_matrix(feats, variant):
    kin_key, groups = VARIANTS[variant]
    parts = []
    if kin_key is not None:
        parts.append(feats[kin_key].add_prefix("k_"))
    cols = [c for g in groups for c in DESC_GROUPS[g]]
    if cols:
        parts.append(feats["desc"][cols].add_prefix("d_"))
    M = pd.concat(parts, axis=1)
    return M.replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32), list(M.columns)


def task_labels(meta, task, cfg: Config):
    y = meta["class"].values.copy()
    if task == "7class":
        mask = np.ones(len(y), bool)
    elif task == "wave_vs_circle":
        mask = np.isin(y, [cfg.wave_label, cfg.circle_label])
    elif task == "6class_osc":
        mask = np.ones(len(y), bool)
        y = np.where(np.isin(y, [cfg.wave_label, cfg.circle_label]), "oscillatory", y)
    else:
        raise ValueError(task)
    return mask, y


def run_loso(X, y, groups, seeds, n_trees, n_jobs):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    classes = sorted(np.unique(y))
    parts = sorted(np.unique(groups))
    fold_rows, preds = [], []
    for seed in seeds:
        for p in parts:
            te = groups == p
            tr = ~te
            clf = RandomForestClassifier(n_estimators=n_trees, class_weight="balanced",
                                         random_state=seed, n_jobs=n_jobs)
            clf.fit(X[tr], y[tr])
            yp = clf.predict(X[te])
            f1c = f1_score(y[te], yp, labels=classes, average=None, zero_division=0)
            row = {"seed": seed, "test_participant": p, "n_test": int(te.sum()),
                   "acc": accuracy_score(y[te], yp),
                   "macro_f1": f1_score(y[te], yp, labels=classes, average="macro", zero_division=0),
                   "bal_acc": balanced_accuracy_score(y[te], yp)}
            for c, f in zip(classes, f1c):
                row[f"f1_{c}"] = f
            fold_rows.append(row)
            preds.append(pd.DataFrame({"idx": np.where(te)[0], "seed": seed, "participant": p,
                                       "y_true": y[te], "y_pred": yp}))
    return pd.DataFrame(fold_rows), pd.concat(preds, ignore_index=True), classes


# ---------------------------------------------------------------------------
# İstatistik
# ---------------------------------------------------------------------------

def per_participant(folds, metric):
    return folds.groupby("test_participant")[metric].mean()


def boot_ci_mean(v, n_boot, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_test(a: pd.Series, b: pd.Series, n_boot):
    """b - a, katılımcı birimiyle. Wilcoxon (kesin, iki yönlü) + bootstrap GA."""
    a, b = a.align(b, join="inner")
    d = (b - a).values
    n = len(d)
    res = {"n": n, "mean_a": a.mean(), "mean_b": b.mean(), "mean_diff": d.mean(),
           "median_diff": float(np.median(d)), "n_improved": int((d > 0).sum()),
           "n_worse": int((d < 0).sum())}
    lo, hi = boot_ci_mean(d, n_boot)
    res.update({"diff_ci95_low": lo, "diff_ci95_high": hi})
    if np.allclose(d, 0):
        res.update({"W": np.nan, "p_raw": 1.0, "effect_r": 0.0})
    else:
        try:
            w = wilcoxon(d, alternative="two-sided", method="exact" if n <= 25 else "auto")
        except TypeError:
            w = wilcoxon(d, alternative="two-sided")
        nz = int((d != 0).sum())
        # etki büyüklüğü: eşleştirilmiş sıra-iki serili korelasyon
        ranks = pd.Series(np.abs(d[d != 0])).rank().values
        rpos = ranks[d[d != 0] > 0].sum()
        rneg = ranks[d[d != 0] < 0].sum()
        r_rb = (rpos - rneg) / (rpos + rneg) if (rpos + rneg) > 0 else 0.0
        res.update({"W": float(w.statistic), "p_raw": float(w.pvalue), "effect_r": float(r_rb), "n_nonzero": nz})
    res["min_attainable_p"] = 2 / 2 ** n if n > 0 else np.nan
    return res


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bhattacharyya_gauss(A, B, reg=1e-6):
    m1, m2 = A.mean(0), B.mean(0)
    S1 = np.cov(A, rowvar=False) + reg * np.eye(A.shape[1])
    S2 = np.cov(B, rowvar=False) + reg * np.eye(B.shape[1])
    S = 0.5 * (S1 + S2)
    dm = m1 - m2
    t1 = 0.125 * dm @ np.linalg.solve(S, dm)
    _, ld = np.linalg.slogdet(S)
    _, ld1 = np.linalg.slogdet(S1)
    _, ld2 = np.linalg.slogdet(S2)
    t2 = 0.5 * (ld - 0.5 * (ld1 + ld2))
    return float(t1 + t2)


# ---------------------------------------------------------------------------
# Şekiller
# ---------------------------------------------------------------------------

def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


MM = 1 / 25.4


def _save(fig, outdir, name):
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", dpi=300, bbox_inches="tight")


def make_figures(outdir: Path, D: pd.DataFrame, folds_all: pd.DataFrame, preds_all: dict, classes7, cfg):
    plt = _setup_mpl()
    figdir = outdir / "figures"
    figdir.mkdir(exist_ok=True)

    # 1) Tanımlayıcı dağılımları (sınıf başına)
    cls = [c for c in DEFAULT_CLASSES if c in D["class"].unique()] or sorted(D["class"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(190 * MM, 55 * MM))
    for ax, (col, lab) in zip(axes, [("rho", "ρ (phase consistency)"), ("kappa", "κ (ellipticity)"),
                                     ("abs_eta", "|η| (normalized area)")]):
        data = [np.abs(D.loc[D["class"] == c, "eta"]).values if col == "abs_eta"
                else D.loc[D["class"] == c, col].values for c in cls]
        parts = ax.violinplot(data, showmedians=True, widths=0.8)
        for j, b in enumerate(parts["bodies"]):
            hl = cls[j] in (cfg.wave_label, cfg.circle_label)
            b.set_facecolor(OKABE_ITO[0] if cls[j] == cfg.circle_label else
                            OKABE_ITO[1] if cls[j] == cfg.wave_label else "#BBBBBB")
            b.set_alpha(0.8 if hl else 0.5)
        for k in ("cmedians", "cmins", "cmaxes", "cbars"):
            if k in parts:
                parts[k].set_color("#444444")
                parts[k].set_linewidth(0.6)
        ax.set_xticks(range(1, len(cls) + 1))
        ax.set_xticklabels(cls, rotation=45, ha="right")
        ax.set_ylabel(lab)
    fig.tight_layout()
    _save(fig, figdir, "fig_descriptor_distributions")
    plt.close(fig)

    # 2) Δψ polar histogram: wave vs circle
    fig = plt.figure(figsize=(90 * MM, 70 * MM))
    ax = fig.add_subplot(111, projection="polar")
    bins = np.linspace(-np.pi, np.pi, 25)
    for c, col in [(cfg.wave_label, OKABE_ITO[1]), (cfg.circle_label, OKABE_ITO[0])]:
        v = np.radians(D.loc[D["class"] == c, "dpsi_deg"].values)
        h, _ = np.histogram(v, bins=bins, density=True)
        ax.bar(bins[:-1], h, width=np.diff(bins), align="edge", alpha=0.55, color=col, label=c, edgecolor="none")
    ax.set_title("Δψ between range and lateral tracks", pad=12)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.15, -0.15), frameon=False)
    _save(fig, figdir, "fig_dpsi_polar")
    plt.close(fig)

    # 3) Katılımcı bazında eşleştirilmiş grafik (7 sınıf macro-F1)
    f7 = folds_all[folds_all["task"] == "7class"]
    a = per_participant(f7[f7["variant"] == "kin"], "macro_f1")
    b = per_participant(f7[f7["variant"] == "kin+desc+norm"], "macro_f1")
    fig, ax = plt.subplots(figsize=(90 * MM, 65 * MM))
    for p in a.index:
        up = b[p] >= a[p]
        ax.plot([0, 1], [a[p] * 100, b[p] * 100], "-o", ms=3, lw=0.9,
                color=OKABE_ITO[0] if up else OKABE_ITO[3])
        ax.text(1.04, b[p] * 100, p, va="center", fontsize=6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["kinematic", "+ descriptors + norm."])
    ax.set_xlim(-0.2, 1.3)
    ax.set_ylabel("LOSO macro-F1 (%)")
    _save(fig, figdir, "fig_per_participant")
    plt.close(fig)

    # 4) Circle tanınırlığı ve derinlik bileşeni
    pp = participant_style_table(D, folds_all, cfg)
    fig, ax = plt.subplots(figsize=(90 * MM, 65 * MM))
    ax.scatter(pp["circle_depth_ratio"], pp["f1_circle_kin"] * 100, s=14, color=OKABE_ITO[0])
    for p, r in pp.iterrows():
        ax.annotate(p, (r["circle_depth_ratio"], r["f1_circle_kin"] * 100), xytext=(3, 2),
                    textcoords="offset points", fontsize=6)
    ax.set_xlabel("circle: std(range) / std(lateral), median")
    ax.set_ylabel("circle F1, kinematic RF (%)")
    _save(fig, figdir, "fig_circle_depth_vs_f1")
    plt.close(fig)

    # 5) Karışıklık matrisleri (seed 0, satır normalize)
    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 80 * MM))
    for ax, var in zip(axes, ["kin", "kin+desc+norm"]):
        pr = preds_all[("7class", var)]
        pr = pr[pr["seed"] == pr["seed"].min()]
        cm = pd.crosstab(pd.Categorical(pr["y_true"], classes7), pd.Categorical(pr["y_pred"], classes7),
                         dropna=False).values.astype(float)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes7)):
            for j in range(len(classes7)):
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(classes7)))
        ax.set_yticks(range(len(classes7)))
        ax.set_xticklabels(classes7, rotation=45, ha="right")
        ax.set_yticklabels(classes7)
        ax.set_title(var)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.tight_layout()
    _save(fig, figdir, "fig_confusion_kin_vs_proposed")
    plt.close(fig)


def participant_style_table(D, folds_all, cfg):
    f7 = folds_all[folds_all["task"] == "7class"]
    rows = {}
    for p, g in D.groupby("participant"):
        circ = g[g["class"] == cfg.circle_label]
        wav = g[g["class"] == cfg.wave_label]
        act = g[g["class"] != "idle"]
        rows[p] = {
            "n_samples": len(g),
            "median_rms_radius_cm": act["rms_radius"].median(),
            "median_active_frames": act["active_frames"].median(),
            "truncated_frac": g["truncated"].mean(),
            "circle_depth_ratio": (circ["std_y"] / circ["std_x"].clip(lower=1e-6)).median(),
            "circle_rho_median": circ["rho"].median(),
            "circle_kappa_median": circ["kappa"].median(),
            "circle_abs_eta_median": circ["eta"].abs().median(),
            "wave_kappa_median": wav["kappa"].median(),
        }
    pp = pd.DataFrame(rows).T
    for var, tag in [("kin", "kin"), ("kin+desc+norm", "prop")]:
        sub = f7[f7["variant"] == var]
        pp[f"macro_f1_{tag}"] = per_participant(sub, "macro_f1")
        if f"f1_{cfg.circle_label}" in sub:
            pp[f"f1_circle_{tag}"] = per_participant(sub, f"f1_{cfg.circle_label}")
            pp[f"f1_wave_{tag}"] = per_participant(sub, f"f1_{cfg.wave_label}")
    pp["delta_macro_f1"] = pp["macro_f1_prop"] - pp["macro_f1_kin"]
    pp.index.name = "participant"
    return pp.astype(float)


# ---------------------------------------------------------------------------
# Rapor
# ---------------------------------------------------------------------------

def md_table(df: pd.DataFrame, floatfmt="{:.1f}", index=True):
    d = df.copy()
    if index:
        d = d.reset_index()
    cols = list(d.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, (float, np.floating)):
                cells.append("—" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def summarize(outdir: Path, cfg: Config, meta, D, folds_all, stats_df, pp, sep_df, rot, trunc_tab,
              n_amp, kin_source, runtime_s, importances):
    L = []
    L.append("# Pilot tanımlayıcı testi — otomatik özet\n")
    L.append(f"Oluşturma: {time.strftime('%Y-%m-%d %H:%M')} · süre {runtime_s / 60:.1f} dk · "
             f"kinematik öznitelik kaynağı: **{kin_source}** · amp-normalize edilen öznitelik sayısı: {n_amp}\n")
    L.append("> n = 7 katılımcı. Wilcoxon kesin testinde ulaşılabilecek en küçük p = 2/2^7 = 0.016; "
             "Holm düzeltmesinden sonra anlamlılık beklenmez. Sonuçlar yön ve büyüklük için okunmalı.\n")

    # veri
    L.append("## 1. Veri")
    cnt = meta.groupby(["participant", "class"]).size().unstack(fill_value=0)
    cnt["toplam"] = cnt.sum(axis=1)
    L.append(f"Toplam {len(meta)} örnek, {meta['participant'].nunique()} katılımcı, "
             f"{meta['session'].nunique()} farklı oturum kodu, T0 = {int(D['segment_frames'].max()) if len(D) else '?'} kare (en uzun segment).\n")
    L.append(md_table(cnt, "{:.0f}"))
    L.append("")

    # baseline yeniden üretimi
    f7 = folds_all[(folds_all["task"] == "7class")]
    kin_pp = per_participant(f7[f7["variant"] == "kin"], "acc") * 100
    rep = pd.Series(BASELINE_REPORT["per_participant"])
    common = kin_pp.index.intersection(rep.index)
    L.append("## 2. Temel modelin yeniden üretimi (RF, 7 sınıf, LOSO, accuracy)")
    L.append(f"Bu koşu: **%{kin_pp.mean():.1f}** · pilot rapor: %{BASELINE_REPORT['acc_mean']:.1f} · "
             f"fark {kin_pp.mean() - BASELINE_REPORT['acc_mean']:+.1f} puan.")
    if len(common):
        cmp_df = pd.DataFrame({"bu_kosu": kin_pp[common], "rapor": rep[common]})
        cmp_df.index.name = "participant"
        cmp_df["fark"] = cmp_df["bu_kosu"] - cmp_df["rapor"]
        L.append("\n" + md_table(cmp_df))
    ok = abs(kin_pp.mean() - BASELINE_REPORT["acc_mean"]) <= 2.0
    L.append("\n**Durum:** " + ("Temel model raporla uyumlu (±2 puan)." if ok else
                                "Temel model rapordan 2 puandan fazla sapıyor. Kinematik öznitelikler özgün "
                                "koddan farklı olabilir; --kin-module ile özgün fonksiyonu kullanın. "
                                "Kazançlar yine de aynı koşu içinde karşılaştırılabilir.") + "\n")

    # ana sonuç tabloları
    def task_table(task, metric_cols):
        sub = folds_all[folds_all["task"] == task]
        rows = []
        for var in TASK_VARIANTS[task]:
            s = sub[sub["variant"] == var]
            if s.empty:
                continue
            seed_means = s.groupby("seed")[["acc", "macro_f1", "bal_acc"] + metric_cols].mean()
            r = {"variant": var}
            for m in ["acc", "macro_f1", "bal_acc"] + metric_cols:
                r[m] = seed_means[m].mean() * 100
            r["macro_f1_sd_seed"] = seed_means["macro_f1"].std(ddof=0) * 100
            rows.append(r)
        return pd.DataFrame(rows).set_index("variant")

    wc = [f"f1_{cfg.wave_label}", f"f1_{cfg.circle_label}"]
    t7 = task_table("7class", [c for c in wc if c in folds_all.columns])
    L.append("## 3. Ana sonuç — 7 sınıf, LOSO, 3 seed ortalaması (%)")
    L.append(md_table(t7))
    L.append("")
    tb = task_table("wave_vs_circle", [])
    L.append("## 4. İkili görev — wave vs circle, LOSO (%)")
    L.append("Şans düzeyi bal_acc = %50. TV alt sınırı = 2·bal_acc − 1.\n")
    tb["tv_lower"] = (2 * tb["bal_acc"] / 100 - 1).clip(lower=0) * 100
    L.append(md_table(tb))
    L.append("")
    t6 = task_table("6class_osc", [])
    L.append("## 5. 6 sınıf (wave + circle → oscillatory), LOSO (%)")
    L.append("Pilot raporda RF: %91.8.\n")
    L.append(md_table(t6))
    L.append("")

    # istatistik
    L.append("## 6. Eşleştirilmiş testler (katılımcı birimi, seed ortalamalı)")
    L.append("`b − a` farkı puan cinsinden. p_holm aynı aile içinde Holm düzeltmeli.\n")
    sd = stats_df.copy()
    for c in ["mean_a", "mean_b", "mean_diff", "median_diff", "diff_ci95_low", "diff_ci95_high"]:
        sd[c] = sd[c] * 100
    show = sd[["family", "a", "b", "metric", "n", "mean_a", "mean_b", "mean_diff", "diff_ci95_low",
               "diff_ci95_high", "n_improved", "n_worse", "p_raw", "p_holm", "effect_r"]]
    L.append(md_table(show.set_index("family"), "{:.3f}"))
    L.append("")

    # katılımcı
    L.append("## 7. Katılımcı bazında stil ve kazanç")
    ppd = pp.copy()
    for c in [c for c in ppd.columns if c.startswith(("macro_f1", "f1_", "delta"))]:
        ppd[c] = ppd[c] * 100
    ppd["truncated_frac"] = ppd["truncated_frac"] * 100
    L.append(md_table(ppd, "{:.2f}"))
    L.append("")
    L.append("### Spearman korelasyonları (n = 7, yalnızca yön için)")
    corr_rows = []
    for x, yv, why in [
        ("circle_depth_ratio", "f1_circle_kin", "circle tanınırlığı ↔ derinlik bileşeni (H1 öngörüsü: pozitif)"),
        ("circle_rho_median", "f1_circle_kin", "circle tanınırlığı ↔ faz tutarlılığı"),
        ("median_rms_radius_cm", "delta_macro_f1", "normalizasyon kazancı ↔ genlik (H3 öngörüsü: negatif)"),
        ("median_active_frames", "delta_macro_f1", "normalizasyon kazancı ↔ süre (H3 öngörüsü: pozitif)"),
        ("median_rms_radius_cm", "macro_f1_kin", "temel başarı ↔ genlik"),
    ]:
        if x in pp and yv in pp:
            if pp[x].nunique() < 2 or pp[yv].nunique() < 2:
                r, p = np.nan, np.nan
            else:
                r, p = spearmanr(pp[x], pp[yv])
            corr_rows.append({"x": x, "y": yv, "spearman_rho": r, "p": p, "yorum": why})
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(outdir / "P_style_correlations.csv", index=False)
    L.append(md_table(corr_df.set_index("x"), "{:.3f}"))
    L.append("")

    # ayrışabilirlik / dağılımlar
    L.append("## 8. Tanımlayıcı dağılımları (sınıf başına medyan [IQR])")
    L.append(md_table(sep_df, "{:.3f}", index=True))
    L.append("")
    L.append("## 9. Dönüş yönü (yalnız circle örnekleri)")
    L.append(md_table(rot.set_index("participant"), "{:.2f}"))
    L.append("\nPilotta tüm daireler saat yönünde istendi. `frac_eta_neg` tek bir işarette toplanıyorsa yön "
             "bilgisi izde var demektir; işaretin cw/ccw karşılığı eksen konvansiyonuna bağlıdır.\n")
    L.append("## 10. Kesilme (truncation) oranı, T0 pencere sınırı (%)")
    L.append(md_table(trunc_tab * 100, "{:.1f}"))
    L.append("")
    L.append("## 11. Öznitelik önemi (RF, kin+desc+norm, tüm veri, impurity)")
    imp_t = importances.head(15).to_frame("importance")
    imp_t.index.name = "feature"
    L.append(md_table(imp_t, "{:.4f}"))
    L.append("")

    # karar özeti
    L.append("## 12. Otomatik karar özeti")
    get = lambda var, col: t7.loc[var, col] if var in t7.index and col in t7.columns else np.nan
    dc = get("kin+desc", f"f1_{cfg.circle_label}") - get("kin", f"f1_{cfg.circle_label}")
    dm = get("kin+desc+norm", "macro_f1") - get("kin", "macro_f1")
    dn = get("kin+norm", "macro_f1") - get("kin", "macro_f1")
    db = (tb.loc["kin+desc", "bal_acc"] - tb.loc["kin", "bal_acc"]) if {"kin", "kin+desc"} <= set(tb.index) else np.nan
    L.append(f"- Tanımlayıcılar circle F1'ini **{dc:+.1f}** puan değiştirdi (7 sınıf).")
    L.append(f"- Tanımlayıcılar wave–circle ikili bal_acc'ı **{db:+.1f}** puan değiştirdi.")
    L.append(f"- Normalizasyon tek başına macro-F1'i **{dn:+.1f}**, tanımlayıcı + normalizasyon **{dm:+.1f}** puan değiştirdi.")
    verdict = []
    if not np.isnan(dc):
        if dc >= 5:
            verdict.append("Tanımlayıcılar pilot veride circle'ı belirgin iyileştiriyor: H2 için ön kanıt.")
        elif dc >= 1:
            verdict.append("Tanımlayıcıların circle etkisi küçük ama pozitif: yeni veride circle_H ile daha net olmalı.")
        else:
            verdict.append("Tanımlayıcılar pilot circle'ını iyileştirmiyor. Beklenen durum: pilot daireler çoğunlukla "
                           "yüze dönük düzlemde (circle_V), kesitte gözlenemez. H1 ile tutarlı; circle_H ayrımı şart.")
    cr = corr_df.loc[corr_df["x"] == "circle_depth_ratio", "spearman_rho"]
    if len(cr) and not np.isnan(cr.iloc[0]):
        verdict.append(f"Circle tanınırlığı ile derinlik oranı arasında Spearman ρ = {cr.iloc[0]:+.2f} "
                       + ("(H1 öngörüsüyle aynı yönde)." if cr.iloc[0] > 0 else "(H1 öngörüsüyle ters yönde, incelenmeli)."))
    if not np.isnan(dn):
        verdict.append("Normalizasyon pilot veride " + ("kazanç sağlıyor." if dn > 0.5 else
                       "anlamlı kazanç sağlamıyor; H3 yeni veride doğrudan test edilmeli."))
    for v in verdict:
        L.append(f"- {v}")
    L.append("")
    L.append("## Dosyalar")
    for f in sorted(outdir.glob("*.csv")) + sorted((outdir / "figures").glob("*.pdf")):
        L.append(f"- `{f.relative_to(outdir)}`")
    (outdir / "summary.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------

def write_env(outdir: Path):
    import sklearn, scipy, matplotlib
    lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}",
             f"processor {platform.processor() or platform.machine()}", f"cpu_count {os.cpu_count()}",
             f"numpy {np.__version__}", f"scipy {scipy.__version__}", f"pandas {pd.__version__}",
             f"scikit-learn {sklearn.__version__}", f"matplotlib {matplotlib.__version__}"]
    (outdir / "env.txt").write_text("\n".join(lines) + "\n")


def run(args, X=None, meta=None):
    t0 = time.time()
    cfg = Config()
    for k in ["T", "alpha", "guard", "q", "beta", "n_trees", "n_jobs", "tukey_alpha", "energy_floor_pct"]:
        v = getattr(args, k, None)
        if v is not None:
            setattr(cfg, k, v)
    if args.quick:
        cfg.seeds = (0,)
        cfg.n_trees = min(cfg.n_trees, 100)
        cfg.n_boot = 2000
    if args.seeds:
        cfg.seeds = tuple(int(s) for s in args.seeds.split(","))
    cfg.wave_label = args.wave_label
    cfg.circle_label = args.circle_label

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    write_env(outdir)

    if X is None:
        label_map = json.loads(args.label_map) if args.label_map else None
        class_names = args.class_names.split(",") if args.class_names else None
        X, meta = load_dataset(args.data, args.meta, args.x_key, args.y_key, args.p_key, args.s_key,
                               class_names, label_map, args.n_r, args.n_phi)
    print(f"Veri: X {X.shape}, {meta['participant'].nunique()} katılımcı, sınıflar {sorted(meta['class'].unique())}")
    for need in (cfg.wave_label, cfg.circle_label):
        if need not in set(meta["class"]):
            raise ValueError(f"'{need}' sınıfı veride yok. --wave-label/--circle-label veya --label-map kullanın.")
    if args.participants:
        keep = meta["participant"].isin(args.participants.split(","))
        X, meta = X[keep.values], meta[keep].reset_index(drop=True)

    kin_fn, kin_source = None, "yeniden uygulama (kinematic_features_default)"
    if args.kin_module:
        kin_fn = load_kin_module(args.kin_module)
        kin_source = f"özgün modül ({args.kin_module})"

    cfg_d = asdict(cfg)
    cfg_d.update({"data": str(args.data), "meta": args.meta, "kin_source": kin_source,
                  "n_samples": int(len(meta)), "T0": int(X.shape[1])})
    (outdir / "config_used.json").write_text(json.dumps(cfg_d, indent=2, ensure_ascii=False, default=str))

    print("Öznitelik çıkarımı...")
    feats, D, n_amp = extract_all(X, meta, cfg, kin_fn)
    D.to_csv(outdir / "P_descriptors.csv", index=False)
    pd.concat([meta, feats["kin_none"].add_prefix("kin_")], axis=1).to_csv(outdir / "P_kinematic_features.csv",
                                                                          index=False)

    groups = meta["participant"].values
    folds_all, preds_all = [], {}
    classes7 = None
    n_jobs_total = sum(len(v) for v in TASK_VARIANTS.values())
    j = 0
    for task, variants in TASK_VARIANTS.items():
        mask, y = task_labels(meta, task, cfg)
        for var in variants:
            j += 1
            Xm, cols = build_matrix(feats, var)
            t1 = time.time()
            folds, preds, classes = run_loso(Xm[mask], y[mask], groups[mask], cfg.seeds, cfg.n_trees, cfg.n_jobs)
            preds["idx"] = np.where(mask)[0][preds["idx"].values]
            folds.insert(0, "variant", var)
            folds.insert(0, "task", task)
            folds_all.append(folds)
            preds_all[(task, var)] = preds
            if task == "7class" and classes7 is None:
                classes7 = [c for c in DEFAULT_CLASSES if c in classes] + [c for c in classes if c not in DEFAULT_CLASSES]
            print(f"  [{j}/{n_jobs_total}] {task:15s} {var:16s} macro-F1 {folds['macro_f1'].mean() * 100:5.1f}  "
                  f"acc {folds['acc'].mean() * 100:5.1f}  ({time.time() - t1:.0f} s)", flush=True)
    folds_all = pd.concat(folds_all, ignore_index=True)
    folds_all.to_csv(outdir / "P_loso_folds.csv", index=False)
    pred_df = pd.concat([p.assign(task=t, variant=v) for (t, v), p in preds_all.items()], ignore_index=True)
    pred_df = pred_df.merge(meta[["sample_id", "session"]], left_on="idx", right_on="sample_id", how="left")
    pred_df.drop(columns=["idx"]).to_csv(outdir / "P_predictions.csv", index=False)

    # özet tablo (CSV)
    summ = (folds_all.groupby(["task", "variant", "seed"]).mean(numeric_only=True)
            .groupby(["task", "variant"]).agg(["mean", "std"]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(outdir / "P_loso_summary.csv")

    # istatistik
    comps = [
        ("7class_main", "7class", "kin", "kin+desc", "macro_f1"),
        ("7class_main", "7class", "kin", "kin+norm", "macro_f1"),
        ("7class_main", "7class", "kin", "kin+desc+norm", "macro_f1"),
        ("7class_main", "7class", "kin+norm", "kin+desc+norm", "macro_f1"),
        ("7class_circle", "7class", "kin", "kin+desc", f"f1_{cfg.circle_label}"),
        ("7class_circle", "7class", "kin", "kin+desc+norm", f"f1_{cfg.circle_label}"),
        ("binary", "wave_vs_circle", "kin", "kin+desc", "bal_acc"),
        ("binary", "wave_vs_circle", "kin", "kin+desc+norm", "bal_acc"),
    ]
    st = []
    for fam, task, a, b, metric in comps:
        sub = folds_all[folds_all["task"] == task]
        ra = per_participant(sub[sub["variant"] == a], metric)
        rb = per_participant(sub[sub["variant"] == b], metric)
        r = paired_test(ra, rb, cfg.n_boot)
        r.update({"family": fam, "task": task, "a": a, "b": b, "metric": metric})
        st.append(r)
    stats_df = pd.DataFrame(st)
    stats_df["p_holm"] = np.nan
    for fam, idx in stats_df.groupby("family").groups.items():
        stats_df.loc[idx, "p_holm"] = holm(stats_df.loc[idx, "p_raw"].values)
    stats_df.to_csv(outdir / "P_wilcoxon.csv", index=False)

    # katılımcı tablosu
    pp = participant_style_table(D, folds_all, cfg)
    pp.to_csv(outdir / "P_per_participant.csv")

    # dağılımlar ve ayrışabilirlik
    rows = {}
    for c, g in D.groupby("class"):
        r = {}
        for col in ["rho", "kappa", "eta", "rms_radius", "active_frames"]:
            v = g[col].abs() if col == "eta" else g[col]
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            r[f"{'abs_eta' if col == 'eta' else col}_med"] = med
            r[f"{'abs_eta' if col == 'eta' else col}_iqr"] = q3 - q1
        rows[c] = r
    sep_df = pd.DataFrame(rows).T
    sep_df.index.name = "class"
    sep_df.to_csv(outdir / "P_descriptor_stats.csv")

    W = D[D["class"] == cfg.wave_label][["rho", "kappa", "eta"]].assign(eta=lambda d: d["eta"].abs()).values
    Cc = D[D["class"] == cfg.circle_label][["rho", "kappa", "eta"]].assign(eta=lambda d: d["eta"].abs()).values
    bh = {"pooled": bhattacharyya_gauss(W, Cc)}
    for p in sorted(D["participant"].unique()):
        w = D[(D["participant"] == p) & (D["class"] == cfg.wave_label)][["rho", "kappa", "eta"]].assign(
            eta=lambda d: d["eta"].abs()).values
        c = D[(D["participant"] == p) & (D["class"] == cfg.circle_label)][["rho", "kappa", "eta"]].assign(
            eta=lambda d: d["eta"].abs()).values
        if len(w) > 5 and len(c) > 5:
            bh[p] = bhattacharyya_gauss(w, c)
    tb = folds_all[folds_all["task"] == "wave_vs_circle"]
    tv_rows = []
    for var in TASK_VARIANTS["wave_vs_circle"]:
        ba = tb[tb["variant"] == var].groupby("seed")["bal_acc"].mean().mean()
        tv_rows.append({"pair": "wave-circle", "observation": "pilot_slice", "variant": var,
                        "bal_acc_loso": ba, "tv_lower": max(0.0, 2 * ba - 1),
                        "bhattacharyya_rho_kappa_abseta_pooled": bh["pooled"]})
    pd.DataFrame(tv_rows).to_csv(outdir / "P_tv_wave_circle.csv", index=False)
    pd.Series(bh, name="bhattacharyya").to_csv(outdir / "P_bhattacharyya_by_participant.csv")

    # dönüş yönü
    rot_rows = []
    for p, g in D[D["class"] == cfg.circle_label].groupby("participant"):
        sgn_eta = np.sign(g["eta"])
        sgn_dpsi = np.sign(g["sin_dpsi"])
        rot_rows.append({"participant": p, "n": len(g), "frac_eta_neg": (sgn_eta < 0).mean(),
                         "frac_dpsi_neg": (sgn_dpsi < 0).mean(),
                         "sign_agreement_eta_dpsi": (sgn_eta == sgn_dpsi).mean(),
                         "median_abs_eta": g["eta"].abs().median()})
    rot = pd.DataFrame(rot_rows)
    rot.to_csv(outdir / "P_rotation.csv", index=False)

    trunc_tab = D.pivot_table(index="participant", columns="class", values="truncated", aggfunc="mean")
    trunc_tab["all"] = D.groupby("participant")["truncated"].mean()
    trunc_tab.to_csv(outdir / "P_truncation.csv")

    # öznitelik önemi
    from sklearn.ensemble import RandomForestClassifier
    mask, y = task_labels(meta, "7class", cfg)
    Xm, cols = build_matrix(feats, "kin+desc+norm")
    rf = RandomForestClassifier(n_estimators=cfg.n_trees, class_weight="balanced", random_state=0, n_jobs=cfg.n_jobs)
    rf.fit(Xm, y)
    imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False)
    imp.to_csv(outdir / "P_feature_importance.csv", header=["importance"])

    print("Şekiller...")
    try:
        make_figures(outdir, D, folds_all, preds_all, classes7, cfg)
    except Exception as e:  # şekil hatası analizi durdurmasın
        print(f"[UYARI] Şekil üretimi başarısız: {e}", file=sys.stderr)

    summarize(outdir, cfg, meta, D, folds_all, stats_df, pp, sep_df, rot, trunc_tab, n_amp, kin_source,
              time.time() - t0, imp)
    print(f"Bitti: {outdir / 'summary.md'}  ({(time.time() - t0) / 60:.1f} dk)")
    return outdir


# ---------------------------------------------------------------------------
# Sentetik veri (yalnız --selftest)
# ---------------------------------------------------------------------------

def synthetic_dataset(n_per_class=24, n_part=7, T0=30, seed=0):
    """Fiziksel olarak makul, küçük bir sentetik veri seti: frontal daireler kesitte wave'e benzer."""
    rng = np.random.default_rng(seed)
    cfg = Config()
    grid = Grid(cfg, 21, 19)
    rgrid, pgrid = np.meshgrid(grid.r, grid.phi, indexing="ij")
    X, rows = [], []
    for pi in range(n_part):
        amp = rng.uniform(0.6, 1.3)
        speed = rng.uniform(0.7, 1.2)
        tilt = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8][pi % 7]  # dairenin derinlik bileşeni
        for c in DEFAULT_CLASSES:
            for k in range(n_per_class):
                t = np.linspace(0, 1, T0)
                on = np.clip((t - 0.15) / (0.6 / speed), 0, 1)
                act = (t > 0.12) & (t < 0.15 + 0.6 / speed)
                x0, y0, a = rng.normal(0, 1), 30 + rng.normal(0, 1), 7.5 * amp
                if c == "push":
                    x, y = x0 + 0 * t, y0 - 12 * amp * on
                elif c == "pull":
                    x, y = x0 + 0 * t, y0 - 6 + 10 * amp * on
                elif c == "swipe_right":
                    x, y = x0 - 12 * amp + 24 * amp * on, y0 + 0 * t
                elif c == "swipe_left":
                    x, y = x0 + 12 * amp - 24 * amp * on, y0 + 0 * t
                elif c == "wave":
                    x, y = x0 + a * np.sin(2 * np.pi * 2.5 * on), y0 + 0.3 * rng.normal(size=T0)
                elif c == "circle":
                    ang = -2 * np.pi * on
                    z = a * np.sin(ang)
                    x = x0 + a * np.cos(ang)
                    y = y0 + tilt * a * np.sin(ang) + z ** 2 / (2 * y0)
                else:
                    x, y = x0 + 0.3 * rng.normal(size=T0), y0 + 0.3 * rng.normal(size=T0)
                r = np.sqrt(x ** 2 + y ** 2)
                ph = np.arctan2(x, y)
                S = np.zeros((T0, 21, 19), np.float32)
                for ti in range(T0):
                    lvl = 1.0 if (act[ti] or c == "idle") else 0.02
                    if c == "idle":
                        lvl = 0.25
                    S[ti] = lvl * np.exp(-((rgrid - r[ti]) ** 2) / (2 * 3.0 ** 2)
                                         - ((pgrid - ph[ti]) ** 2) / (2 * np.radians(8) ** 2))
                S += 0.04 * rng.random(S.shape).astype(np.float32)
                S = np.clip(S / S.max(), 0, 1)
                X.append(S)
                rows.append({"participant": f"K{pi + 1:02d}", "session": f"S{k % 4 + 1:02d}", "class": c})
    meta = pd.DataFrame(rows)
    meta.insert(0, "sample_id", np.arange(len(meta)))
    return np.stack(X), meta


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="Veri: .npz / .npy / .pkl / klasör")
    ap.add_argument("--meta", help="Meta CSV (etiket, katılımcı, oturum; klasörde dosya yolu)")
    ap.add_argument("--out", default="results_pilot")
    ap.add_argument("--inspect", metavar="DOSYA", help="Dosya içeriğini göster ve çık")
    ap.add_argument("--selftest", action="store_true", help="Sentetik veriyle hızlı uçtan uca test")
    ap.add_argument("--quick", action="store_true", help="Tek seed, 100 ağaç (deneme koşusu)")
    ap.add_argument("--kin-module", help="Özgün kinematik öznitelik fonksiyonu: features(S)->dict içeren .py")
    ap.add_argument("--x-key"); ap.add_argument("--y-key"); ap.add_argument("--p-key"); ap.add_argument("--s-key")
    ap.add_argument("--class-names", help="Tamsayı etiketler için virgüllü sınıf listesi (etiket sırasıyla)")
    ap.add_argument("--label-map", help='JSON: {"daire":"circle", "el_salla":"wave"}')
    ap.add_argument("--wave-label", default="wave")
    ap.add_argument("--circle-label", default="circle")
    ap.add_argument("--participants", help="Yalnız bu katılımcılar (virgüllü)")
    ap.add_argument("--n-r", type=int, default=21)
    ap.add_argument("--n-phi", type=int, default=19)
    ap.add_argument("--seeds", help="Virgüllü seed listesi (varsayılan 0,1,2)")
    ap.add_argument("--n-trees", dest="n_trees", type=int)
    ap.add_argument("--n-jobs", dest="n_jobs", type=int)
    ap.add_argument("--T", type=int); ap.add_argument("--alpha", type=float); ap.add_argument("--guard", type=int)
    ap.add_argument("--q", type=float); ap.add_argument("--beta", type=float)
    ap.add_argument("--tukey-alpha", dest="tukey_alpha", type=float)
    ap.add_argument("--energy-floor-pct", dest="energy_floor_pct", type=float,
                    help="Aktif segmentte çıkarılan enerji tabanı yüzdeliği (varsayılan 10; -1 kapalı)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.inspect:
        inspect_file(args.inspect)
        return
    if args.selftest:
        print("Self-test: sentetik veri üretiliyor...")
        X, meta = synthetic_dataset(n_per_class=12)
        args.quick = True
        if args.out == "results_pilot":
            args.out = str(Path(tempfile.gettempdir()) / "pilot_selftest")
        run(args, X, meta)
        s = (Path(args.out) / "summary.md").read_text(encoding="utf-8")
        assert "Ana sonuç" in s and (Path(args.out) / "P_loso_folds.csv").exists()
        print("SELFTEST OK")
        return
    if not args.data:
        build_parser().error("--data gerekli (ya da --selftest / --inspect)")
    run(args)


if __name__ == "__main__":
    main()
