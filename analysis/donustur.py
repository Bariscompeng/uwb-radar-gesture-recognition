# -*- coding: utf-8 -*-
"""donustur.py — dataset/K0x/*.npz oturum dosyalarını tek pilot.npz'ye birleştirir.

Çıktı: X (N,30,21,19) float32, y (str), participant (str), session (str), class_names.
Etiket kodlaması dosyalardaki meta["gestures"] sözlüğünden okunur (1..7).
"""
import glob
import json
import os
import sys

import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset")
dst = sys.argv[2] if len(sys.argv) > 2 else "pilot.npz"

Xs, ys, ps, ss = [], [], [], []
gest_ref = None
for f in sorted(glob.glob(os.path.join(src, "**", "*.npz"), recursive=True)):
    with np.load(f, allow_pickle=True) as d:
        meta = json.loads(str(d["meta"]))
        if meta.get("mock"):
            print(f"atlandı (mock): {f}")
            continue
        gest = {int(k): v for k, v in meta["gestures"].items()}
        if gest_ref is None:
            gest_ref = gest
        assert gest == gest_ref, f"etiket kodlaması farklı: {f}"
        a = meta["arena"]
        assert (a["r_min"], a["r_max"], a["r_res"], a["phi_min"], a["phi_max"], a["phi_res"]) == \
               (10.0, 50.0, 2.0, -45.0, 45.0, 5.0), f"arena farklı: {f}"
        X, y = d["X"], d["y"]
        kisi = meta["kisi_id"]
        sess = f"{kisi}_S{int(meta['oturum']):02d}"
        Xs.append(X.astype(np.float32))
        ys.extend(gest[int(v)] for v in y)
        ps.extend([kisi] * len(y))
        ss.extend([sess] * len(y))

X = np.concatenate(Xs)
np.savez(dst, X=X, y=np.array(ys), participant=np.array(ps), session=np.array(ss),
         class_names=np.array([gest_ref[k] for k in sorted(gest_ref)]))
print(f"{dst}: X {X.shape}, {len(set(ps))} katılımcı, {len(set(ss))} oturum")
