# -*- coding: utf-8 -*-
"""cnn_ozet.py — CNN LOSO (cnn_loso_e80.csv) ve RF LOSO (rf.json) sonuçlarını özetler, Wilcoxon testi yapar."""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "cnn_rf_loso")
cnn = pd.read_csv(os.path.join(D, "cnn_loso_e80.csv"))
rf = pd.DataFrame(json.load(open(os.path.join(D, "rf.json"), encoding="utf-8"))["rf_loso"])

print(f"CNN koşu sayısı: {len(cnn)} (seed x kat)\n")
print("Seed bazında LOSO doğruluğu (7 katın ortalaması, %):")
for name, df in (("CNN", cnn), ("RF", rf)):
    s = df.groupby("seed")["acc"].mean() * 100
    print(f"  {name}: " + ", ".join(f"seed{k}={v:.1f}" for k, v in s.items())
          + f"  | ort={s.mean():.1f}, seedler arası SD={s.std(ddof=0):.2f}")

c = cnn.groupby("kisi")[["acc", "macro_f1"]].mean() * 100
r = rf.groupby("kisi")[["acc", "macro_f1"]].mean() * 100
t = pd.DataFrame({"CNN_acc": c["acc"], "RF_acc": r["acc"], "fark": c["acc"] - r["acc"],
                  "CNN_F1": c["macro_f1"], "RF_F1": r["macro_f1"]}).round(1)
print("\nKatılımcı bazında 3 seed ortalaması (%):")
print(t.to_string())
print(f"\nOrtalama ± SD (katılımcılar arası, ddof=1): CNN {c['acc'].mean():.1f} ± {c['acc'].std():.1f}, "
      f"RF {r['acc'].mean():.1f} ± {r['acc'].std():.1f}, fark {(c['acc']-r['acc']).mean():+.1f}")
print(f"CNN macro-F1 ort: {c['macro_f1'].mean():.1f}, RF macro-F1 ort: {r['macro_f1'].mean():.1f}")

w = wilcoxon(c["acc"], r["acc"], alternative="two-sided")
wf = wilcoxon(c["macro_f1"], r["macro_f1"], alternative="two-sided")
print(f"\nWilcoxon işaretli sıra (n=7, iki yönlü, katılımcı başına 3 seed ortalaması):")
print(f"  doğruluk: W={w.statistic:.1f}, p={w.pvalue:.4f}  (CNN>RF olan katılımcı: {(c['acc']>r['acc']).sum()}/7)")
print(f"  macro-F1: W={wf.statistic:.1f}, p={wf.pvalue:.4f}")
t.to_csv(os.path.join(D, "katilimci_ozet.csv"))
