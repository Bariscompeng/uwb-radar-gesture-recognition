# Tablo 10 için ek veriler (pilot, RF, LOSO, 3 seed)

## 1. Sınıf bazında F1 (7 sınıf)
| ölçüt (%) | kin | kin+desc | fark (desc − kin) |
|---|---|---|---|
| acc | 83.6 | 84.9 | 1.3 |
| macro_f1 | 83.3 | 84.6 | 1.3 |
| f1_push | 95.4 | 95.4 | -0.0 |
| f1_pull | 90.2 | 91.6 | 1.3 |
| f1_swipe_right | 91.2 | 91.6 | 0.4 |
| f1_swipe_left | 91.8 | 91.7 | -0.0 |
| f1_wave | 66.1 | 69.4 | 3.3 |
| f1_circle | 58.5 | 61.6 | 3.1 |
| f1_idle | 90.1 | 91.0 | 0.9 |

## 2. Katılımcı bazında sonuçlar (7 sınıf, seed ortalaması, %)
| katılımcı | acc_kin | macroF1_kin | F1_wave_kin | F1_circle_kin | acc_desc | macroF1_desc | F1_wave_desc | F1_circle_desc |
|---|---|---|---|---|---|---|---|---|
| K01 | 83.3 | 82.7 | 59.6 | 48.9 | 83.7 | 83.0 | 57.0 | 49.0 |
| K02 | 84.1 | 84.0 | 69.6 | 64.8 | 85.0 | 84.6 | 75.0 | 62.2 |
| K03 | 90.8 | 91.0 | 73.5 | 78.9 | 92.5 | 92.6 | 79.0 | 82.4 |
| K04 | 86.4 | 86.4 | 69.9 | 65.7 | 84.0 | 84.0 | 63.1 | 59.6 |
| K05 | 78.1 | 76.8 | 65.7 | 34.6 | 80.2 | 79.3 | 68.1 | 46.1 |
| K06 | 81.9 | 82.3 | 60.3 | 66.1 | 84.9 | 85.2 | 70.7 | 70.1 |
| K07 | 80.4 | 80.1 | 64.2 | 50.6 | 83.7 | 83.4 | 72.7 | 61.6 |
| ortalama | 83.6 | 83.3 | 66.1 | 58.5 | 84.9 | 84.6 | 69.4 | 61.6 |

## 3. Katılımcı bazında icra stili
| katılımcı | circle_depth_ratio | median_rms_radius_cm | median_active_frames | truncated_frac |
|---|---|---|---|---|
| K01 | 0.40 | 3.96 | 15.00 | 51.49 |
| K02 | 0.65 | 4.26 | 17.00 | 58.18 |
| K03 | 0.23 | 4.38 | 16.00 | 55.36 |
| K04 | 0.42 | 4.47 | 18.00 | 49.03 |
| K05 | 0.72 | 5.14 | 25.00 | 67.36 |
| K06 | 0.34 | 5.09 | 17.00 | 55.74 |
| K07 | 0.37 | 4.44 | 19.00 | 68.55 |

**Tablo 10 [verify] teyidi:** circle range/lateral oranı 0.23–0.72

## 4. wave–circle ikili görev, balanced accuracy (%)
| katılımcı | kin | kin+desc |
|---|---|---|
| K01 | 63.5 | 62.0 |
| K02 | 67.0 | 68.4 |
| K03 | 78.1 | 78.0 |
| K04 | 73.6 | 66.7 |
| K05 | 60.6 | 63.4 |
| K06 | 71.7 | 78.3 |
| K07 | 63.0 | 72.0 |
| ortalama | 68.2 | 69.8 |
