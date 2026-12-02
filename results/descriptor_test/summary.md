# Pilot tanımlayıcı testi — otomatik özet

Oluşturma: 2026-10-22 17:51 · süre 11.1 dk · kinematik öznitelik kaynağı: **özgün modül (kin_ozgun.py)** · amp-normalize edilen öznitelik sayısı: 8

> n = 7 katılımcı. Wilcoxon kesin testinde ulaşılabilecek en küçük p = 2/2^7 = 0.016; Holm düzeltmesinden sonra anlamlılık beklenmez. Sonuçlar yön ve büyüklük için okunmalı.

## 1. Veri
Toplam 4700 örnek, 7 katılımcı, 28 farklı oturum kodu, T0 = 30 kare (en uzun segment).

| participant | circle | idle | pull | push | swipe_left | swipe_right | wave | toplam |
|---|---|---|---|---|---|---|---|---|
| K01 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 672 |
| K02 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 672 |
| K03 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 672 |
| K04 | 96 | 95 | 96 | 96 | 96 | 96 | 96 | 671 |
| K05 | 96 | 95 | 96 | 96 | 96 | 96 | 96 | 671 |
| K06 | 96 | 95 | 96 | 96 | 96 | 96 | 96 | 671 |
| K07 | 96 | 95 | 96 | 96 | 96 | 96 | 96 | 671 |

## 2. Temel modelin yeniden üretimi (RF, 7 sınıf, LOSO, accuracy)
Bu koşu: **%83.6** · pilot rapor: %83.5 · fark +0.1 puan.

| participant | bu_kosu | rapor | fark |
|---|---|---|---|
| K01 | 83.3 | 83.3 | -0.0 |
| K02 | 84.1 | 84.2 | -0.1 |
| K03 | 90.8 | 90.8 | 0.0 |
| K04 | 86.4 | 86.4 | 0.0 |
| K05 | 78.1 | 77.6 | 0.5 |
| K06 | 81.9 | 81.8 | 0.1 |
| K07 | 80.4 | 80.3 | 0.1 |

**Durum:** Temel model raporla uyumlu (±2 puan).

## 3. Ana sonuç — 7 sınıf, LOSO, 3 seed ortalaması (%)
| variant | acc | macro_f1 | bal_acc | f1_wave | f1_circle | macro_f1_sd_seed |
|---|---|---|---|---|---|---|
| kin | 83.6 | 83.3 | 83.6 | 66.1 | 58.5 | 0.2 |
| kin+desc | 84.9 | 84.6 | 84.9 | 69.4 | 61.6 | 0.1 |
| kin+desc+amp | 83.2 | 82.8 | 83.2 | 67.8 | 59.9 | 0.2 |
| kin+desc+speed | 80.4 | 80.3 | 80.4 | 66.9 | 60.8 | 0.0 |
| kin+desc+norm | 78.0 | 77.8 | 78.0 | 63.3 | 60.5 | 0.2 |
| kin+norm | 77.2 | 76.9 | 77.2 | 59.1 | 57.9 | 0.1 |
| kin+norm+phase | 77.7 | 77.4 | 77.7 | 61.5 | 59.9 | 0.1 |
| kin+norm+ellip | 77.5 | 77.2 | 77.5 | 60.8 | 58.8 | 0.1 |
| kin+norm+area | 77.1 | 76.7 | 77.1 | 59.0 | 57.4 | 0.1 |
| desc | 40.4 | 39.8 | 40.4 | 43.0 | 32.5 | 0.2 |

## 4. İkili görev — wave vs circle, LOSO (%)
Şans düzeyi bal_acc = %50. TV alt sınırı = 2·bal_acc − 1.

| variant | acc | macro_f1 | bal_acc | macro_f1_sd_seed | tv_lower |
|---|---|---|---|---|---|
| kin | 68.2 | 67.6 | 68.2 | 0.3 | 36.5 |
| kin+desc | 69.8 | 69.4 | 69.8 | 0.4 | 39.6 |
| kin+desc+amp | 70.8 | 70.5 | 70.8 | 0.1 | 41.5 |
| kin+desc+speed | 73.4 | 73.3 | 73.4 | 1.0 | 46.9 |
| kin+desc+norm | 72.5 | 72.4 | 72.5 | 0.3 | 45.1 |
| kin+norm | 69.7 | 69.4 | 69.7 | 0.5 | 39.3 |
| kin+norm+phase | 72.1 | 71.9 | 72.1 | 0.2 | 44.1 |
| kin+norm+ellip | 69.3 | 69.2 | 69.3 | 0.4 | 38.7 |
| kin+norm+area | 70.1 | 69.9 | 70.1 | 0.5 | 40.2 |
| desc | 63.8 | 63.6 | 63.8 | 0.3 | 27.6 |

## 5. 6 sınıf (wave + circle → oscillatory), LOSO (%)
Pilot raporda RF: %91.8.

| variant | acc | macro_f1 | bal_acc | macro_f1_sd_seed |
|---|---|---|---|---|
| kin | 91.7 | 91.8 | 91.9 | 0.1 |
| kin+desc+norm | 84.2 | 84.3 | 84.6 | 0.1 |

## 6. Eşleştirilmiş testler (katılımcı birimi, seed ortalamalı)
`b − a` farkı puan cinsinden. p_holm aynı aile içinde Holm düzeltmeli.

| family | a | b | metric | n | mean_a | mean_b | mean_diff | diff_ci95_low | diff_ci95_high | n_improved | n_worse | p_raw | p_holm | effect_r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7class_main | kin | kin+desc | macro_f1 | 7 | 83.324 | 84.597 | 1.273 | -0.120 | 2.497 | 6 | 1 | 0.109 | 0.219 | 0.714 |
| 7class_main | kin | kin+norm | macro_f1 | 7 | 83.324 | 76.874 | -6.450 | -8.216 | -4.699 | 0 | 7 | 0.016 | 0.062 | -1.000 |
| 7class_main | kin | kin+desc+norm | macro_f1 | 7 | 83.324 | 77.772 | -5.552 | -8.695 | -2.494 | 0 | 7 | 0.016 | 0.062 | -1.000 |
| 7class_main | kin+norm | kin+desc+norm | macro_f1 | 7 | 76.874 | 77.772 | 0.898 | -0.826 | 2.443 | 5 | 2 | 0.469 | 0.469 | 0.357 |
| 7class_circle | kin | kin+desc | f1_circle | 7 | 58.505 | 61.580 | 3.074 | -1.316 | 7.593 | 5 | 2 | 0.297 | 0.594 | 0.500 |
| 7class_circle | kin | kin+desc+norm | f1_circle | 7 | 58.505 | 60.491 | 1.985 | -6.197 | 11.445 | 3 | 4 | 1.000 | 1.000 | 0.000 |
| binary | kin | kin+desc | bal_acc | 7 | 68.229 | 69.816 | 1.587 | -2.083 | 5.159 | 4 | 3 | 0.578 | 0.578 | 0.286 |
| binary | kin | kin+desc+norm | bal_acc | 7 | 68.229 | 72.545 | 4.315 | 0.446 | 7.813 | 5 | 2 | 0.109 | 0.219 | 0.714 |

## 7. Katılımcı bazında stil ve kazanç
| participant | n_samples | median_rms_radius_cm | median_active_frames | truncated_frac | circle_depth_ratio | circle_rho_median | circle_kappa_median | circle_abs_eta_median | wave_kappa_median | macro_f1_kin | f1_circle_kin | f1_wave_kin | macro_f1_prop | f1_circle_prop | f1_wave_prop | delta_macro_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K01 | 672.00 | 3.96 | 15.00 | 51.49 | 0.40 | 0.65 | 0.33 | 0.60 | 0.32 | 82.74 | 48.92 | 59.55 | 77.90 | 57.14 | 54.44 | -4.83 |
| K02 | 672.00 | 4.26 | 17.00 | 58.18 | 0.65 | 0.63 | 0.41 | 0.43 | 0.42 | 83.96 | 64.77 | 69.63 | 73.51 | 54.29 | 64.76 | -10.45 |
| K03 | 672.00 | 4.38 | 16.00 | 55.36 | 0.23 | 0.70 | 0.19 | 0.47 | 0.38 | 91.00 | 78.87 | 73.50 | 83.34 | 77.62 | 74.21 | -7.66 |
| K04 | 671.00 | 4.47 | 18.00 | 49.03 | 0.42 | 0.64 | 0.26 | 0.45 | 0.38 | 86.39 | 65.72 | 69.92 | 74.34 | 52.44 | 57.41 | -12.05 |
| K05 | 671.00 | 5.14 | 25.00 | 67.36 | 0.72 | 0.62 | 0.41 | 0.47 | 0.56 | 76.80 | 34.63 | 65.72 | 76.17 | 59.41 | 60.76 | -0.63 |
| K06 | 671.00 | 5.09 | 17.00 | 55.74 | 0.34 | 0.68 | 0.22 | 0.48 | 0.32 | 82.26 | 66.06 | 60.30 | 79.57 | 63.46 | 63.41 | -2.69 |
| K07 | 671.00 | 4.44 | 19.00 | 68.55 | 0.37 | 0.57 | 0.26 | 0.42 | 0.36 | 80.13 | 50.57 | 64.15 | 79.58 | 59.08 | 68.08 | -0.54 |

### Spearman korelasyonları (n = 7, yalnızca yön için)
| x | y | spearman_rho | p | yorum |
|---|---|---|---|---|
| circle_depth_ratio | f1_circle_kin | -0.714 | 0.071 | circle tanınırlığı ↔ derinlik bileşeni (H1 öngörüsü: pozitif) |
| circle_rho_median | f1_circle_kin | 0.714 | 0.071 | circle tanınırlığı ↔ faz tutarlılığı |
| median_rms_radius_cm | delta_macro_f1 | 0.357 | 0.432 | normalizasyon kazancı ↔ genlik (H3 öngörüsü: negatif) |
| median_active_frames | delta_macro_f1 | 0.414 | 0.355 | normalizasyon kazancı ↔ süre (H3 öngörüsü: pozitif) |
| median_rms_radius_cm | macro_f1_kin | -0.500 | 0.253 | temel başarı ↔ genlik |

## 8. Tanımlayıcı dağılımları (sınıf başına medyan [IQR])
| class | rho_med | rho_iqr | kappa_med | kappa_iqr | abs_eta_med | abs_eta_iqr | rms_radius_med | rms_radius_iqr | active_frames_med | active_frames_iqr |
|---|---|---|---|---|---|---|---|---|---|---|
| circle | 0.646 | 0.324 | 0.314 | 0.292 | 0.471 | 0.497 | 2.991 | 2.281 | 16.000 | 10.000 |
| idle | 0.804 | 0.296 | 0.255 | 0.291 | 0.551 | 0.530 | 0.465 | 0.747 | 19.000 | 12.000 |
| pull | 0.880 | 0.231 | 0.184 | 0.199 | 0.561 | 0.475 | 4.367 | 4.792 | 20.000 | 11.000 |
| push | 0.792 | 0.305 | 0.191 | 0.199 | 0.532 | 0.533 | 6.136 | 3.737 | 20.000 | 6.000 |
| swipe_left | 0.890 | 0.194 | 0.109 | 0.124 | 0.502 | 0.433 | 6.005 | 3.899 | 18.000 | 10.000 |
| swipe_right | 0.893 | 0.223 | 0.109 | 0.125 | 0.476 | 0.386 | 6.185 | 4.115 | 18.000 | 11.000 |
| wave | 0.591 | 0.381 | 0.378 | 0.266 | 0.390 | 0.427 | 2.517 | 1.994 | 16.000 | 12.000 |

## 9. Dönüş yönü (yalnız circle örnekleri)
| participant | n | frac_eta_neg | frac_dpsi_neg | sign_agreement_eta_dpsi | median_abs_eta |
|---|---|---|---|---|---|
| K01 | 96 | 0.69 | 0.71 | 0.90 | 0.60 |
| K02 | 96 | 0.30 | 0.30 | 0.96 | 0.43 |
| K03 | 96 | 0.40 | 0.35 | 0.88 | 0.47 |
| K04 | 96 | 0.50 | 0.53 | 0.91 | 0.45 |
| K05 | 96 | 0.57 | 0.51 | 0.94 | 0.47 |
| K06 | 96 | 0.56 | 0.55 | 0.93 | 0.48 |
| K07 | 96 | 0.55 | 0.58 | 0.89 | 0.42 |

Pilotta tüm daireler saat yönünde istendi. `frac_eta_neg` tek bir işarette toplanıyorsa yön bilgisi izde var demektir; işaretin cw/ccw karşılığı eksen konvansiyonuna bağlıdır.

## 10. Kesilme (truncation) oranı, T0 pencere sınırı (%)
| participant | circle | idle | pull | push | swipe_left | swipe_right | wave | all |
|---|---|---|---|---|---|---|---|---|
| K01 | 49.0 | 70.8 | 56.2 | 83.3 | 34.4 | 32.3 | 34.4 | 51.5 |
| K02 | 54.2 | 64.6 | 32.3 | 86.5 | 75.0 | 46.9 | 47.9 | 58.2 |
| K03 | 32.3 | 58.3 | 77.1 | 81.2 | 62.5 | 45.8 | 30.2 | 55.4 |
| K04 | 37.5 | 64.2 | 42.7 | 72.9 | 51.0 | 49.0 | 26.0 | 49.0 |
| K05 | 67.7 | 77.9 | 75.0 | 42.7 | 59.4 | 79.2 | 69.8 | 67.4 |
| K06 | 50.0 | 51.6 | 58.3 | 87.5 | 66.7 | 45.8 | 30.2 | 55.7 |
| K07 | 57.3 | 68.4 | 61.5 | 97.9 | 71.9 | 62.5 | 60.4 | 68.6 |

## 11. Öznitelik önemi (RF, kin+desc+norm, tüm veri, impurity)
| feature | importance |
|---|---|
| k_PHI_slope | 0.0877 |
| k_PHI_net | 0.0815 |
| k_R_net | 0.0656 |
| k_toplam_enerji | 0.0620 |
| k_R_slope | 0.0619 |
| k_E_mean | 0.0607 |
| k_PHI_range | 0.0554 |
| k_R_vs_PHI | 0.0540 |
| k_PHI_std | 0.0404 |
| d_kappa | 0.0388 |
| k_R_std | 0.0335 |
| d_cos2a | 0.0306 |
| k_R_mean | 0.0293 |
| k_E_std | 0.0275 |
| k_R_range | 0.0271 |

## 12. Otomatik karar özeti
- Tanımlayıcılar circle F1'ini **+3.1** puan değiştirdi (7 sınıf).
- Tanımlayıcılar wave–circle ikili bal_acc'ı **+1.6** puan değiştirdi.
- Normalizasyon tek başına macro-F1'i **-6.5**, tanımlayıcı + normalizasyon **-5.6** puan değiştirdi.
- Tanımlayıcıların circle etkisi küçük ama pozitif: yeni veride circle_H ile daha net olmalı.
- Circle tanınırlığı ile derinlik oranı arasında Spearman ρ = -0.71 (H1 öngörüsüyle ters yönde, incelenmeli).
- Normalizasyon pilot veride anlamlı kazanç sağlamıyor; H3 yeni veride doğrudan test edilmeli.

## Dosyalar
- `P_bhattacharyya_by_participant.csv`
- `P_descriptor_stats.csv`
- `P_descriptors.csv`
- `P_feature_importance.csv`
- `P_kinematic_features.csv`
- `P_loso_folds.csv`
- `P_loso_summary.csv`
- `P_per_participant.csv`
- `P_predictions.csv`
- `P_rotation.csv`
- `P_style_correlations.csv`
- `P_truncation.csv`
- `P_tv_wave_circle.csv`
- `P_wilcoxon.csv`
- `figures\fig_circle_depth_vs_f1.pdf`
- `figures\fig_confusion_kin_vs_proposed.pdf`
- `figures\fig_descriptor_distributions.pdf`
- `figures\fig_dpsi_polar.pdf`
- `figures\fig_per_participant.pdf`