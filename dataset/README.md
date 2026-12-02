# Veri seti

7 katılımcı (K01–K07) × 4 oturum = 28 dosya, toplam 4700 örnek. Her katılımcıda sınıf başına
96 örnek; K04–K07'de idle sınıfında 95 örnek var (toplam sınıf sayıları: 6 × 672 + 668).

## Kayıt koşulları

| Parametre | Değer |
|---|---|
| Sensör profili | `PROF_SENSOR`, MTI açık, eşik 5 |
| Arena | R 10–50 cm (2 cm adım, 21 hücre), Phi ±45° (5°, 19 hücre), Theta ±20° (10°) |
| Görüntü | `GetRawImageSlice` (R × Phi kesiti), kare başına maksimuma normalize, [0, 1] |
| Pencere | 30 kare (≈ 19 FPS'te ≈ 1,6 s) |
| Mesafe / yönelim | 30 cm, sensör yatay |
| Tetikleme | Studio'da manuel (3-2-1 sayacı) |
| El | K04 sol el, diğerleri sağ el |
| Ortam | oda, salon, ofis ve laboratuvar; her katılımcıda 4 farklı oturum |

## Dosya biçimi

`K0x/walabot_K0x_30cm_S0y_<tarih>.npz`

| Anahtar | Biçim | İçerik |
|---|---|---|
| `X` | float32 (N, 30, 21, 19) | (örnek, zaman, R, Phi) |
| `y` | int64 (N,) | 1 push, 2 pull, 3 swipe_right, 4 swipe_left, 5 wave, 6 circle, 7 idle |
| `meta` | JSON metni | Katılımcı, oturum, arena, profil, ortam, el, ortalama FPS, sınıf dağılımı |
| `sample_meta` | object (N,) | Örnek başına zaman damgası, `mean_energy`, FPS |

Eksen eşlemesi: Phi yatay eksendir (ekranda sol = fiziksel sağ, ayna görüntü); R ise mesafedir.

```python
import json, numpy as np
d = np.load("K01/walabot_K01_30cm_S01_20260715_181400.npz", allow_pickle=True)
X, y, meta = d["X"], d["y"], json.loads(str(d["meta"]))
```

`index.json` dosyası tüm oturumların listesini, örnek sayılarını ve sınıf dağılımlarını içerir.

## Enerji ölçüleri

- `sample_meta.mean_energy`: Ardışık kareler arasındaki ortalama mutlak fark, `mean(|X[t] − X[t−1]|)`.
- `toplam_enerji` (RF özniteliği): Kare başına ortalama mutlak farkların 29 adım boyunca toplamı.

## Lisans

Bu veri seti [Creative Commons Atıf 4.0 Uluslararası (CC BY 4.0)](LICENSE) lisansıyla
paylaşılmaktadır. © 2026 Barış Coşkun. Kullanırken kaynak gösterilmesi gerekir.
