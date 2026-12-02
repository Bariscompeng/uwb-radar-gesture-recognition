# Walabot UWB Radar ile Temassız El Jesti Tanıma

Walabot UWB radar sensörüyle toplanmış 7 katılımcılık, 4700 örneklik el jesti veri seti; veri toplama
yazılımı (Studio) ve makaledeki sonuçları üreten analiz kodları.

- **Sınıflar (7):** push, pull, swipe_right, swipe_left, wave, circle, idle
- **Örnek:** 30 kare × 21 menzil (R) × 19 azimut (Phi) radar görüntüsü, float32, [0, 1]
- **Değerlendirme:** kişiden bağımsız Leave-One-Subject-Out (LOSO); karşılaştırma için karışık 5-katlı CV
- **Modeller:** 20 kinematik öznitelik + Random Forest, ham tensör üzerinde hafif 3D CNN

## Klasör yapısı

```
dataset/        7 katılımcı × 4 oturum = 28 .npz dosyası + index.json  (ayrıntı: dataset/README.md)
collection/     Veri toplama yazılımı (Walabot Gesture Studio: FastAPI sunucu + web arayüzü)
analysis/       Analiz kodları
results/        Makalede raporlanan sonuçların ham çıktıları
```

| Dosya | Görev |
|---|---|
| `analysis/walabot_cnn_egitim.py` | 3D CNN (`GestureCNN`), eğitim döngüsü (`train_cnn`), 20 kinematik öznitelik (`extract_features`) |
| `analysis/cnn_rf_loso_7k.py` | RF ve CNN LOSO, karışık 5-fold CV, kişi kimliği testi, enerji ölçüleri |
| `analysis/cnn_ozet.py` | CNN/RF LOSO özeti: seed ve katılımcı bazında doğruluk, Wilcoxon testi |
| `analysis/donustur.py` | 28 oturum dosyasını tek `pilot.npz` dosyasında birleştirir |
| `analysis/pilot_descriptor_test.py` | Tanımlayıcı ve icra stili normalizasyonu testi (RF + LOSO, 3 seed) |

## Kurulum

```bash
pip install -r requirements.txt
```

Python 3.13 ile test edildi. CNN eğitimi CPU üzerinde çalışır (LOSO katı başına ≈ 4 dk, 12 çekirdek).
Veri toplama için ayrıca Walabot SDK'sı (`WalabotAPI`) ve sensör gerekir.

## Sonuçları yeniden üretme

Komutlar repo kök dizininden çalıştırılır.

```bash
# 1) RF: karışık 5-fold CV, kişi kimliği, LOSO (3 seed) + enerji ölçüleri   (~2 dk)
python analysis/cnn_rf_loso_7k.py --enerji --rf

# 2) 3D CNN LOSO: 7 kat × 3 seed, 80 epoch   (CPU'da ~1.5 saat)
python analysis/cnn_rf_loso_7k.py --cnn --seeds 0,1,2 --epochs 80

# 3) CNN–RF karşılaştırması ve Wilcoxon testi
python analysis/cnn_ozet.py

# 4) Tanımlayıcı testi (~11 dk)
python analysis/donustur.py dataset pilot.npz
python analysis/pilot_descriptor_test.py --data pilot.npz --out results/descriptor_test
```

`results/descriptor_test` sonuçları, `walabot_cnn_egitim.py` içindeki 20 kinematik öznitelikle
(`--kin-module` ile verilen `features(S) -> dict` sarmalayıcısı) üretilmiştir. Bu seçenek verilmezse
betik kendi yerleşik öznitelik tanımlarını kullanır ve sonuçlar küçük farklılıklar gösterebilir.

Çıktılar `results/` altına yazılır. `pilot.npz` dosyası (225 MB) repoya eklenmez; 4. adımdaki komutla
üretilir (sha256: `7f5320dc983f8c3848e3b896510a9085bfe72809bf23008da16e00851475a24b`).

## Modeller

**Random Forest:** Her örnekten menzil (R) ve azimut (Phi) ağırlık merkezi yörüngeleri ile kare
farkı enerjisi çıkarılır. Her seri için ortalama, standart sapma, eğim, aralık, net değişim ve
sıfır geçişi hesaplanır; bunlara `R_vs_PHI` ve `toplam_enerji` eklenir (toplam 20 öznitelik).
Model: 500 ağaç, `class_weight="balanced"`.

**3D CNN** (`GestureCNN`, 70.343 parametre):

| Katman | Çıkış |
|---|---|
| Girdi | 1 × 30 × 21 × 19 |
| Conv3d 3×3×3, 16 filtre, adım 2 + BatchNorm + ReLU + Dropout3d(0.2) | 16 × 15 × 11 × 10 |
| Conv3d 3×3×3, 32 filtre, adım 2 + BatchNorm + ReLU + Dropout3d(0.3) | 32 × 8 × 6 × 5 |
| Conv3d 3×3×3, 64 filtre, adım 2 + BatchNorm + ReLU | 64 × 4 × 3 × 3 |
| Global ortalama havuzlama | 64 |
| Dropout(0.4) + Linear | 7 |

Eğitim: AdamW (lr = 1e-3, weight_decay = 1e-3), cosine annealing, 80 epoch, batch 32, sınıf
ağırlıklı çapraz entropi, veri artırma yok. Hiperparametreler önceden sabitlenmiştir; test
katılımcısı hiçbir ayarda kullanılmaz. Her LOSO katı 3 seed (0, 1, 2) ile eğitilir.

## Sonuçlar

| Değerlendirme | Model | Doğruluk |
|---|---|---|
| Karışık 5-fold CV (oturuma göre gruplanmamış) | RF | %87,7 |
| Kişi kimliği tahmini, karışık 5-fold CV (şans %14,3) | RF | %65,2 |
| LOSO, 3 seed ortalaması | RF | %83,6 ± 4,2 (macro-F1 %83,3) |
| LOSO, 3 seed ortalaması | 3D CNN | %83,8 ± 4,6 (macro-F1 %83,6) |

± değerleri katılımcılar arası standart sapmadır (n = 7). CNN − RF farkı +0,2 puandır. CNN, 7
katılımcının 5'inde daha iyi sonuç verir, ancak fark anlamlı değildir (Wilcoxon işaretli sıra
testi, iki yönlü, p = 0,58). Seed'ler arası standart sapma CNN'de 0,27, RF'de 0,16 puandır.

Katılımcı bazında sonuçlar: `results/cnn_rf_loso/` (`ozet.txt`, `katilimci_ozet.csv`, `cnn_loso_e80.csv`, `rf.json`).

## Veri toplama yazılımı

```bash
python collection/server.py          # http://localhost:8077
python collection/server.py --mock   # sensörsüz deneme
```

Sunucu, çalıştırıldığı dizindeki `dataset/` klasörüne yazar ve `index.json` dosyasını günceller.
Analiz sonuçlarını ise `sonuclar/` klasörüne kaydeder.

## Lisans

- **Kod** (`analysis/`, `collection/`): [MIT](LICENSE)
- **Veri seti** (`dataset/`) ve **sonuç dosyaları** (`results/`):
  [CC BY 4.0](dataset/LICENSE). Kaynak gösterildiği sürece ticari kullanım dahil serbestçe
  paylaşılabilir ve uyarlanabilir.

Veri setini kullanırsanız lütfen makaleye atıf yapın.
