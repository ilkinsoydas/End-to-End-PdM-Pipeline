# N-CMAPSS DS02 • LSTM ile kalan ömür tahmini

## Araştırma sonuçları

[Final analiz notebook'u](analysis/LSTM_Final_Analysis.ipynb) ve
[karşılaştırmalı Excel raporu](../../reports/final/LSTM_Final_Comparison.xlsx)
kayıtlı geliştirme sonuçlarını doğrulama protokolüne göre gruplar.
Final notebook'unu çalıştırmak için ham veriye veya model eğitimine gerek yoktur.
Kaynak Excel, CSV, JSON ve arşiv notebook dosyaları kendi konumlarında bulunmalıdır.

| İnceleme | Kapsam |
|---|---|
| [RUL standardizasyonu](analysis/RUL_Standardization_Analysis.ipynb) | 4 eğitim, 1 iç, 1 dış motor. Seed 21, 42 ve 123 için 18 eşleşme. |
| [Kayıp fonksiyonları](analysis/Loss_Function_Analysis.ipynb) | 5+1, ortak `val_mae`. Her kayıp aynı seçim ölçütüyle eğitildi. |
| [Uçuş geçmişi](analysis/T50_T48_Temporal_Analysis.ipynb) | 5+1, `val_loss`. Önceki beş tamamlanmış uçuş. |
| [İlk uçuşa göre sapma](analysis/Baseline_Deviation_Analysis.ipynb) | Aynı 18 kanallı kontrol yeniden kullanıldı. |
| [Motor 5](analysis/Motor_5_Hata_Analizi.ipynb) | Sabit doğrulama pencereleri, erken uçuşlar, sensör düzeltmesi ve ağırlıklandırma. |
| [Sensör keşfi](analysis/Sensor_Degradation_Analysis_stride256.ipynb) | Tanımlayıcı korelasyonlar ve özellik adayları. |

Önerilen aday 18 kanallı Vanilla LSTM, 32 birim, dropout 0,2, MSE ve standart RUL kullanır.
MAE 4,750 ve RMSE 6,613 yalnızca seed 42 ile arşivdeki 5+1 doğrulamasına aittir.
Bu protokolde doğrulama motoru epoch seçimine de katılır. Bağımsız test puanı yoktur.
Basınç oranı için yalnız Motor 2 kaydı vardır. Stride ve RUL aralıklarının yorumları
final notebook'unda ayrı bölümlerdedir.

### Eğitim başlatmadan kayıtları kontrol etme

Depo kökünden aşağıdaki komutları kullanabilirsiniz. İkinci komut yeni bir adla
Excel üretir. Mevcut dosya adı kullanılırsa yazma işlemi durur.

```bash
.venv/bin/python -B -c "from n_cmapss.models.lstm.reporting import final_analysis as f; print(f.collect()['Denetim']); print(f.check_single_reports())"
.venv/bin/python -B -c "from n_cmapss.models.lstm.reporting import final_analysis as f; print(f.export(f.REPORT/'final'/'LSTM_Final_Comparison_copy.xlsx'))"
```

## Eğitim ortamı

Komutları depo kökünden çalıştırın. Yerel doğrulamada Python 3.13.7 kullanıldı.
Yeni bir ortamda bağımlılıkları `python -m pip install -r n_cmapss/requirements.txt` ile kurabilirsiniz.
Ham veri `n_cmapss/data/N-CMAPSS_DS02-006.h5` konumunda olmalıdır.
Hedef ölçekleme deneyi ayrıca `n_cmapss/processed/` altında
`window_metadata.csv` ve `split_folds.json` dosyalarını kullanır.

## Klasörler

| Dizin | İçerik |
|---|---|
| architectures/ | Vanilla, Stacked, Bidirectional ve Attention model tanımları |
| training/ | Motor ayrımı, ölçekleme, tekrarlanabilirlik ve eğitim |
| experiments/ | Ölçekleme, stride, basınç oranı, kayıp ve iki zamansal özellik deneyi |
| analysis/ | Final analiz, dört kontrollü deney, Motor 5 ve sensör incelemeleri |
| reporting/ | Ortak Excel işlevleri, final denetimi ve eski sonuç birleştirme betiği |
| archive/ | Önceki eğitim ve karşılaştırma notebookları |

## Hedef ölçekleme deneyi

```bash
.venv/bin/python n_cmapss/models/lstm/experiments/target_scaling_ablation.py --fold 2 --seed 42
```

Her çağrı tek fold için önce hedef ölçekleme kapalı, ardından açık olmak üzere iki eğitim yapar.
`--fold` 1–6 arasındadır. Varsayılan seed 42'dir. Birim testleri eğitim başlatmadan çalışır.

```bash
.venv/bin/python -m unittest discover -s n_cmapss/tests -p 'test*lstm*.py' -v
```

### Eğitim ve doğrulama

`splitting.py` dış motoru sırasıyla 2, 5, 10, 16, 18, 20 olarak seçen fold tanımını
kontrol eder. Bir sonraki motor iç doğrulama için ayrılır. Motor 20'den sonra sıra
2'ye döner. Fold 2'de eğitim motorları 2, 16, 18 ve 20, iç motor 10, dış motor 5'tir.
Resmî test motorları 11, 14 ve 15 bu akışa girmez.

`scaling.py` her kanalı yalnız eğitim pencerelerinin zaman adımlarıyla ölçekler.
RUL standardizasyonu açıkken eğitim ortalaması ve standart sapması iç doğrulamaya da uygulanır.
`reproducibility.py` deterministik işlemleri etkinleştirir ve her modelden önce oturumu temizleyip aynı seed'i ayarlar.

`trainer.py` içindeki `run_variant` varsayılan olarak `SCALE_TARGET=True` kullanır.
256 × 18 girdiler 1024 adımla alınır. Model 32 LSTM birimi, 0,2 dropout,
32 birimli ReLU katmanı ve tek doğrusal çıkış içerir. Adam öğrenme oranı 0,001,
kayıp MSE, batch boyutu 64 ve üst sınır 50 epoch'tur. İç doğrulama kaybı
5 epoch iyileşmezse eğitim durur ve en iyi ağırlıklar geri yüklenir.
Dış motor yalnızca son tahmin için kullanılır. MAE ve RMSE ters dönüşümden sonra
RUL çevrimleriyle hesaplanır. İki koşulun eğitim kayıpları farklı birimlerdedir.

### Kayıtlar ve Excel

İki JSON dosyası her çalıştırmada `n_cmapss/processed/experiments/target_scaling_ablation/`
altında benzersiz bir klasöre yazılır. İkinci kayıt tamamlanınca
`reporting/excel_report.py` sekiz sayfalı bir çalışma kitabını
`n_cmapss/reports/target_scaling/` altında fold, seed ve benzersiz kimlikle kaydeder.
Tek fold raporunda motorlar arası standart sapma boş kalır.
Mevcut altı motorluk Excel ve özet CSV otomatik güncellenmez.
Toplu rapor için `write_target_scaling_report(paths)` fonksiyonuna aynı seed ile
her fold'dan yalnızca bir eşleşmiş JSON çifti verin.

## Diğer deneyler

Aşağıdaki üç komut yeni eğitimler başlatır. Sonuçları okumak için çalıştırmanız gerekmez.
İlk uçuş sapması betiği, kontrol modeli için `t50_t48_temporal/seed42_6p39nkxh`
klasöründeki özgün kayıtları kullanır.

```bash
.venv/bin/python n_cmapss/models/lstm/experiments/loss_function_ablation.py
.venv/bin/python n_cmapss/models/lstm/experiments/t50_t48_temporal.py
.venv/bin/python n_cmapss/models/lstm/experiments/baseline_deviation.py
```

### Sabit çıktı adları kullanan deneyler

Bu betikler kendi eğitim ve doğrulama akışlarını kullanır. Sabit isimli sonuç
dosyalarının üzerine yazabilirler. Çalıştırmadan önce ilgili çıktıları yedekleyin.

```bash
.venv/bin/python n_cmapss/models/lstm/experiments/stride256_experiment.py
.venv/bin/python n_cmapss/models/lstm/experiments/pressure_ratio_ablation.py
```

İlk betik 256 adımlı pencereleri, ikincisi 18 ve 19 kanallı basınç oranı
varyantlarını değerlendirir. Sonuçları `n_cmapss/processed/experiments/` altındadır.
