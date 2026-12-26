# Nihai Karşılaştırma ve Holdout Değerlendirmesi

Üretim tarihi: 25.12.2026. Tablolar kayıtlı CV sonuçlarından `python -m src.final_comparison`, nihai model ve holdout sonucu `python -m src.final_evaluation` ile üretildi.

## 1. Seçim kuralı

Kural, Shima'nın tuning sonucu görülmeden önce belirlendi: en yüksek ortalama CV Average Precision (AP). 4 ondalıkta eşitlik olursa önce F1-macro, sonra daha az öznitelik. Holdout verisi seçimde kullanılmadı.

## 2. Random Forest: 3 katlı CV (ortalama ± std, ddof=1)

| Sıra | Yöntem | Sürüm | AP | F1-macro | Recall | Precision | ROC-AUC | MCC | Öznitelik |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Mutual Information** | **Ayarlı** | **0,9858 ± 0,0004** | **0,9423** | 0,9922 | **0,8081** | **0,9992** | **0,8898** | 30 |
| 2 | Mutual Information | Varsayılan | 0,9839 ± 0,0007 | 0,9371 | 0,9963 | 0,7899 | 0,9992 | 0,8810 | 30 |
| 3 | L1 | Ayarlı | 0,9838 ± 0,0010 | 0,9388 | 0,9948 | 0,7958 | 0,9991 | 0,8838 | 32,3 |
| 4 | Tree | Ayarlı | 0,9833 ± 0,0011 | 0,9355 | 0,9971 | 0,7846 | 0,9991 | 0,8782 | 24,3 |
| 5 | L1 | Varsayılan | 0,9823 ± 0,0013 | 0,9356 | 0,9974 | 0,7846 | 0,9991 | 0,8784 | 32,3 |
| 6 | No-FS | Varsayılan | 0,9818 ± 0,0010 | 0,9324 | **0,9998** | 0,7736 | 0,9990 | 0,8729 | 203,3 |
| 7 | Tree | Varsayılan | 0,9817 ± 0,0010 | 0,9340 | 0,9986 | 0,7791 | 0,9990 | 0,8756 | **24,3** |

![Random Forest karşılaştırması](final_rf_cv_comparison.png)

## 3. Yorum

- **Kazanan:** Mutual Information + ayarlı Random Forest. AP'si üç katın her birinde diğer altı seçenekten yüksek; katlar arası değişimi de en düşük.
- **Bedeli:** Recall değeri tablodaki en düşük değerdir (0,9922). Daha az yanlış alarm verir, ama daha fazla saldırı kaçırır. Tek öncelik saldırı kaçırmamak olsaydı No-FS veya varsayılan modeller tercih edilebilirdi.
- **Öznitelik sayısı:** Seçim, yaklaşık 203 sütunu 24–32'ye indirdi. Varsayılan ayarlarda AP farkı −0,0001 ile +0,0021 arasında kaldı; yani performans belirgin kayıp olmadan korundu.
- **Üç tuning de aynı ayarı seçti:** 60 ağaç, derinlik 30, `min_samples_leaf=10`, `min_samples_split=5`, `max_features=0.3`.

## 4. Tek seferlik holdout sonucu

Model 1.647.669 eğitim kaydıyla eğitildi ve 411.745 test kaydında bir kez değerlendirildi.

| Metrik | CV | Holdout |
|---|---:|---:|
| Average Precision | 0,9858 ± 0,0004 | **0,9869** |
| ROC-AUC | 0,9992 ± 0,0000 | 0,9993 |
| F1-macro | 0,9423 ± 0,0007 | 0,9440 |
| F1 (Attack) | 0,8907 ± 0,0014 | 0,8940 |
| Precision (Attack) | 0,8081 ± 0,0025 | 0,8126 |
| Recall (Attack) | 0,9922 ± 0,0012 | 0,9934 |
| Balanced Accuracy | 0,9901 ± 0,0006 | 0,9909 |
| MCC | 0,8898 ± 0,0013 | 0,8930 |
| Accuracy | 0,9882 ± 0,0002 | 0,9886 |

| Gerçek / Tahmin | Normal | Attack |
|---|---:|---:|
| **Normal** | 387.254 | 4.565 |
| **Attack** | 131 | 19.795 |

**Hata analizi:** Kaçırılan 131 saldırının 90'ı Fuzzers, 30'u Analysis, 10'u Exploits, 1'i Generic türündedir. En yüksek kaçırma oranı Analysis'tedir (%7,14; 420 kayıtta 30). Backdoor, DoS, Reconnaissance, Shellcode ve Worms kayıtlarında kaçırma yoktur; Worms için yalnızca 38 kayıt vardır. Saldırı alarmlarının yaklaşık %18,7'si yanlış alarmdır.

**Öznitelik önemi:** Gini öneminde `sttl` (0,386) ve `ct_state_ttl` (0,180) toplamın yaklaşık %57'sini oluşturur. Model TTL değerlerine çok dayanır. Bu, UNSW-NB15'in üretildiği ortama özgü olabilir ve başka ağlara genellenebilirliği sınırlayabilir.

## 5. Sınırlılıklar

1. Ayarlı skorlar, ayarın seçildiği katlarda ölçüldü; iyimser olabilir (Model Selection Bias).
2. Ayarlı bir No-FS modeli çalıştırılmadı. Bu yüzden ayarlı yöntemler ile No-FS arasındaki farkın tamamı öznitelik seçimine bağlanamaz.
3. Yöntemler arası farklar küçüktür ve 3 kat istatistiksel anlamlılık iddiası için yetersizdir.
4. No-FS değerleri kaynak dosyada 4 ondalığa yuvarlanmıştır.
5. Aynı holdout satırları daha önce tarihsel No-FS modeli için ve veri denetiminde kullanılmıştı. Holdout bu kazananın seçiminde kullanılmadı, ama proje açısından tamamen el değmemiş sayılamaz.
6. Eğitim süreleri farklı bilgisayarlarda ölçüldü ve karşılaştırılamaz.

## 6. Dosyalar

| Dosya | İçerik |
|---|---|
| `final_rf_cv_comparison.csv`, `.png` | Yedi Random Forest seçeneğinin tablosu ve grafiği |
| `final_rf_cv_folds.csv` | Kat bazında sonuçlar |
| `final_all_models_cv_comparison.csv` | Tüm modellerin tablosu |
| `final_selection_decision.json` | Kural, kazanan ve ayarları |
| `holdout/` | Metrikler, karışıklık matrisi, saldırı türüne göre hatalar, öznitelik önemi, tahminler ve özet |

Model dosyası: `models/final_mutual_info_tuned_random_forest_pipeline.joblib` (Git dışında; SHA-256 değeri `holdout/final_holdout_summary.json` içinde).
