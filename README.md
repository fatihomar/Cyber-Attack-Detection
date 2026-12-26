# UNSW-NB15 Cyber Attack Detection

**Makine Öğrenmesi Tabanlı Ağ Saldırı Tespit Sistemi (IDS)**

**UNSW-NB15 veri seti** kullanılarak normal ağ trafiği ile kötü amaçlı faaliyetleri birbirinden ayırmak amacıyla geliştirilmiş, ikili (binary) ağ trafiği sınıflandırmasına yönelik bir makine öğrenmesi projesidir.

Proje; özellikle veri kalitesi, veri sızıntısının (data leakage) önlenmesi, grup duyarlı (group-aware) değerlendirme, sınıf dengesizliği ve model performansı konularına odaklanarak güvenilir ve tekrarlanabilir bir makine öğrenmesi hattı (pipeline) oluşturmayı hedefler.

---

## 1. Proje Genel Bakışı

Ağ saldırı tespit sistemleri (IDS), kötü amaçlı faaliyetlerin belirlenmesinde ve bilgisayar ağlarının korunmasında önemli bir rol oynar. Ancak makine öğrenmesi modellerini ağ trafiği verileri üzerinde değerlendirmek; tekrarlanan kayıtların, sınıf dengesizliğinin ve olası veri sızıntısının dikkatle ele alınmasını gerektirir.

Bu proje, ağ trafiğini iki sınıfa ayırmak için uçtan uca bir makine öğrenmesi iş akışı uygular:

- **Normal (0):** Meşru (normal) ağ trafiği.
- **Attack (1):** Kötü amaçlı (saldırı) ağ trafiği.

Projede yaklaşık 2,54 milyon ham ağ trafiği kaydı içeren **UNSW-NB15** veri seti kullanılmaktadır.

Üç ekip üyesi, aynı bölme ve doğrulama protokolü altında farklı bir öznitelik seçimi yöntemi (Tree-Based, Mutual Information, L1) uygulamış ve her yöntemle aynı beş model değerlendirilmiştir:

- Dummy Classifier (çoğunluk sınıfı referansı)
- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees

Nihai model olarak, en yüksek çapraz doğrulama **Average Precision (AP)** değerine ulaşan **Mutual Information + ayarlanmış Random Forest** seçilmiş (CV AP 0,9858 ± 0,0004) ve ayrı **Holdout Test** setinde bir kez değerlendirilmiştir (AP 0,9869).

### Öne Çıkan Özellikler

- Birden fazla büyük CSV dosyasının işlenmesi ve birleştirilmesi.
- Veri kalitesi değerlendirmesi ve tekrar eden kayıtların kaldırılması.
- Veri sızıntısının (data leakage) önlenmesi.
- Grup duyarlı eğitim, doğrulama ve test bölünmesi.
- Scikit-learn ön işleme hatları (pipelines).
- Sınıf dengesizliği altında değerlendirme.
- Üç öznitelik seçimi yönteminin beş model ile, No-FS referansına karşı karşılaştırılması.
- Nihai holdout değerlendirmesi ve hata analizi.
- Tekrarlanabilir deney çıktıları ve model kaydı.

---

## 2. Proje Hedefleri

Projenin temel hedefleri şunlardır:

1. UNSW-NB15 ağ trafiği veri setini analiz etmek ve hazırlamak.
2. Veri kalitesi sorunlarını tespit etmek ve gidermek.
3. Öznitelik seçimi, ön işleme ve model değerlendirmesi sırasında veri sızıntısını önlemek.
4. Tekrarlanan ağ kayıtlarından kaynaklanan aşırı iyimser değerlendirme riskini azaltmak.
5. Farklı makine öğrenmesi yaklaşımlarını aynı değerlendirme metodolojisi altında karşılaştırmak.
6. Uygun sınıflandırma metriklerini kullanarak en uygun modeli seçmek.
7. Seçilen modeli daha önce görülmemiş holdout verileri üzerinde değerlendirmek.
8. Yapılandırılmış ve tekrarlanabilir bir proje mimarisini korumak.

---

## 3. Veri Seti

**Veri Seti:** UNSW-NB15

Veri seti, ağ bağlantılarını ve etkinliklerini tanımlayan sayısal ve kategorik öznitelikleri içeren ağ trafiği kayıtlarından oluşur.

### Kaynak

- Resmî sayfa (UNSW Canberra): https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Atıf: bkz. [Kaynakça](#14-kaynakça), [1]. Kullanım koşulları için resmî sayfaya bakılmalıdır.

### Kaynak Dosyalar

Projede aşağıdaki beş dosya kullanılmaktadır:

| Dosya | Açıklama |
|---|---|
| `UNSW-NB15_1.csv` | Birinci ağ trafiği veri parçası |
| `UNSW-NB15_2.csv` | İkinci ağ trafiği veri parçası |
| `UNSW-NB15_3.csv` | Üçüncü ağ trafiği veri parçası |
| `UNSW-NB15_4.csv` | Dördüncü ağ trafiği veri parçası |
| `NUSW-NB15_features.csv` | Öznitelik açıklamaları ve üst veriler (metadata) |

### Veri Seti İstatistikleri

| Özellik | Değer |
|---|---:|
| Ham kayıt sayısı | 2.540.047 |
| Orijinal sütun sayısı | 49 |
| Kaldırılan tekrar kayıt sayısı | 480.633 (ham veride 480.632; tip düzeltmesinden sonra 1 kayıt daha) |
| Temizleme sonrası kayıt sayısı | 2.059.414 |
| Model girdisi öznitelik sayısı | 43 (40 sayısal + 3 kategorik) |
| Eğitim / holdout test kayıt sayısı | 1.647.669 / 411.745 |
| Temizleme sonrası saldırı oranı | Yaklaşık %4,84 |
| Sınıflandırma türü | İkili Sınıflandırma (Binary Classification) |
| Hedef sütun | `Label` |

### Hedef Değişken Dağılımı

Hedef değişken `Label` sütunudur:

| Label | Sınıf | Açıklama |
|---|---|---|
| 0 | Normal | Meşru ağ trafiği |
| 1 | Attack | Kötü amaçlı ağ trafiği |

Orijinal veri seti dengesiz bir sınıf dağılımına sahiptir; bu nedenle model değerlendirmesinde Recall, F1-Score, Balanced Accuracy, MCC ve Average Precision gibi metrikler büyük önem taşır.

---

## 4. Metodoloji

Proje yapılandırılmış **17 aşamalı bir makine öğrenmesi iş akışını** takip eder.

| Aşama | Süreç | Açıklama |
|---|---|---|
| 01 | Veri Yükleme ve Birleştirme | Dört ham CSV dosyasının yüklenmesi ve birleştirilmesi |
| 02 | Veriyi Anlama ve İnceleme | Boyutların, veri tiplerinin, eksik değerlerin ve hedef dağılımının incelenmesi |
| 03 | Veri Temizleme | Sütun adlarının düzeltilmesi, veri geçerliliğinin kontrolü ve tekrar kayıtların kaldırılması |
| 04 | Keşifsel Veri Analizi (EDA) | Sınıf dengesizliği ve olası aykırı değerlerin incelenmesi |
| 05 | Öznitelik Mühendisliği ve Sızıntı Önleme | Özniteliklerin gözden geçirilmesi ve kimlik/sızıntı riski taşıyan sütunların çıkarılması |
| 06 | Öznitelik Analizi | Varyans, korelasyon, Mutual Information ve L1 Lasso analizleri |
| 07 | Veri Bölme | Grup duyarlı eğitim, doğrulama ve holdout test bölünmesi |
| 08 | Veri Ön İşleme | Eksik değer doldurma (imputation), kategorik kodlama ve sayısal ölçeklendirme |
| 09 | Referans Model (Baseline) | `DummyClassifier` ile çoğunluk sınıfı referansının oluşturulması |
| 10 | Logistic Regression | Doğrusal sınıflandırma modelinin eğitilmesi ve değerlendirilmesi |
| 11 | Decision Tree | Ağaç tabanlı sınıflandırma modelinin eğitilmesi ve değerlendirilmesi |
| 12 | Random Forest | Topluluk (ensemble) sınıflandırma modelinin eğitilmesi ve değerlendirilmesi |
| 13 | Model Karşılaştırması | Doğrulama sonuçlarının birden fazla performans metriğiyle karşılaştırılması |
| 14 | Nihai Model Eğitimi | Seçilen modelin tüm dış eğitim seti üzerinde yeniden eğitilmesi |
| 15 | Nihai Test Değerlendirmesi | Nihai modelin holdout test seti üzerinde bir kez değerlendirilmesi |
| 16 | Hata Analizi | Sınıflandırma hatalarının ve karışıklık matrisinin incelenmesi |
| 17 | Tekrarlanabilirlik ve Proje Çıktıları | Metriklerin, grafiklerin, logların ve nihai modelin dışa aktarılması |

### 4.1. Veri Temizleme ve Sızıntı Önleme

İlk veri hazırlama süreci şu adımları içerir:

- Dört orijinal veri seti parçasının birleştirilmesi.
- Eksik değerlerin ve tutarsız veri tiplerinin incelenmesi.
- Dosya sınırlarındaki kayıtlar da dâhil olmak üzere tekrar eden kayıtların kontrolü.
- Birebir tekrar eden kayıtların kaldırılması.
- Öznitelik kullanılabilirliğinin ve olası sızıntı risklerinin incelenmesi.

Aşağıdaki sütunlar model özniteliklerinden çıkarılmıştır:

- `srcip`
- `dstip`
- `Stime`
- `Ltime`
- `attack_cat`

Hedef değişken `Label`'dır.

Bu çıkarmalar, modelin kimlik bilgilerine, zaman damgalarına veya doğrudan hedef sınıflandırmayla ilişkili bilgilere dayanmasını önlemeye yardımcı olur.

### 4.2. Grup Duyarlı Veri Bölme (Group-Aware Data Splitting)

Bu projenin temel unsurlarından biri **`GroupShuffleSplit`** kullanımıdır.

Rastgele satır tabanlı bölme, aynı öznitelik örüntülerini hem eğitim hem test setlerine yerleştirebilir ve aşırı iyimser değerlendirme sonuçları üretebilir.

Bu riski azaltmak için birebir aynı öznitelik örüntüleri aynı gruba atanmıştır.

Bölme stratejisi şu şekildedir:

- Dış bölme (Outer split): %80 eğitim / %20 holdout test.
- İç doğrulama: yalnızca eğitim verisi üzerinde 3 katlı `StratifiedGroupKFold`.
- Dış rastgelelik tohumu (`random_state`): `42`.
- Çapraz doğrulama tohumu (`random_state`): `43`; model tohumu: `42`.

İlgili bölümler arasında aynı grupların yer almadığından emin olmak için grup çakışması (group overlap) kontrol edilmiştir.

### 4.3. Veri Ön İşleme (Data Preprocessing)

Scikit-learn kullanılarak yeniden kullanılabilir bir ön işleme hattı (pipeline) oluşturulmuştur.

Hat, sayısal ve kategorik öznitelikleri ayrı ayrı işler:

**Sayısal öznitelikler**
- Medyan (median) ile eksik değer doldurma.
- `StandardScaler(with_mean=False)` ile ölçekleme (seyrek matris yapısını korumak için).

**Kategorik öznitelikler**
- En sık görülen değer (most frequent) ile eksik değer doldurma.
- `OneHotEncoder` ile One-Hot kodlama.

Ön işleme ve öznitelik seçimi aynı `Pipeline` içindedir; her katta yalnızca o katın eğitim bölümü üzerinde eğitilir (fit), ardından doğrulama ve test verilerine uygulanır.

Bu yaklaşım, ön işleme kaynaklı veri sızıntısının önlenmesine yardımcı olur.

### 4.4. Öznitelik Analizi (Feature Analysis)

Öznitelik özelliklerini ve sınıflandırmaya olası katkılarını incelemek için aşağıdaki teknikler kullanılmıştır:

- Varyans Analizi (Variance Analysis)
- Korelasyon Analizi (Correlation Analysis)
- Mutual Information
- L1 Lasso Tabanlı Öznitelik Analizi

Bu analizler betimseldir; öznitelik dağılımları, ilişkileri ve önem düzeyleri hakkında ek içgörüler sunar.

![Kategorik Öznitelik Hacmi ve Saldırı Oranları](results/shima/visualizations/eda_categorical_attack_rates.png)

![Mutual Information En Önemli 20 Öznitelik](results/shima/visualizations/mutual_information_top20.png)

<details>
<summary><b>Sayısal Öznitelik Dağılımları (Normal vs. Attack) — Görseli Aç</b></summary>

![Normal ve Saldırı Sayısal Öznitelik Dağılımları](results/shima/visualizations/eda_normal_vs_attack_distributions.png)

</details>

### 4.5. Öznitelik Seçimi (Feature Selection)

One-Hot kodlama sonrası yaklaşık 203 sütun oluşur. Her üye bu sütunları farklı bir yöntemle azaltır:

| Yöntem | Sorumlu | Uygulama | Seçilen öznitelik (kat başına) |
|---|---|---|---:|
| Tree-Based | FATIH ÖMER | `SelectFromModel(ExtraTreesClassifier, threshold="mean")` | 23 / 28 / 22 |
| Mutual Information | SHIMA DELAVAR | `SelectKBest(mutual_info_classif, k=30)` | 30 / 30 / 30 |
| L1 | MOHAMED ALHAMID | `SelectFromModel(LogisticRegression, L1, C=0.1)` | 36 / 30 / 31 |
| No-FS (referans) | Ortak | Seçim yok | 203 / 203 / 204 |

---

## 5. Makine Öğrenmesi Modelleri

Deneysel iş akışına beş model dâhil edilmiştir:

| Model | Amaç |
|---|---|
| DummyClassifier | Çoğunluk sınıfı referans modeli (Baseline) |
| Logistic Regression | Doğrusal sınıflandırma yaklaşımı |
| Decision Tree | Doğrusal olmayan ağaç tabanlı sınıflandırma |
| Random Forest | Topluluk öğrenmesi (Ensemble) yaklaşımı |
| Extra Trees | Daha rastgele bölmeler kullanan ikinci topluluk yöntemi |

Aday modeller aynı doğrulama stratejisi kullanılarak değerlendirilmiştir.

### Değerlendirme Metrikleri

Veri seti dengesiz olduğu için tek başına doğruluk (Accuracy) yeterli değildir.

Aşağıdaki metrikler kullanılmıştır:

| Metrik | Amaç |
|---|---|
| Accuracy | Genel sınıflandırma doğruluğu |
| Precision | Saldırı olarak tahmin edilen kayıtların güvenilirliği |
| Recall | Gerçek saldırıların tespit edilme oranı |
| F1-Score | Precision ve Recall arasındaki denge (saldırı sınıfı) |
| F1-macro | İki sınıfın F1 değerlerinin eşit ağırlıklı ortalaması |
| Balanced Accuracy | Her iki sınıfın ortalama recall değeri |
| MCC | Sınıflandırma kalitesinin dengeli ölçüsü |
| ROC-AUC | İki sınıfı birbirinden ayırma yeteneği |
| Average Precision | Precision-Recall performansı |

Sınıf dengesizliği altında pozitif sınıf tespitini etkin biçimde değerlendirdiği için birincil model seçim metriği olarak **Average Precision (AP)** kullanılmıştır.

---

## 6. Deney Sonuçları

### 6.1. Çapraz Doğrulama Sonuçları

Aşağıdaki değerler yalnızca eğitim verisinde, 3 katlı `StratifiedGroupKFold` ile elde edilmiştir (ortalama ± standart sapma). Beş model içinde her öznitelik seçimi yönteminde en yüksek AP'ye Random Forest ulaşmıştır.

| Öznitelik Seçimi | Random Forest | Average Precision | F1-macro | Recall | Precision | MCC | Öznitelik |
|---|---|---:|---:|---:|---:|---:|---:|
| **Mutual Information** | **Ayarlı** | **0,9858 ± 0,0004** | **0,9423** | 0,9922 | **0,8081** | **0,8898** | 30 |
| Mutual Information | Varsayılan | 0,9839 ± 0,0007 | 0,9371 | 0,9963 | 0,7899 | 0,8810 | 30 |
| L1 | Ayarlı | 0,9838 ± 0,0010 | 0,9388 | 0,9948 | 0,7958 | 0,8838 | 32,3 |
| Tree-Based | Ayarlı | 0,9833 ± 0,0011 | 0,9355 | 0,9971 | 0,7846 | 0,8782 | 24,3 |
| L1 | Varsayılan | 0,9823 ± 0,0013 | 0,9356 | 0,9974 | 0,7846 | 0,8784 | 32,3 |
| No-FS (referans) | Varsayılan | 0,9818 ± 0,0010 | 0,9324 | **0,9998** | 0,7736 | 0,8729 | 203,3 |
| Tree-Based | Varsayılan | 0,9817 ± 0,0010 | 0,9340 | 0,9986 | 0,7791 | 0,8756 | 24,3 |

Tüm modellerin tablosu: [`final_all_models_cv_comparison.csv`](results/final_comparison/final_all_models_cv_comparison.csv).

![Öznitelik Seçimi Yöntemlerine Göre Random Forest 3-Katlı CV Karşılaştırması](results/final_comparison/final_rf_cv_comparison.png)

### 6.2. Model Seçimi

En yüksek CV AP kuralına göre **Mutual Information + ayarlanmış Random Forest** seçilmiştir. Seçimde holdout verisi kullanılmamıştır.

- **Ayarlar:** `n_estimators=60`, `max_depth=30`, `min_samples_leaf=10`, `min_samples_split=5`, `max_features=0.3`.
- **Overfitting:** Ortalama eğitim–doğrulama AP farkı 0,0077'dir; ekibin 0,02 sınırının altındadır.
- **Ödünleşim:** Seçilen model daha az yanlış alarm verir, ancak varsayılan modellerden biraz daha fazla saldırı kaçırır.
- **Sınırlılıklar:** Yöntemler arası farklar küçüktür, yalnızca 3 kat vardır, ayarlı skorlar ayarın seçildiği katlardan gelir ve ayarlı bir No-FS modeli çalıştırılmamıştır.

Ayrıntılı yorum: [`results/final_comparison/README.md`](results/final_comparison/README.md).

### 6.3. Nihai Holdout Test Sonuçları

Seçilen model tüm eğitim setiyle (1.647.669 kayıt) yeniden eğitilmiş ve holdout test setinde bir kez değerlendirilmiştir.

| Metrik | Holdout Sonucu |
|---|---:|
| Average Precision | **0,9869** |
| ROC-AUC | 0,9993 |
| F1-macro | 0,9440 |
| F1-Score (Attack) | 0,8940 |
| Precision (Attack) | 0,8126 |
| Recall (Attack) | 0,9934 |
| Balanced Accuracy | 0,9909 |
| MCC | 0,8930 |
| Accuracy | 0,9886 |

### 6.4. Karışıklık Matrisi ve Hata Analizi

Holdout test seti **411.745 kayıt** içerir.

| Gerçek / Tahmin | Normal | Attack |
|---|---:|---:|
| **Normal** | 387.254 | 4.565 |
| **Attack** | 131 | 19.795 |

Model **19.926** saldırının **19.795**'ini tespit etmiş, **131**'ini kaçırmıştır. Kaçırılanların 90'ı Fuzzers, 30'u Analysis türündedir. Alarmların yaklaşık %18,7'si yanlıştır.

Model kararlarında `sttl` ve `ct_state_ttl` baskındır (Gini öneminin yaklaşık %57'si). Bu örüntü veri setinin üretildiği ortama özgü olabilir; sonuçlar üretim ortamı garantisi olarak yorumlanmamalıdır.

### 6.5. Tarihsel No-FS Sonucu

İlk aşamada seçilen No-FS Random Forest aynı holdout satırlarında AP 0,9825, Precision 0,7754 ve Recall 0,9998 elde etmişti (FP 5.772, FN 4). Bu sonuç [`results/legacy_no_fs/`](results/legacy_no_fs/) altında arşivlenmiştir ve nihai sonuç değildir. Holdout daha önce bu model için kullanıldığından, proje açısından tamamen el değmemiş sayılamaz; ancak nihai modelin seçiminde kullanılmamıştır.

### 6.6. Ekip Bazlı Görsel Karşılaştırmalar

#### Mutual Information (MI-FS — Seçilen Yöntem)

![MI-FS Beş Model Average Precision Karşılaştırması](results/shima/visualizations/shima_mi_fs_ap_comparison.png)

![MI-FS 3-Katlı Out-of-Fold Karışıklık Matrisleri](results/shima/visualizations/shima_mi_fs_confusion_matrices.png)

<details>
<summary><b>Tree-Based FS (FATIH ÖMER) — Beş Model Karşılaştırması ve Overfitting Analizi</b></summary>

![Tree-FS Beş Model Birincil Metrik Karşılaştırması](results/fatih/visualizations/fig1_model_comparison_primary_metrics.png)

![Tree-FS Ayarlı Random Forest Overfitting Analizi](results/fatih/visualizations/fig7_overfitting_analysis.png)

</details>

<details>
<summary><b>L1 FS (MOHAMED ALHAMID) — Beş Model Karşılaştırması</b></summary>

![L1-FS Beş Model Birincil Metrik Karşılaştırması](results/mohamed/visualizations/fig1_l1_model_comparison_primary_metrics.png)

</details>

---

## 7. Ekip Üyeleri ve Sorumlulukları

Bu proje üç ekip üyesi tarafından iş birliği içinde geliştirilmiştir:

| Ekip Üyesi | Notebook Dosyaları | Ana Sorumluluklar |
|---|---|---|
| **FATIH ÖMER** | `notebooks/FATIH_OMER/FATIH_DATA_PREPARATION.ipynb`<br>`notebooks/FATIH_OMER/FATIH_TREE_FEATURE_SELECTION.ipynb` | Veri seti birleştirme, veri kalitesi değerlendirmesi, temizleme, öznitelik envanteri, sızıntı önleme, grup duyarlı bölme, ön işleme hattı, Tree-Based Feature Selection, Random Forest Tuning ve Overfitting Analizi |
| **SHIMA DELAVAR** | `notebooks/SHIMA_DELAVAR/SHIMA_EDA.ipynb`<br>`notebooks/SHIMA_DELAVAR/SHIMA_MUTUAL_INFORMATION.ipynb` | Keşifsel veri analizi (EDA), sınıf dengesizliği ve aykırı değer analizi, kategorik/sayısal dağılımlar, Mutual Information Feature Selection (MI-FS), 5 model değerlendirmesi, kararlılık/karşılaştırma analizleri, RF Tuning ve Overfitting Analizi |
| **MOHAMED ALHAMID** | `notebooks/MOHAMED_ALHAMID/MOHAMED_L1_FEATURE_SELECTION.ipynb`<br>`notebooks/MOHAMED_ALHAMID/MOHAMED_MODEL_EVALUATION.ipynb` | Çoğunluk sınıfı referans modeli, L1 Feature Selection (5 model), Logistic Regression, model karşılaştırması, RF Tuning ve Overfitting Analizi, tarihsel No-FS holdout değerlendirmesi ve model dışa aktarımı |

Uygulama ve deney sorumluluklarını düzenli tutmak amacıyla ortak pipeline bileşenleri `src/` ile `notebooks/COMMON_PIPELINE.ipynb` içinde toplanmış, her ekip üyesinin çalışması kendi klasöründeki iki Jupyter Notebook dosyasına ayrılmıştır.

---

## 8. Proje Mimarisi

```text
Cyber-Attack-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── COMMON_PIPELINE.ipynb
│   ├── FATIH_OMER/
│   │   ├── FATIH_DATA_PREPARATION.ipynb
│   │   └── FATIH_TREE_FEATURE_SELECTION.ipynb
│   ├── SHIMA_DELAVAR/
│   │   ├── SHIMA_EDA.ipynb
│   │   └── SHIMA_MUTUAL_INFORMATION.ipynb
│   └── MOHAMED_ALHAMID/
│       ├── MOHAMED_L1_FEATURE_SELECTION.ipynb
│       └── MOHAMED_MODEL_EVALUATION.ipynb
│
├── results/
│   ├── fatih/
│   ├── shima/
│   ├── mohamed/
│   ├── final_comparison/
│   │   └── holdout/
│   └── legacy_no_fs/
│
├── models/
│   ├── final_mutual_info_tuned_random_forest_pipeline.joblib
│   └── selected_final_pipeline.joblib
│
├── docs/
│   └── PROJECT_DOCUMENTATION.md
│
├── src/
├── report/
├── presentation/
│
├── README.md
├── requirements.txt
└── .gitignore
```

### Klasör Açıklamaları

| Klasör | Amaç |
|---|---|
| `data/raw/` | Orijinal UNSW-NB15 veri seti dosyaları |
| `data/processed/` | İşlenmiş veri setleri |
| `notebooks/` | Ortak referans notebook (`COMMON_PIPELINE.ipynb`) ve ekip üyelerinin klasörlere ayrılmış notebook dosyaları |
| `results/fatih/` | FATIH ÖMER Tree-Based Feature Selection, tuning, overfitting, gain ve görselleştirme çıktıları |
| `results/shima/` | SHIMA DELAVAR EDA ve Mutual Information Feature Selection (MI-FS) değerlendirme, gain, görselleştirme, tuning ve overfitting çıktıları |
| `results/mohamed/` | MOHAMED ALHAMID L1 Feature Selection değerlendirme, gain, görselleştirme, tuning ve overfitting çıktıları |
| `results/final_comparison/` | Yöntemlerin nihai CV karşılaştırması, seçim kararı, yorum ve `holdout/` altında nihai test sonuçları |
| `results/legacy_no_fs/` | Tarihsel No-FS doğrulama, karşılaştırma ve holdout arşiv çıktıları (`random/`, `decision/`, `logistic/`, `comparison_and_holdout/`) |
| `models/` | `final_mutual_info_tuned_random_forest_pipeline.joblib` (nihai model) ve `selected_final_pipeline.joblib` (tarihsel No-FS modeli) |
| `docs/` | Proje teknik dokümantasyonu ve veri sözlüğü (`PROJECT_DOCUMENTATION.md`) |
| `src/` | Ortak Python modülleri (`config.py`, `data_loading.py`, `data_cleaning.py`, `data_split.py`, `preprocessing.py`, `feature_selection.py`, `models.py`, `evaluation.py`, `cv_pipeline.py`, `final_comparison.py`, `final_evaluation.py`) |
| `report/` | Final raporu (Word ve PDF) |
| `presentation/` | Proje sunum dosyaları |

Büyük ham veri setleri ve eğitilmiş model dosyaları `.gitignore` aracılığıyla Git takibinden hariç tutulmuştur.

---

## 9. Kurulum ve Kullanım

### Gereksinimler

- Python 3.12 veya üzeri (nihai model Python 3.12.10 ile eğitildi)
- Jupyter Notebook
- VS Code (önerilen)
- `requirements.txt` içinde listelenen gerekli Python paketleri
- Kayıtlı `.joblib` modellerini yüklemek için scikit-learn 1.8.0 (modellerin kaydedildiği sürüm)

### 1. Depoyu Klonlayın

```bash
git clone https://github.com/fatihomar/Cyber-Attack-Detection.git

cd Cyber-Attack-Detection
```

### 2. Bağımlılıkları Kurun

```bash
pip install -r requirements.txt
```

### 3. Veri Setini Hazırlayın

UNSW-NB15 veri setini indirin ve gerekli beş CSV dosyasını şu klasöre yerleştirin:

```text
data/raw/
```

Klasör aşağıdaki dosyaları içermelidir:

```text
UNSW-NB15_1.csv
UNSW-NB15_2.csv
UNSW-NB15_3.csv
UNSW-NB15_4.csv
NUSW-NB15_features.csv
```

### 4. Notebook Dosyalarını Çalıştırın

Projeyi VS Code içinde açın, uygun Python çekirdeğini (kernel) seçin ve ilgili ekip notebook dosyalarını kontrollü biçimde (tarihsel arşiv bölümleri içeren dosyalarda `Run All` kullanmadan) çalıştırın:

1. **`notebooks/FATIH_OMER/`** — `FATIH_DATA_PREPARATION.ipynb` (veri hazırlama ve grup duyarlı bölme) ve `FATIH_TREE_FEATURE_SELECTION.ipynb` (Tree-Based FS, tuning ve overfitting).
2. **`notebooks/SHIMA_DELAVAR/`** — `SHIMA_EDA.ipynb` (EDA analizleri ve görseller) ve `SHIMA_MUTUAL_INFORMATION.ipynb` (MI-FS değerlendirmesi, kararlılık, karşılaştırmalar, tuning ve overfitting).
3. **`notebooks/MOHAMED_ALHAMID/`** — `MOHAMED_L1_FEATURE_SELECTION.ipynb` (L1-FS 5 model değerlendirmesi) ve `MOHAMED_MODEL_EVALUATION.ipynb` (RF tuning, overfitting ve tarihsel No-FS değerlendirmesi).
4. **`notebooks/COMMON_PIPELINE.ipynb`** — Ortak doğrulama referansı ve `src/` modüllerinin kaynak pipeline'ı.

Notebook dosyaları ilgili çıktılarını `results/` altındaki ekip klasörlerine (`results/fatih/`, `results/shima/`, `results/mohamed/`) kaydeder.

### 5. Nihai Karşılaştırma ve Değerlendirme

```bash
python -m src.final_comparison
python -m src.final_evaluation
```

İlk komut kayıtlı CV sonuçlarını okuyup kazananı belirler; model eğitmez. İkinci komut kazananı eğitir ve holdout üzerinde değerlendirir. Çıktılar zaten varsa ikinci komut çalışmayı reddeder; böylece holdout değerlendirmesi yanlışlıkla tekrarlanmaz.

---

## 10. Git İş Akışı ve İş Birliği

Proje, düzenli iş birliğini desteklemek için dal (branch) tabanlı bir Git iş akışı izler.

Her ekip üyesi ayrı bir özellik dalı (feature branch) üzerinde çalışır:

| Branch | Sorumluluk |
|---|---|
| `feat/fatih-preprocessing-rf` | Veri hazırlama ve Random Forest |
| `feat/shima-feature-analysis-dt` | Öznitelik analizi ve Decision Tree |
| `feat/mohamed-lr-final-eval` | Logistic Regression ve nihai değerlendirme |

Değişiklikler, **Pull Request** aracılığıyla incelenir ve `main` dalına birleştirilir.

Bu iş akışı; kod düzenini korumaya, bireysel katkıları izlemeye ve birleştirme çakışmalarını azaltmaya yardımcı olur.

---

## 11. Kullanılan Teknolojiler

| Kategori | Teknolojiler |
|---|---|
| Programlama Dili | Python |
| Veri İşleme | Pandas, NumPy |
| Makine Öğrenmesi | Scikit-learn |
| Veri Görselleştirme | Matplotlib, Seaborn |
| Model Kaydı | Joblib |
| Geliştirme Ortamı | Jupyter Notebook, VS Code |
| Sürüm Kontrolü | Git, GitHub |

---

## 12. Gelecek Geliştirmeler

Projeyi genişletmek için olası yönelimler şunlardır:

- Ek makine öğrenmesi algoritmalarının test edilmesi.
- Daha geniş bütçeli ve iç içe (nested) çapraz doğrulamalı hiperparametre optimizasyonu.
- Farklı ağ trafiği veri setleri üzerinde performans değerlendirmesi.
- Kavram kayması (concept drift) ve değişen saldırı örüntülerinin incelenmesi.
- Büyük ölçekli trafik için çıkarım (inference) verimliliğinin artırılması.
- Ağ trafiği analizi için web tabanlı bir arayüz geliştirilmesi.
- Gerçek zamanlı saldırı tespitinin araştırılması.

---

## 13. Proje Bilgileri

**Proje Adı:** UNSW-NB15 Cyber Attack Detection  
**Proje Türü:** Akademik Makine Öğrenmesi Projesi  
**Alan:** Siber Güvenlik / Ağ Saldırı Tespiti  
**Görev:** İkili Sınıflandırma (Binary Classification)  
**Veri Seti:** UNSW-NB15  
**Nihai Model:** Mutual Information (30 öznitelik) + ayarlanmış Random Forest  
**Birincil Seçim Metriği:** Average Precision (AP)

**GitHub Deposu:**  
https://github.com/fatihomar/Cyber-Attack-Detection

---

## 14. Kaynakça

[1] N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," in *2015 Military Communications and Information Systems Conference (MilCIS)*, 2015, pp. 1–6, doi: [10.1109/MilCIS.2015.7348942](https://doi.org/10.1109/MilCIS.2015.7348942).

---

*Makine öğrenmesi, veri kalitesi, güvenilir model değerlendirmesi ve siber güvenlik odaklı iş birliğine dayalı bir üniversite projesi olarak geliştirilmiştir.*
