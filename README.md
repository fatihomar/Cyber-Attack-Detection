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

Üç makine öğrenmesi algoritması değerlendirilmiştir:

- Logistic Regression
- Decision Tree
- Random Forest

Ayrıca referans noktası olarak bir **Çoğunluk Sınıfı Referans Modeli (Majority-Class Baseline)** uygulanmıştır.

Nihai model, doğrulama performansına — özellikle **Average Precision (AP)** metriğine — göre seçilmiş ve ayrı bir **Holdout Test** seti üzerinde değerlendirilmiştir.

### Öne Çıkan Özellikler

- Birden fazla büyük CSV dosyasının işlenmesi ve birleştirilmesi.
- Veri kalitesi değerlendirmesi ve tekrar eden kayıtların kaldırılması.
- Veri sızıntısının (data leakage) önlenmesi.
- Grup duyarlı eğitim, doğrulama ve test bölünmesi.
- Scikit-learn ön işleme hatları (pipelines).
- Sınıf dengesizliği altında değerlendirme.
- Üç makine öğrenmesi algoritmasının karşılaştırılması.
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
| Kaldırılan tekrar kayıt sayısı | 480.632 |
| Temizleme sonrası kayıt sayısı | Yaklaşık 2.059.415 |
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
| 15 | Nihai Test Değerlendirmesi | Nihai modelin dokunulmamış holdout test seti üzerinde değerlendirilmesi |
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
- İç bölme (Inner split): eğitim ve doğrulama ayrımı.
- Dış rastgelelik tohumu (`random_state`): `42`.
- İç rastgelelik tohumu (`random_state`): `43`.

İlgili bölümler arasında aynı grupların yer almadığından emin olmak için grup çakışması (group overlap) kontrol edilmiştir.

### 4.3. Veri Ön İşleme (Data Preprocessing)

Scikit-learn kullanılarak yeniden kullanılabilir bir ön işleme hattı (pipeline) oluşturulmuştur.

Hat, sayısal ve kategorik öznitelikleri ayrı ayrı işler:

**Sayısal öznitelikler**
- Medyan (median) ile eksik değer doldurma.
- `StandardScaler` ile standartlaştırma.

**Kategorik öznitelikler**
- En sık görülen değer (most frequent) ile eksik değer doldurma.
- `OneHotEncoder` ile One-Hot kodlama.

Ön işleme dönüşümleri yalnızca eğitim verisi üzerinde eğitilir (fit) ve ardından doğrulama ile test verilerine uygulanır.

Bu yaklaşım, ön işleme kaynaklı veri sızıntısının önlenmesine yardımcı olur.

### 4.4. Öznitelik Analizi (Feature Analysis)

Öznitelik özelliklerini ve sınıflandırmaya olası katkılarını incelemek için aşağıdaki teknikler kullanılmıştır:

- Varyans Analizi (Variance Analysis)
- Korelasyon Analizi (Correlation Analysis)
- Mutual Information
- L1 Lasso Tabanlı Öznitelik Analizi

Bu analizler; öznitelik dağılımları, ilişkileri ve önem düzeyleri hakkında ek içgörüler sunar.

---

## 5. Makine Öğrenmesi Modelleri

Deneysel iş akışına dört yaklaşım dâhil edilmiştir:

| Model | Amaç |
|---|---|
| DummyClassifier | Çoğunluk sınıfı referans modeli (Baseline) |
| Logistic Regression | Doğrusal sınıflandırma yaklaşımı |
| Decision Tree | Doğrusal olmayan ağaç tabanlı sınıflandırma |
| Random Forest | Topluluk öğrenmesi (Ensemble) yaklaşımı |

Aday modeller aynı doğrulama stratejisi kullanılarak değerlendirilmiştir.

### Değerlendirme Metrikleri

Veri seti dengesiz olduğu için tek başına doğruluk (Accuracy) yeterli değildir.

Aşağıdaki metrikler kullanılmıştır:

| Metrik | Amaç |
|---|---|
| Accuracy | Genel sınıflandırma doğruluğu |
| Precision | Saldırı olarak tahmin edilen kayıtların güvenilirliği |
| Recall | Gerçek saldırıların tespit edilme oranı |
| F1-Score | Precision ve Recall arasındaki denge |
| Balanced Accuracy | Her iki sınıfın ortalama recall değeri |
| MCC | Sınıflandırma kalitesinin dengeli ölçüsü |
| ROC-AUC | İki sınıfı birbirinden ayırma yeteneği |
| Average Precision | Precision-Recall performansı |

Sınıf dengesizliği altında pozitif sınıf tespitini etkin biçimde değerlendirdiği için birincil model seçim metriği olarak **Average Precision (AP)** kullanılmıştır.

---

## 6. Deney Sonuçları

### 6.1. Doğrulama (Validation) Sonuçları

Aşağıdaki tablo üç aday modelin grup duyarlı doğrulama sonuçlarını göstermektedir:

| Model | Accuracy | Precision | Recall | F1-Score | Balanced Acc. | MCC | ROC-AUC | Average Precision | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | %98,58 | %77,64 | **%99,98** | %87,40 | **%99,25** | %87,44 | **0,9991** | **0,9832** | 124,73 sn |
| Logistic Regression | %98,55 | %77,28 | %99,74 | %87,09 | %99,11 | %87,12 | 0,9973 | 0,9348 | 15,78 sn |
| Decision Tree | **%99,00** | **%86,10** | %94,93 | **%90,30** | %97,07 | **%89,90** | 0,9735 | 0,9189 | 82,95 sn |

### 6.2. Model Seçimi

**Random Forest**, **0,9832** ile en yüksek **Average Precision** skoruna ulaşarak nihai model olarak seçilmiştir.

Ayrıca şu sonuçları elde etmiştir:

- ROC-AUC: 0,9991
- Recall: %99,98
- Balanced Accuracy: %99,25

Decision Tree doğrulama verisinde daha yüksek Accuracy ve F1-Score elde etse de, Random Forest daha güçlü Average Precision ve Recall performansı sunmaktadır.

Saldırı tespitinde kötü amaçlı ağ trafiğini kaçırmak kritik bir endişe olduğundan, bu sonuçlar projenin birincil seçim kriteri altında Random Forest modelini tercih edilen aday hâline getirmiştir.

### 6.3. Nihai Holdout Test Sonuçları

Seçilen Random Forest modeli, tüm dış eğitim seti kullanılarak yeniden eğitilmiş ve daha önce hiç dokunulmamış holdout test seti üzerinde değerlendirilmiştir.

| Metrik | Nihai Test Sonucu |
|---|---:|
| Accuracy | %98,60 |
| Precision | %77,54 |
| Recall | **%99,98** |
| F1-Score | %87,34 |
| Balanced Accuracy | **%99,25** |
| MCC | %87,39 |
| ROC-AUC | **0,9991** |
| Average Precision | **0,9825** |
| Nihai Eğitim Süresi | 393,05 sn |

### 6.4. Karışıklık Matrisi (Confusion Matrix)

Nihai holdout test seti **411.745 kayıt** içermektedir.

| Gerçek / Tahmin | Normal | Attack |
|---|---:|---:|
| **Normal** | 386.047 | 5.772 |
| **Attack** | 4 | 19.922 |

Model, **19.926** gerçek saldırı kaydından **19.922**'sini doğru şekilde tespit etmiştir.

Yalnızca **4** saldırı kaydı normal olarak sınıflandırılmış ve yaklaşık **%99,98** Recall değerine ulaşılmıştır.

Bu sonuçlar projenin holdout test seti üzerinde güçlü bir tespit performansına işaret etmektedir. Sonuçlar, üretim ortamı (production-level) saldırı tespiti garantisi olarak değil, bu veri seti ve deneysel değerlendirme kapsamı içinde yorumlanmalıdır.

---

## 7. Ekip Üyeleri ve Sorumlulukları

Bu proje üç ekip üyesi tarafından iş birliği içinde geliştirilmiştir:

| Ekip Üyesi | Ana Sorumluluklar |
|---|---|
| **FATIH ÖMER** | Veri seti birleştirme, veri kalitesi değerlendirmesi, temizleme, öznitelik envanteri, sızıntı önleme, grup duyarlı bölme, ön işleme hattı ve Random Forest |
| **SHIMA DELAVAR** | Sınıf dengesizliği ve aykırı değer analizi, varyans ve korelasyon analizi, Mutual Information, L1 Lasso ve Decision Tree |
| **MOHAMED ALHAMID** | Çoğunluk sınıfı referans modeli, Logistic Regression, model karşılaştırması, nihai model seçimi, holdout test değerlendirmesi, hata analizi ve model dışa aktarımı |

Uygulama ve deney sorumluluklarını düzenli tutmak amacıyla her ekip üyesi ayrı bir Jupyter Notebook üzerinde çalışmaktadır.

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
│   ├── FATIH_OMER.ipynb
│   ├── SHIMA_DELAVAR.ipynb
│   ├── MOHAMED_ALHAMID.ipynb
│   └── archive/
│
├── results/
│   ├── random/
│   ├── decision/
│   └── logistic/
│
├── models/
│   └── selected_final_pipeline.joblib
│
├── docs/
│   └── PROJECT_SUMMARY.md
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
| `notebooks/` | Ekip üyelerinin bireysel notebook dosyaları |
| `results/random/` | Random Forest doğrulama çıktıları |
| `results/decision/` | Decision Tree ve öznitelik analizi çıktıları |
| `results/logistic/` | Logistic Regression, karşılaştırma ve nihai değerlendirme çıktıları |
| `models/` | Kaydedilen nihai makine öğrenmesi hattı (pipeline) |
| `docs/` | Proje dokümantasyonu |
| `src/` | Ortak Python modülleri |
| `report/` | Akademik proje raporu |
| `presentation/` | Proje sunum dosyaları |

Büyük ham veri setleri ve eğitilmiş model dosyaları `.gitignore` aracılığıyla Git takibinden hariç tutulmuştur.

---

## 9. Kurulum ve Kullanım

### Gereksinimler

- Python 3.13+
- Jupyter Notebook
- VS Code (önerilen)
- `requirements.txt` içinde listelenen gerekli Python paketleri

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

Projeyi VS Code içinde açın, uygun Python çekirdeğini (kernel) seçin ve notebook dosyalarını şu sırayla çalıştırın:

1. `FATIH_OMER.ipynb` — Veri birleştirme, temizleme, bölme, ön işleme ve Random Forest.
2. `SHIMA_DELAVAR.ipynb` — Öznitelik analizi ve Decision Tree.
3. `MOHAMED_ALHAMID.ipynb` — Referans model, Logistic Regression, model karşılaştırması ve nihai holdout değerlendirmesi.

Notebook dosyaları ilgili çıktılarını `results/` klasörüne otomatik olarak üretir.

---

## 10. Git İş Akışı ve İş Birliği

Proje, düzenli iş birliğini desteklemek için dal (branch) tabanlı bir Git iş akışı izler.

Her ekip üyesi ayrı bir özellik dalı (feature branch) üzerinde çalışır:

| Branch | Sorumluluk |
|---|---|
| `feat/fatih-preprocessing-rf` | Veri hazırlama ve Random Forest |
| `feat/shima-eda-dt` | Öznitelik analizi ve Decision Tree |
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
- Hiperparametre optimizasyonu.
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
**Ana Model:** Random Forest  
**Birincil Seçim Metriği:** Average Precision (AP)

**GitHub Deposu:**  
https://github.com/fatihomar/Cyber-Attack-Detection

---

*Makine öğrenmesi, veri kalitesi, güvenilir model değerlendirmesi ve siber güvenlik odaklı iş birliğine dayalı bir üniversite projesi olarak geliştirilmiştir.*
