# Teknik Dokümantasyon ve Veri Sözlüğü — UNSW-NB15 Cyber Attack Detection

Bu doküman, **UNSW-NB15 Cyber Attack Detection** (FET445 — *Cybertrio*) makine öğrenmesi projesinin mimarisini, ekip görev dağılımını, tekrarlanabilir çalıştırma sırasını, nihai deney özetini ve tam **UNSW-NB15 Veri Sözlüğü**nü tek bir düzenli kaynakta bir araya getirir.

---

## İçindekiler

1. [Proje ve Ekip Bilgileri](#1-proje-ve-ekip-bilgileri)
2. [Sistem ve Veri Akışı Mimarisi](#2-sistem-ve-veri-akışı-mimarisi)
3. [Deney Özeti ve Nihai Model](#3-deney-özeti-ve-nihai-model)
4. [Çalıştırma ve Tekrarlanabilirlik Sırası](#4-çalıştırma-ve-tekrarlanabilirlik-sırası)
5. [GitHub Paylaşım Özeti](#5-github-paylaşım-özeti)
6. [Veri Sözlüğü (UNSW-NB15 Data Dictionary)](#6-veri-sözlüğü-unsw-nb15-data-dictionary)

---

## 1. Proje ve Ekip Bilgileri

- **Proje Adı:** UNSW-NB15 Cyber Attack Detection (İkili Ağ Saldırı Tespit Sistemi — IDS)
- **Ekip:** Cybertrio (FET445)
- **Veri Seti:** UNSW-NB15 (`2.540.047` ham kayıt → temizleme sonrası `2.059.414` kayıt, `43` model özniteliği)
- **Hedef Değişken:** `Label` (`0` = Normal ~%95,16, `1` = Attack ~%4,84)
- **Birincil Seçim Metriği:** Average Precision (AP)

| Ekip Üyesi | Öğrenci No | Notebook Dosyaları | Ana Sorumluluklar |
|---|---|---|---|
| **FATİH ÖMER** | `23040301027` | `notebooks/FATIH_OMER/FATİH_ÖMER_23040301027_Cyber Attack Detection_DATA_PREPARATION.ipynb`<br>`notebooks/FATIH_OMER/FATİH_ÖMER_23040301027_Cyber Attack Detection_FEATURE_SELECTION.ipynb` | Veri yükleme/birleştirme, tekrar kayıt temizliği, sızıntı önleme, grup duyarlı bölme, ön işleme hattı (`src/`), **Tree-Based Feature Selection**, RF Tuning ve Overfitting analizi |
| **SHIMA DELAVAR** | `23040301030` | `notebooks/SHIMA_DELAVAR/SHIMA_DELAVAR_23040301030_EDA.ipynb`<br>`notebooks/SHIMA_DELAVAR/SHIMA_DELAVAR_23040301030_MUTUAL_INFORMATION.ipynb` | Keşifsel veri analizi (EDA), dağılım/aykırı değer analizi, **Mutual Information Feature Selection (MI-FS)** 5 model değerlendirmesi, kararlılık analizleri, RF Tuning ve Overfitting analizi |
| **MOHAMED ALHAMID** | `23040301128` | `notebooks/MOHAMED_ALHAMID/MOHAMED_ALHAMİD_23040301128_L1_FEATURE_SELECTION.ipynb`<br>`notebooks/MOHAMED_ALHAMID/MOHAMED_ALHAMİD_23040301128_MODEL_EVALUATION.ipynb` | **L1 Feature Selection** 5 model değerlendirmesi, RF Tuning ve Overfitting analizi, tarihsel No-FS referans değerlendirmesi, nihai karşılaştırma ve raporlama |

---

## 2. Sistem ve Veri Akışı Mimarisi

### 2.1. Klasör Yapısı

```text
Cyber-Attack-Detection/
├── data/
│   ├── raw/                  # Ham UNSW-NB15 CSV dosyaları (5 dosya — Git'te hariç)
│   └── processed/            # İşlenmiş veriler için ayrılmış alan (Git'te hariç)
├── src/                      # Ortak Python modülleri (config, loading, cleaning, split,
│                             # preprocessing, feature_selection, models, evaluation,
│                             # cv_pipeline, final_comparison, final_evaluation)
├── notebooks/
│   ├── COMMON_PIPELINE.ipynb # Ortak doğrulama hattı ve Stage 5.5/5.6 No-FS referansı
│   ├── FATIH_OMER/           # Veri hazırlama ve Tree-FS notebook'ları
│   ├── SHIMA_DELAVAR/        # EDA ve Mutual Information notebook'ları
│   └── MOHAMED_ALHAMID/      # L1-FS ve model değerlendirme notebook'ları
├── results/
│   ├── fatih/                # Tree-FS değerlendirme, tuning, overfitting, gain, görseller
│   ├── shima/                # EDA & MI-FS değerlendirme, tuning, overfitting, gain, görseller
│   ├── mohamed/              # L1-FS değerlendirme, tuning, overfitting, gain, görseller
│   ├── final_comparison/     # Nihai CV karşılaştırması, seçim kararı ve holdout/ çıktıları
│   └── legacy_no_fs/         # Tarihsel No-FS doğrulama, karşılaştırma ve holdout arşivi
├── models/                   # final_mutual_info_tuned_random_forest_pipeline.joblib (nihai)
│                             # ve selected_final_pipeline.joblib (tarihsel No-FS)
├── docs/
│   └── PROJECT_DOCUMENTATION.md
├── report/                   # Final proje raporu (PDF ve Word)
├── presentation/             # Proje sunum dosyaları
├── README.md
├── requirements.txt
└── .gitignore
```

### 2.2. Veri ve Makine Öğrenmesi Akışı

```text
                   ┌──────────────────────────────┐
                   │   data/raw/ (UNSW-NB15 x5)   │
                   └──────────────┬───────────────┘
                                  │  src/ (Ortak Modüller)
          ┌───────────────────────┼───────────────────────┐
          ▼                       ▼                       ▼
┌─────────────────────┐ ┌─────────────────────┐ ┌─────────────────────────┐
│ notebooks/          │ │ notebooks/          │ │ notebooks/              │
│ FATIH_OMER/         │ │ SHIMA_DELAVAR/      │ │ MOHAMED_ALHAMID/        │
│ • Data Preparation  │ │ • EDA               │ │ • L1 Feature Selection  │
│ • Tree-FS + Tuning  │ │ • Mutual Information│ │ • Model Evaluation      │
│ • Overfitting       │ │   (5 Models + Plots)│ │   (Tuning + Legacy Ref) │
└──────────┬──────────┘ └──────────┬──────────┘ └────────────┬────────────┘
           │                       │                         │
           └───────────────────────┼─────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              results/ (Ekip Bazlı Düzenli Çıktı Katmanı)                │
│ • results/fatih/        • results/shima/        • results/mohamed/      │
│ • results/final_comparison/             • results/legacy_no_fs/         │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
                     ┌───────────────────────────┐
                     │          models/          │
                     │ final_mutual_info_tuned_  │
                     │ random_forest_pipeline    │
                     └───────────────────────────┘
```

### 2.3. Temel Mimari İlkeler

- **Sızıntı Önleme (Zero Data Leakage):** Kimlik ve zaman sütunları (`srcip`, `dstip`, `Stime`, `Ltime`, `attack_cat`) çıkarılır; ön işleme (imputation, `StandardScaler(with_mean=False)`, `OneHotEncoder`) ve öznitelik seçimi her katta yalnızca eğitim bölümü üzerinde eğitilen tek bir `Pipeline` içindedir.
- **Grup Duyarlı Bölme (Group-Aware Split):** Dış bölmede %80 eğitim (`1.647.669`) / %20 holdout test (`411.745`) için `GroupShuffleSplit` (`OUTER_SEED=42`), iç doğrulamada 3 katlı `StratifiedGroupKFold` (`CV_SEED=43`, `MODEL_SEED=42`) kullanılır.
- **Merkezi Seçim ve Tek Seferlik Holdout:** `src/final_comparison.py` yalnızca kayıtlı CV çıktılarını okuyarak kazananı belirler; `src/final_evaluation.py` kazanan modeli tüm eğitim setinde eğitip holdout üzerinde yalnızca bir kez değerlendirir (çıktılar varsa yeniden çalışmayı reddeder).

---

## 3. Deney Özeti ve Nihai Model

Üç öznitelik seçimi yöntemi (Tree-Based, Mutual Information, L1) ve No-FS referansı aynı 5 sınıflandırıcı (`DummyClassifier`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `ExtraTrees`) ile değerlendirilmiştir.

- **Seçilen Nihai Model:** **Mutual Information (`k=30`) + Ayarlanmış Random Forest**
  - Hiperparametreler: `n_estimators=60`, `max_depth=30`, `min_samples_leaf=10`, `min_samples_split=5`, `max_features=0.3`
  - Kayıtlı Model: `models/final_mutual_info_tuned_random_forest_pipeline.joblib`
- **Çapraz Doğrulama (3-Fold CV):** `AP = 0,9858 ± 0,0004` | `F1-macro = 0,9423` | `Precision = 0,8081` | `Recall = 0,9922` | `MCC = 0,8898`
- **Nihai Holdout Test (`411.745` kayıt):** `AP = 0,9869` | `ROC-AUC = 0,9993` | `F1-macro = 0,9440` | `Precision = 0,8126` | `Recall = 0,9934` | `MCC = 0,8930` | `Accuracy = 0,9886`
  - Karışıklık Matrisi: `TN = 387.254`, `FP = 4.565`, `FN = 131`, `TP = 19.795`
  - Hata Analizi: Kaçırılan `131` saldırının `90`'ı Fuzzers, `30`'u Analysis, `10`'u Exploits, `1`'i Generic türündedir.
- **Tarihsel Arşiv:** İlk aşamadaki No-FS sonuçları (`results/legacy_no_fs/` ve `models/selected_final_pipeline.joblib`) bilimsel şeffaflık amacıyla korunmaktadır. Ayrıntılı yorumlar için bkz. [`results/final_comparison/README.md`](../results/final_comparison/README.md).

---

## 4. Çalıştırma ve Tekrarlanabilirlik Sırası

Gereksinimler: **Python 3.12+** (nihai model Python 3.12.10 ve `scikit-learn 1.8.0` ile eğitilmiştir) ve `requirements.txt` paketleri.

1. **Veri Seti:** UNSW-NB15'in 5 CSV dosyasını (`UNSW-NB15_1.csv`–`4.csv` ve `NUSW-NB15_features.csv`) `data/raw/` klasörüne yerleştirin.
2. **Ekip Notebook Dosyaları** *(yerel ortamda göreceli `../../` yollarını kullanır)*:
   - `notebooks/FATIH_OMER/` → `DATA_PREPARATION` ardından `FEATURE_SELECTION`
   - `notebooks/SHIMA_DELAVAR/` → `EDA` ardından `MUTUAL_INFORMATION`
   - `notebooks/MOHAMED_ALHAMID/` → `L1_FEATURE_SELECTION` ardından `MODEL_EVALUATION`
   - `notebooks/COMMON_PIPELINE.ipynb` → Ortak referans (yeniden çalıştırılması gerekmez).
3. **Nihai Karşılaştırma ve Holdout Değerlendirmesi:**
   ```bash
   python -m src.final_comparison
   python -m src.final_evaluation
   ```

> **Not:** Tarihsel arşiv bölümleri içeren notebook dosyalarında **`Run All` kullanılmamalıdır**. Veri seti 2,5 milyondan fazla satır içerdiğinden ağır deneyler arasında çekirdeği yeniden başlatmak (`Restart Kernel`) bellek kullanımını dengede tutar.

---

## 5. GitHub Paylaşım Özeti

| GitHub'a Yüklenenler | GitHub'a Yüklenmeyenler (`.gitignore`) |
|---|---|
| `src/*.py` ve `notebooks/**/*.ipynb` | `data/raw/*` (~559 MB ham veri seti) |
| `results/**` (CSV, JSON ve PNG çıktıları) | `data/processed/*` |
| `docs/`, `report/`, `presentation/` | `models/*.joblib`, `*.pkl`, `*.h5`, `*.pt` |
| `README.md`, `requirements.txt`, `.gitignore`, `.gitkeep` | `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.venv/` |

---

## 6. Veri Sözlüğü (UNSW-NB15 Data Dictionary)

Eksik oranları ve değer aralıkları **2.540.047 ham kayıt** üzerinde, tür düzeltmesinden sonra hesaplanmıştır.  
Kısaltmalar: **K** = kaynak uç, **H** = hedef uç, **«Son 100»** = bitiş zamanına göre son 100 bağlantı.

| # | Ad | Açıklama | Tür | Birim / Aralık | Eksik (%) | Rol |
|---:|---|---|---|---|---:|---|
| 1 | `srcip` | Kaynak IP adresi | Kimlik | 43 farklı adres | 0 | Dışarıda |
| 2 | `sport` | Kaynak port numarası | Sayısal | 0 – 65.535 | <0,001 | Öznitelik |
| 3 | `dstip` | Hedef IP adresi | Kimlik | 47 farklı adres | 0 | Dışarıda |
| 4 | `dsport` | Hedef port numarası | Sayısal | 0 – 538.989.345\* | <0,001 | Öznitelik |
| 5 | `proto` | İletişim protokolü | Kategorik | 135 değer: `tcp`, `udp`, `unas` … | 0 | Öznitelik |
| 6 | `state` | Bağlantı durumu | Kategorik | 16 değer: `FIN`, `CON`, `INT` … | 0 | Öznitelik |
| 7 | `dur` | Akışın toplam süresi | Sayısal | 0 – 8.786,64 sn | 0 | Öznitelik |
| 8 | `sbytes` | K→H bayt sayısı | Sayısal | 0 – 14.355.774 bayt | 0 | Öznitelik |
| 9 | `dbytes` | H→K bayt sayısı | Sayısal | 0 – 14.657.531 bayt | 0 | Öznitelik |
| 10 | `sttl` | K→H yaşam süresi (TTL) | Sayısal | 0 – 255 | 0 | Öznitelik |
| 11 | `dttl` | H→K yaşam süresi (TTL) | Sayısal | 0 – 254 | 0 | Öznitelik |
| 12 | `sloss` | K tarafında yeniden iletilen veya düşen paket | Sayısal | 0 – 5.319 paket | 0 | Öznitelik |
| 13 | `dloss` | H tarafında yeniden iletilen veya düşen paket | Sayısal | 0 – 5.507 paket | 0 | Öznitelik |
| 14 | `service` | Uygulama servisi (`-`: bilinmiyor/az kullanılan) | Kategorik | 13 değer: `-`, `dns`, `http` … | 0 | Öznitelik |
| 15 | `Sload` | K yönünde veri hızı | Sayısal | 0 – 5.988.000.256 bit/sn | 0 | Öznitelik |
| 16 | `Dload` | H yönünde veri hızı | Sayısal | 0 – 128.761.904 bit/sn | 0 | Öznitelik |
| 17 | `Spkts` | K→H paket sayısı | Sayısal | 0 – 10.646 paket | 0 | Öznitelik |
| 18 | `Dpkts` | H→K paket sayısı | Sayısal | 0 – 11.018 paket | 0 | Öznitelik |
| 19 | `swin` | K TCP pencere değeri | Sayısal | 0 – 255 | 0 | Öznitelik |
| 20 | `dwin` | H TCP pencere değeri | Sayısal | 0 – 255 | 0 | Öznitelik |
| 21 | `stcpb` | K TCP başlangıç sıra numarası | Sayısal | 0 – 4.294.958.913 | 0 | Öznitelik |
| 22 | `dtcpb` | H TCP başlangıç sıra numarası | Sayısal | 0 – 4.294.953.724 | 0 | Öznitelik |
| 23 | `smeansz` | K'nin gönderdiği ortalama paket boyutu | Sayısal | 0 – 1.504 bayt | 0 | Öznitelik |
| 24 | `dmeansz` | H'nin gönderdiği ortalama paket boyutu | Sayısal | 0 – 1.500 bayt | 0 | Öznitelik |
| 25 | `trans_depth` | HTTP istek/yanıt işlem derinliği | Sayısal | 0 – 172 | 0 | Öznitelik |
| 26 | `res_bdy_len` | HTTP yanıtının sıkıştırılmamış boyutu | Sayısal | 0 – 6.558.056 bayt | 0 | Öznitelik |
| 27 | `Sjit` | K gecikme değişimi (jitter) | Sayısal | 0 – 1.483.830,92 ms | 0 | Öznitelik |
| 28 | `Djit` | H gecikme değişimi (jitter) | Sayısal | 0 – 781.221,12 ms | 0 | Öznitelik |
| 29 | `Stime` | Kaydın başlangıç zamanı | Tarih | 22.01–18.02.2015 | 0 | Dışarıda |
| 30 | `Ltime` | Kaydın bitiş zamanı | Tarih | 22.01–18.02.2015 | 0 | Dışarıda |
| 31 | `Sintpkt` | K paketleri arası süre | Sayısal | 0 – 84.371,50 ms | 0 | Öznitelik |
| 32 | `Dintpkt` | H paketleri arası süre | Sayısal | 0 – 59.485,32 ms | 0 | Öznitelik |
| 33 | `tcprtt` | TCP kurulum gidiş-dönüş süresi (`synack + ackdat`) | Sayısal | 0 – 10,04 sn | 0 | Öznitelik |
| 34 | `synack` | SYN ile SYN-ACK arası süre | Sayısal | 0 – 4,525 sn | 0 | Öznitelik |
| 35 | `ackdat` | SYN-ACK ile ACK arası süre | Sayısal | 0 – 5,512 sn | 0 | Öznitelik |
| 36 | `is_sm_ips_ports` | K ve H'nin IP ve portları aynıysa 1 | İkili | 0 – 1 | 0 | Öznitelik |
| 37 | `ct_state_ttl` | Durum ve TTL aralığına göre sayaç | Sayısal | 0 – 6 | 0 | Öznitelik |
| 38 | `ct_flw_http_mthd` | HTTP metodu (Get, Post) içeren akış sayısı | Sayısal | 0 – 36 | 53,08 | Öznitelik |
| 39 | `is_ftp_login` | FTP oturumuna parola ile girildiyse 1 | İkili\* | 0 – 4 | 56,29 | Öznitelik |
| 40 | `ct_ftp_cmd` | FTP oturumunda komut içeren akış sayısı | Sayısal | 0 – 8 | 56,29 | Öznitelik |
| 41 | `ct_srv_src` | Son 100: aynı servis ve K adresi | Sayısal | 1 – 67 | 0 | Öznitelik |
| 42 | `ct_srv_dst` | Son 100: aynı servis ve H adresi | Sayısal | 1 – 67 | 0 | Öznitelik |
| 43 | `ct_dst_ltm` | Son 100: aynı H adresi | Sayısal | 1 – 67 | 0 | Öznitelik |
| 44 | `ct_src__ltm` | Son 100: aynı K adresi | Sayısal | 1 – 67 | 0 | Öznitelik |
| 45 | `ct_src_dport_ltm` | Son 100: aynı K adresi ve H portu | Sayısal | 1 – 67 | 0 | Öznitelik |
| 46 | `ct_dst_sport_ltm` | Son 100: aynı H adresi ve K portu | Sayısal | 1 – 60 | 0 | Öznitelik |
| 47 | `ct_dst_src_ltm` | Son 100: aynı K ve H adresi | Sayısal | 1 – 67 | 0 | Öznitelik |
| 48 | `attack_cat` | Saldırı türü; hedefi doğrudan sızdırır | Kategorik | 9 tür; normal akışta boş | 87,35 | Dışarıda (sızıntı) |
| 49 | `Label` | `0` = Normal, `1` = Saldırı | İkili | 0 – 1 | 0 | Hedef |

> \* **Veri Notları:** `is_ftp_login` tanım gereği ikilidir, ancak 186 kayıtta `2` veya `4` değeri bulunur. `dsport` sütununda `65.535` üzerinde iki kayıt yer alır.
>
> **Dışarıda Bırakma Gerekçeleri:** `srcip` ve `dstip` ezberleme (overfitting) riski; `Stime` ve `Ltime` zaman sızıntısı; `attack_cat` doğrudan hedef sızıntısı nedeniyle model girdilerinden çıkarılmıştır.
