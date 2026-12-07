# Proje Özeti ve Mimari Dokümantasyonu — UNSW-NB15 Cyber Attack Detection

Bu doküman, **UNSW-NB15 Cyber Attack Detection** üniversite makine öğrenmesi projesinin **VS Code + Python + Jupyter** ortamında yerel olarak düzenlenmesi, yeniden yapılandırılması ve **GitHub**'a hazır hâle getirilmesi sürecinde yapılan tüm işlemleri ve proje mimarisini özetlemektedir.

---

## 1. Proje ve Ekip Bilgileri

- **Proje Adı:** UNSW-NB15 Cyber Attack Detection (İkili Siber Saldırı Tespiti)
- **Veri Seti:** UNSW-NB15 (4 ham CSV dosyası + 1 öznitelik/feature dosyası)
- **Ekip Üyeleri ve Sorumlulukları:**

| Ekip Üyesi | Notebook Dosyası | Sorumluluklar |
|---|---|---|
| **FATIH ÖMER** | `notebooks/FATIH_OMER.ipynb` | Veri yükleme ve birleştirme, sınır tekrar (boundary duplicate) kontrolü, veri temizleme, sızıntı (leakage) analizi, grup duyarlı (group-aware) veri bölme, ön işleme hattı (`build_preprocessor`) ve **Random Forest** model eğitimi / doğrulama çıktıları. |
| **SHIMA DELAVAR** | `notebooks/SHIMA_DELAVAR.ipynb` | Ortak veri temizleme ve bölme, **Mutual Information** öznitelik analizi (Top 20 grafiği) ve **Decision Tree** model eğitimi / doğrulama çıktıları. |
| **MOHAMED ALHAMID** | `notebooks/MOHAMED_ALHAMID.ipynb` | **Logistic Regression** eğitimi, ekip doğrulama sonuçlarının (`results/`) birleştirilmesi, modellerin karşılaştırılması, en iyi modelin seçimi, nihai **Holdout Test** değerlendirmesi, grafiklerin ve nihai modelin kaydedilmesi. |

---

## 2. Gerçekleştirilen Çalışmalar

### 2.1. Yerel Çalışma Ortamının Hazırlanması
- Yerel sistemde **Python 3.13.7** ve temel veri bilimi kütüphaneleri (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`) doğrulandı.
- Jupyter Notebook dosyalarının doğrudan VS Code içinde çalıştırılabilmesi için **`ipykernel`** kuruldu.

### 2.2. Klasör Yapısının Oluşturulması ve Dosyaların Düzenlenmesi
- GitHub projelerine uygun, standart ve temiz bir klasör yapısı oluşturuldu.
- Ham veri setini oluşturan 5 CSV dosyası (`UNSW-NB15_1.csv` – `UNSW-NB15_4.csv` ve `NUSW-NB15_features.csv`) `data/raw/` klasörüne taşındı.
- Ekip üyelerine ait 3 notebook dosyası tekil ve düzenli şekilde `notebooks/` klasörüne yerleştirildi.
- Önceden üretilmiş sonuç dosyaları `results/` klasörüne taşındı ve eski geçici `Trained_Models/` klasörü temizlendi.
- Boş klasörlerin GitHub üzerinde korunabilmesi için ilgili dizinlere `.gitkeep` dosyaları eklendi.

### 2.3. GitHub ve Proje Yapılandırma Dosyaları
- **`.gitignore`**: Büyük veri setlerinin (`data/raw/*`, `data/processed/*`), eğitilmiş model dosyalarının (`models/*`, `*.joblib`, `*.pkl`) ve geçici Jupyter/Python dosyalarının (`.ipynb_checkpoints/`, `__pycache__/`, `.venv/`) yanlışlıkla GitHub'a yüklenmesini engelleyecek şekilde yapılandırıldı.
- **`requirements.txt`**: Yalnızca projede fiilen kullanılan Python kütüphanelerini içerecek şekilde oluşturuldu.
- **`README.md`**: Proje tanıtımı, ekip görev dağılımı, klasör yapısı, kurulum ve çalıştırma sırasını içeren profesyonel bir GitHub ana sayfası hazırlandı.

### 2.4. Notebook Dosya Yollarının Güncellenmesi
- **Makine öğrenmesi mantığına ve deney sonuçlarına dokunulmadan**, tüm notebook dosyalarındaki Google Colab'a özel sabit yollar güncellendi.
- Otomatik ortam algılama (`try / except ImportError`) eklendi:
  - **Yerel ortamda (VS Code):** Veriler `../data/raw` klasöründen okunur; doğrulama tabloları ve grafikler `../results` klasörüne, nihai model dosyası ise `../models` klasörüne kaydedilir.
  - **Google Colab ortamında:** Gerekirse Google Drive bağlantısı otomatik olarak çalışmaya devam eder.

---

## 3. Proje ve Yazılım Mimarisi (Architecture)

### 3.1. Katmanlı Klasör Mimarisi (Directory Architecture)

```text
Cyber-Attack-Detection/
├── data/
│   ├── raw/                  # Ham UNSW-NB15 CSV dosyaları (Git'te hariç)
│   └── processed/            # İşlenmiş veriler için ayrılmış alan (Git'te hariç)
├── notebooks/
│   ├── FATIH_OMER.ipynb      # Veri hazırlama + Random Forest
│   ├── SHIMA_DELAVAR.ipynb   # Mutual Information + Decision Tree
│   ├── MOHAMED_ALHAMID.ipynb # Logistic Regression + Karşılaştırma + Final Test
│   └── archive/              # İsteğe bağlı eski/arşiv notebook alanı
├── src/                      # İleride ortak Python modülleri için ayrılmış alan
├── results/                  # Doğrulama/Test CSV tabloları ve PNG grafikleri
├── models/                   # Kaydedilen nihai model (.joblib) (Git'te hariç)
├── docs/                     # Teknik dokümantasyon (bu dosya)
├── report/                   # Akademik proje raporu
├── presentation/             # Proje sunum dosyaları
├── README.md                 # GitHub proje tanıtımı
├── requirements.txt          # Bağımlı kütüphaneler
└── .gitignore                # Git hariç tutma kuralları
```

### 3.2. Veri ve Makine Öğrenmesi Akış Mimarisi (Data & ML Pipeline Flow)

```text
                   ┌──────────────────────────────┐
                   │   data/raw/ (UNSW-NB15 x5)   │
                   └──────────────┬───────────────┘
                                  │
          ┌───────────────────────┼───────────────────────┐
          ▼                       ▼                       ▼
┌───────────────────┐   ┌───────────────────┐   ┌───────────────────────┐
│ FATIH_OMER.ipynb  │   │SHIMA_DELAVAR.ipynb│   │ MOHAMED_ALHAMID.ipynb │
│ • Veri Temizleme  │   │ • Ortak Temizleme │   │ • Ortak Temizleme     │
│ • Group Split     │   │ • Mutual Info     │   │ • Logistic Regression │
│ • Preprocessing   │   │ • Decision Tree   │   │ • RF + DT CSV Okuma   │
│ • Random Forest   │   │                   │   │ • Model Karşılaştırma │
└─────────┬─────────┘   └─────────┬─────────┘   │ • Final Holdout Test  │
          │                       │             └───────────┬───────────┘
          ▼                       ▼                         │
┌───────────────────────────────────────────────────────────┴───────────┐
│                    results/ (Ortak Çıktı Katmanı)                     │
│ • random_forest_validation_*.csv   • decision_tree_validation_*.csv   │
│ • logistic_regression_validation_*.csv • model_comparison.csv         │
│ • final_holdout_test_results.csv   • *.png (Grafikler & Confusion M.) │
└───────────────────────────────────────────────────────────────────────┘
                                                            │
                                                            ▼
                                          ┌─────────────────────────────┐
                                          │           models/           │
                                          │ selected_final_pipeline     │
                                          │          .joblib            │
                                          └─────────────────────────────┘
```

### Mimari İlkeler
- **Sorumlulukların Ayrılması (Separation of Concerns):** Her ekip üyesi, aynı grup duyarlı bölme stratejisi (`GroupShuffleSplit`, `random_state=42` ve `43`) üzerinde kendi modelini bağımsız olarak eğitir ve standart formatta `results/` klasörüne aktarır.
- **Merkezi Entegrasyon (Aggregation Layer):** `MOHAMED_ALHAMID.ipynb`, `results/` klasöründeki tüm ekip çıktılarını okuyarak modelleri `Average Precision` metriğine göre karşılaştırır, seçilen en iyi modeli yalnızca bir kez nihai test setinde değerlendirir ve `models/` klasörüne kaydeder.

---

## 4. Doğru Çalıştırma Sırası

1. **`notebooks/FATIH_OMER.ipynb`** → `Run All` (Random Forest sonuçlarını `results/` içine kaydeder).
2. **`notebooks/SHIMA_DELAVAR.ipynb`** → `Run All` (Mutual Information grafiği ve Decision Tree sonuçlarını `results/` içine kaydeder).
3. **`notebooks/MOHAMED_ALHAMID.ipynb`** → `Run All` (Tüm ekip sonuçlarını birleştirir, karşılaştırır, nihai test sonuçlarını `results/` ve final modelini `models/` içine kaydeder).

> **Not:** Veri seti yaklaşık 2.5 milyon satır içerdiği için bir notebook tamamlandığında kaydedip (`Ctrl + S`) kapatmak veya çekirdeği yeniden başlatmak (`Restart Kernel`) RAM kullanımını dengede tutar.

---

## 5. GitHub Paylaşım Özeti

| GitHub'a Yüklenenler | GitHub'a Yüklenmeyenler (`.gitignore`) |
|---|---|
| `notebooks/*.ipynb` | `data/raw/*.csv` (~559 MB) |
| `results/*.csv` ve `results/*.png` | `data/processed/*` |
| `docs/`, `README.md`, `requirements.txt`, `.gitignore` | `models/*.joblib`, `*.pkl` |
| `report/`, `presentation/`, `.gitkeep` dosyaları | `.ipynb_checkpoints/`, `__pycache__/`, `.venv/` |
