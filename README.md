# UNSW-NB15 Cyber Attack Detection

A university machine learning project for binary cyber attack detection on the **UNSW-NB15** network intrusion dataset, using group-aware train/validation/test splitting and leak-free scikit-learn preprocessing pipelines.

## Team Members & Responsibilities

| Member | Notebook | Responsibilities |
|---|---|---|
| **FATIH ÖMER** | `notebooks/FATIH_OMER.ipynb` | Data loading & merging, boundary duplicate verification, data quality & cleaning, feature inventory & leakage assessment, group-aware splitting, preprocessing pipeline, and Random Forest training & validation export. |
| **SHIMA DELAVAR** | `notebooks/SHIMA_DELAVAR.ipynb` | Exploratory data analysis, mutual information feature analysis, Decision Tree training & validation export. |
| **MOHAMED ALHAMID** | `notebooks/MOHAMED_ALHAMID.ipynb` | Logistic Regression baseline & candidate training, team model validation comparison, final model selection, holdout test evaluation, plots, and final pipeline export. |

## Project Structure

```text
Cyber-Attack-Detection/
├── data/
│   ├── raw/                  # Original UNSW-NB15 CSV files (ignored by Git)
│   └── processed/            # Cleaned/processed datasets (ignored by Git)
├── notebooks/
│   ├── FATIH_OMER.ipynb      # Working notebook (FATIH ÖMER)
│   ├── SHIMA_DELAVAR.ipynb   # Working notebook (SHIMA DELAVAR)
│   ├── MOHAMED_ALHAMID.ipynb # Working notebook (MOHAMED ALHAMID)
│   └── archive/              # Optional legacy/archived notebooks
├── src/                      # Optional shared Python modules
├── results/                  # Validation/test metric CSVs and evaluation plots
├── models/                   # Saved trained model pipelines (.joblib, ignored by Git)
├── docs/                     # Project documentation and notes
├── report/                   # Final academic report
├── presentation/             # Project presentation slides
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup & Local Execution (VS Code + Jupyter)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place the UNSW-NB15 dataset files** inside `data/raw/`:
   - `UNSW-NB15_1.csv`
   - `UNSW-NB15_2.csv`
   - `UNSW-NB15_3.csv`
   - `UNSW-NB15_4.csv`
   - `NUSW-NB15_features.csv`

3. **Run the notebooks in order** (select your Python kernel in VS Code):
   1. `notebooks/FATIH_OMER.ipynb` — exports Random Forest validation results to `results/`.
   2. `notebooks/SHIMA_DELAVAR.ipynb` — exports Decision Tree validation results to `results/`.
   3. `notebooks/MOHAMED_ALHAMID.ipynb` — loads team results from `results/`, compares models, evaluates on the holdout test set, saves figures to `results/`, and saves the final model pipeline to `models/`.
