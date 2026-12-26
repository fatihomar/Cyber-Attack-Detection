"""Shared project configuration, deterministic seeds, and path resolution.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Section 1 (`cp000003`).
"""

import os
from pathlib import Path

# Fixed random seeds preserved from the verified project workflow
OUTER_SEED = 42
CV_SEED = 43
MODEL_SEED = 42

# Splitting and cross-validation configuration
TEST_SIZE = 0.20
N_CV_SPLITS = 3

# Leakage-prone identifier/timestamp/target-derived columns and target label
EXCLUDED_FEATURES = [
    "srcip",
    "dstip",
    "Stime",
    "Ltime",
    "attack_cat",
]
TARGET_COLUMN = "Label"

# Raw UNSW-NB15 file list
RAW_DATA_FILENAMES = [f"UNSW-NB15_{i}.csv" for i in range(1, 5)]
FEATURES_FILENAME = "NUSW-NB15_features.csv"

# Repository root inferred from this module's location (<repo>/src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_project_paths():
    """Auto-detect Google Colab vs. local project directory paths."""
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        folder_path = "/content/drive/MyDrive/UNSW-NB15"
        results_dir = "/content/drive/MyDrive/UNSW-NB15/Trained_Models"
        models_dir = "/content/drive/MyDrive/UNSW-NB15/Trained_Models"
    except ImportError:
        if os.path.isdir(os.path.join("..", "data")):
            folder_path = os.path.join("..", "data", "raw")
            results_dir = os.path.join("..", "results")
            models_dir = os.path.join("..", "models")
        else:
            folder_path = str(PROJECT_ROOT / "data" / "raw")
            results_dir = str(PROJECT_ROOT / "results")
            models_dir = str(PROJECT_ROOT / "models")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    return {
        "folder_path": folder_path,
        "results_dir": results_dir,
        "models_dir": models_dir,
    }


__all__ = [
    "OUTER_SEED",
    "CV_SEED",
    "MODEL_SEED",
    "TEST_SIZE",
    "N_CV_SPLITS",
    "EXCLUDED_FEATURES",
    "TARGET_COLUMN",
    "RAW_DATA_FILENAMES",
    "FEATURES_FILENAME",
    "PROJECT_ROOT",
    "resolve_project_paths",
]
