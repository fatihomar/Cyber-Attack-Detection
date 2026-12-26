"""Raw UNSW-NB15 dataset loading and multi-file integration.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Section 3 (`cp000007`).
"""

import gc
import os

import pandas as pd

from .config import FEATURES_FILENAME, RAW_DATA_FILENAMES


def load_raw_dataset(folder_path):
    """Load and merge the four raw UNSW-NB15 CSV files using official feature names."""
    files = [os.path.join(folder_path, fname) for fname in RAW_DATA_FILENAMES]

    features_df = pd.read_csv(
        os.path.join(folder_path, FEATURES_FILENAME),
        encoding="ISO-8859-1",
    )
    feature_names = features_df.iloc[:, 1].tolist()

    dataframes = []
    for file_path in files:
        df = pd.read_csv(
            file_path,
            header=None,
            engine="python",
        )
        if df.shape[1] != len(feature_names):
            raise ValueError(f"Column mismatch in {file_path}")
        df.columns = feature_names
        dataframes.append(df)

    df_all = pd.concat(dataframes, ignore_index=True)
    del dataframes
    gc.collect()
    return df_all


__all__ = ["load_raw_dataset"]
