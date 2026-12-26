"""Shared data cleaning, exact deduplication, and leakage-free feature/target separation.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Sections 4-6
(`cp000009`, `cp000011`, `cp000013`).
"""

import pandas as pd

from .config import EXCLUDED_FEATURES, TARGET_COLUMN


def clean_dataset(df_all):
    """Create a clean copy, normalize column names, and fix mixed numeric data types."""
    df_clean = df_all.copy()

    # 1. Normalize column names
    df_clean.columns = (
        df_clean.columns
        .str.strip()
        .str.replace(" ", "_")
    )

    # 2. Correct sport and dsport columns (handle '-' and hexadecimal '0x...' values)
    for col in ["sport", "dsport"]:
        values = (
            df_clean[col]
            .astype("string")
            .str.strip()
            .replace("-", pd.NA)
        )
        hex_mask = values.str.startswith("0x", na=False)
        values.loc[hex_mask] = values.loc[hex_mask].apply(
            lambda x: str(int(x, 16))
        )
        df_clean[col] = pd.to_numeric(values, errors="coerce")

    # 3. Correct ct_ftp_cmd column
    df_clean["ct_ftp_cmd"] = (
        df_clean["ct_ftp_cmd"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )
    df_clean["ct_ftp_cmd"] = pd.to_numeric(
        df_clean["ct_ftp_cmd"],
        errors="coerce",
    )

    return df_clean


def remove_exact_duplicates(df_clean):
    """Drop exact duplicate rows and return the deduplicated DataFrame and audit counts."""
    rows_before = int(len(df_clean))
    df_dedup = df_clean.drop_duplicates()
    rows_after = int(len(df_dedup))
    remaining_duplicates = int(df_dedup.duplicated().sum())
    assert remaining_duplicates == 0, "Exact duplicates remain after deduplication!"

    dedup_audit = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duplicates_removed": rows_before - rows_after,
        "remaining_duplicates": remaining_duplicates,
    }
    return df_dedup, dedup_audit


def separate_features_and_target(
    df_clean,
    excluded_features=None,
    target_column=TARGET_COLUMN,
):
    """Exclude leakage-prone columns, separate X and y, and identify feature types."""
    if excluded_features is None:
        excluded_features = EXCLUDED_FEATURES

    selected_features = [
        col for col in df_clean.columns
        if col not in list(excluded_features) + [target_column]
    ]

    X = df_clean[selected_features]
    y = df_clean[target_column]

    numerical_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()

    return X, y, selected_features, numerical_features, categorical_features


__all__ = [
    "clean_dataset",
    "remove_exact_duplicates",
    "separate_features_and_target",
]
