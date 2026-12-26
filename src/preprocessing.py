"""Fold-safe sparse float32 preprocessing pipeline builder.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Section 9 (`cp000019`).
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numerical_features, categorical_features):
    """Build a fresh, fold-safe ColumnTransformer preserving sparse float32 output."""
    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,
        )
    except TypeError:  # compatibility with older scikit-learn versions
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=True,
            dtype=np.float32,
        )

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", encoder),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        sparse_threshold=1.0,
        n_jobs=1,
    )


__all__ = ["build_preprocessor"]
