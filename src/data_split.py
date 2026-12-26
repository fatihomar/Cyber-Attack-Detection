"""Deterministic group hashing, outer 80/20 split, and 3-fold StratifiedGroupKFold CV.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Sections 7-8
(`cp000015`, `cp000017`).
"""

import gc
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from .config import CV_SEED, N_CV_SPLITS, OUTER_SEED, TEST_SIZE


def create_outer_train_test_split(
    X,
    y,
    groups_all,
    test_size=TEST_SIZE,
    random_state=OUTER_SEED,
):
    """Create the deterministic 80/20 GroupShuffleSplit and enforce zero group overlap."""
    split_start = time.time()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_index, test_index = next(
        splitter.split(X, y, groups=groups_all)
    )

    X_train = X.iloc[train_index].copy()
    X_test = X.iloc[test_index].copy()
    y_train = y.iloc[train_index].copy()
    y_test = y.iloc[test_index].copy()
    groups_train = groups_all[train_index].copy()
    groups_test = groups_all[test_index].copy()

    train_unique_groups = np.unique(groups_train)
    test_unique_groups = np.unique(groups_test)
    outer_group_overlap = int(
        np.intersect1d(
            train_unique_groups,
            test_unique_groups,
            assume_unique=True,
        ).size
    )
    assert outer_group_overlap == 0, "Group leakage detected!"

    split_audit = {
        "total_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "outer_group_overlap": outer_group_overlap,
        "elapsed_seconds": time.time() - split_start,
    }

    del groups_test, train_unique_groups, test_unique_groups
    gc.collect()

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "groups_train": groups_train,
        "train_index": train_index,
        "test_index": test_index,
        "split_audit": split_audit,
    }


def optimize_split_dtypes(X_train, X_test, numerical_features, categorical_features):
    """Convert numerical columns to float32 and categorical columns to category to reduce RAM."""
    X_train[numerical_features] = X_train[numerical_features].astype(np.float32)
    X_test[numerical_features] = X_test[numerical_features].astype(np.float32)
    for col in categorical_features:
        X_train[col] = X_train[col].astype("category")
        X_test[col] = X_test[col].astype("category")
    gc.collect()
    return X_train, X_test


def compute_group_hashes(X):
    """Create deterministic 64-bit group IDs from identical model-input rows."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)


def create_inner_cv_folds(
    X_train,
    y_train,
    groups_train,
    n_splits=N_CV_SPLITS,
    random_state=CV_SEED,
):
    """Build 3-fold StratifiedGroupKFold partitions and verify zero group overlap per fold."""
    split_start = time.time()
    cv_splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    cv_folds = list(cv_splitter.split(X_train, y_train, groups=groups_train))

    cv_fold_audit = []
    for fold_num, (tr_idx, val_idx) in enumerate(cv_folds, start=1):
        fit_unique_groups = np.unique(groups_train[tr_idx])
        val_unique_groups = np.unique(groups_train[val_idx])
        fold_overlap = int(
            np.intersect1d(
                fit_unique_groups,
                val_unique_groups,
                assume_unique=True,
            ).size
        )
        assert fold_overlap == 0, f"Inner group leakage detected in Fold {fold_num}!"

        cv_fold_audit.append({
            "Fold": fold_num,
            "Fit Rows": int(len(tr_idx)),
            "Validation Rows": int(len(val_idx)),
            "Fit Attack Rate (%)": round(float(y_train.iloc[tr_idx].mean()) * 100, 4),
            "Validation Attack Rate (%)": round(float(y_train.iloc[val_idx].mean()) * 100, 4),
            "Group Overlap": fold_overlap,
        })
        del fit_unique_groups, val_unique_groups

    cv_split_audit = {
        "n_splits": len(cv_folds),
        "folds": cv_fold_audit,
        "elapsed_seconds": time.time() - split_start,
    }
    gc.collect()
    return cv_folds, cv_split_audit


def verify_cv_folds(groups_train, cv_folds):
    """Re-verify that all CV folds have zero group overlap before model training."""
    for fold_num, (tr_idx, val_idx) in enumerate(cv_folds, start=1):
        overlap = int(
            np.intersect1d(
                np.unique(groups_train[tr_idx]),
                np.unique(groups_train[val_idx]),
                assume_unique=True,
            ).size
        )
        assert overlap == 0, f"Group leakage detected in Fold {fold_num}!"
    return True


def prepare_shared_splits(X, y):
    """Run group hashing, outer 80/20 GroupShuffleSplit, and inner 3-fold StratifiedGroupKFold."""
    groups_all = compute_group_hashes(X)
    outer = create_outer_train_test_split(X, y, groups_all)
    del groups_all
    gc.collect()

    cv_folds, cv_split_audit = create_inner_cv_folds(
        outer["X_train"],
        outer["y_train"],
        outer["groups_train"],
    )
    outer["cv_folds"] = cv_folds
    outer["cv_split_audit"] = cv_split_audit
    return outer


__all__ = [
    "create_outer_train_test_split",
    "optimize_split_dtypes",
    "compute_group_hashes",
    "create_inner_cv_folds",
    "verify_cv_folds",
    "prepare_shared_splits",
]
