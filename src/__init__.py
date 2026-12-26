"""Shared modular pipeline package for UNSW-NB15 Cyber Attack Detection.

Re-exports the verified shared constants, data preparation utilities, preprocessing,
feature selectors, model factory, classification metrics, and 3-fold CV runner
migrated from `notebooks/COMMON_PIPELINE.ipynb`.
"""

from .config import (
    CV_SEED,
    EXCLUDED_FEATURES,
    FEATURES_FILENAME,
    MODEL_SEED,
    N_CV_SPLITS,
    OUTER_SEED,
    PROJECT_ROOT,
    RAW_DATA_FILENAMES,
    TARGET_COLUMN,
    TEST_SIZE,
    resolve_project_paths,
)
from .cv_pipeline import aggregate_cv_results, run_cv_experiment
from .data_cleaning import (
    clean_dataset,
    remove_exact_duplicates,
    separate_features_and_target,
)
from .data_loading import load_raw_dataset
from .data_split import (
    compute_group_hashes,
    create_inner_cv_folds,
    create_outer_train_test_split,
    optimize_split_dtypes,
    prepare_shared_splits,
    verify_cv_folds,
)
from .evaluation import (
    CLASS_LABELS,
    POSITIVE_CLASS,
    SCALAR_METRIC_NAMES,
    compute_classification_metrics,
    extract_positive_proba,
)
from .feature_selection import (
    IdentityFeatureSelector,
    StratifiedSubsampleSelector,
    build_feature_selector,
    extract_selected_feature_names,
)
from .models import (
    DEFAULT_MODEL_NAMES,
    MODEL_REGISTRY,
    build_model,
    get_model_factories,
)
from .preprocessing import build_preprocessor

__all__ = [
    # config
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
    # data_loading
    "load_raw_dataset",
    # data_cleaning
    "clean_dataset",
    "remove_exact_duplicates",
    "separate_features_and_target",
    # data_split
    "create_outer_train_test_split",
    "optimize_split_dtypes",
    "compute_group_hashes",
    "create_inner_cv_folds",
    "verify_cv_folds",
    "prepare_shared_splits",
    # preprocessing
    "build_preprocessor",
    # feature_selection
    "IdentityFeatureSelector",
    "StratifiedSubsampleSelector",
    "build_feature_selector",
    "extract_selected_feature_names",
    # models
    "MODEL_REGISTRY",
    "DEFAULT_MODEL_NAMES",
    "build_model",
    "get_model_factories",
    # evaluation
    "POSITIVE_CLASS",
    "CLASS_LABELS",
    "SCALAR_METRIC_NAMES",
    "extract_positive_proba",
    "compute_classification_metrics",
    # cv_pipeline
    "aggregate_cv_results",
    "run_cv_experiment",
]
