"""Leak-free 3-fold StratifiedGroupKFold cross-validation experiment runner.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Section 13
(`cp000084`–`cp000087`).
"""

import gc
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from .config import MODEL_SEED
from .data_split import create_inner_cv_folds, verify_cv_folds
from .evaluation import (
    POSITIVE_CLASS,
    SCALAR_METRIC_NAMES,
    compute_classification_metrics,
    extract_positive_proba,
)
from .feature_selection import build_feature_selector, extract_selected_feature_names
from .models import DEFAULT_MODEL_NAMES, MODEL_REGISTRY, build_model
from .preprocessing import build_preprocessor


def _run_single_fold(
    fold_num: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    model_key: str,
    fs_method: str,
    X_train: pd.DataFrame,
    y_train: Any,
    numerical_features: Sequence[str],
    categorical_features: Sequence[str],
    model_overrides: Optional[Mapping[str, Any]] = None,
    fs_kwargs: Optional[Mapping[str, Any]] = None,
    random_state: int = MODEL_SEED,
) -> Dict[str, Any]:
    """Fit and evaluate one CV fold with fresh, leak-free components and memory cleanup."""
    spec = MODEL_REGISTRY[model_key]
    needs_pipeline = bool(
        spec["requires_preprocessing"] or spec["requires_feature_selection"]
    )

    clf_kwargs = dict(model_overrides) if model_overrides else {}
    clf_seed = clf_kwargs.pop("random_state", random_state)
    clf_fresh = build_model(model_key, random_state=clf_seed, **clf_kwargs)

    pipeline = clf = X_fit_fold = X_val_fold = None
    y_fit_fold = y_val_fold = X_val_sel = y_pred = y_proba = None
    fit_zeros = val_zeros = None
    fold_converged = True

    try:
        y_fit_fold = y_train.iloc[tr_idx] if hasattr(y_train, "iloc") else y_train[tr_idx]
        y_val_fold = y_train.iloc[val_idx] if hasattr(y_train, "iloc") else y_train[val_idx]

        if not needs_pipeline:
            effective_fs_method = "bypassed"
            fit_zeros = np.zeros((len(y_fit_fold), 1), dtype=np.int8)
            val_zeros = np.zeros((len(y_val_fold), 1), dtype=np.int8)
            clf = clf_fresh

            fit_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(fit_zeros, y_fit_fold)
            fit_time_sec = float(time.perf_counter() - fit_start)
            fold_converged = not any(
                issubclass(w.category, ConvergenceWarning) for w in caught
            )

            selected_features: List[str] = []
            selected_count = 0

            eval_start = time.perf_counter()
            y_pred = clf.predict(val_zeros)
            y_proba = extract_positive_proba(clf, val_zeros, pos_label=POSITIVE_CLASS)
            metrics = compute_classification_metrics(
                y_val_fold, y_pred, y_proba, pos_label=POSITIVE_CLASS
            )
            eval_time_sec = float(time.perf_counter() - eval_start)
        else:
            effective_fs_method = fs_method
            X_fit_fold = X_train.iloc[tr_idx] if hasattr(X_train, "iloc") else X_train[tr_idx]
            X_val_fold = X_train.iloc[val_idx] if hasattr(X_train, "iloc") else X_train[val_idx]

            selector_kwargs = dict(fs_kwargs) if fs_kwargs else {}
            provided_n_num = selector_kwargs.pop("n_numerical", None)
            if provided_n_num is not None and int(provided_n_num) != len(numerical_features):
                raise ValueError(
                    f"fs_kwargs['n_numerical']={provided_n_num} does not match "
                    f"len(numerical_features)={len(numerical_features)}."
                )
            selector_seed = selector_kwargs.pop("random_state", random_state)

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numerical_features, categorical_features)),
                    (
                        "selector",
                        build_feature_selector(
                            method=fs_method,
                            n_numerical=len(numerical_features),
                            random_state=selector_seed,
                            **selector_kwargs,
                        ),
                    ),
                    ("classifier", clf_fresh),
                ]
            )

            fit_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipeline.fit(X_fit_fold, y_fit_fold)
            fit_time_sec = float(time.perf_counter() - fit_start)
            fold_converged = not any(
                issubclass(w.category, ConvergenceWarning) for w in caught
            )

            selected_features = extract_selected_feature_names(pipeline)
            selected_count = len(selected_features)

            eval_start = time.perf_counter()
            X_val_sel = pipeline[:-1].transform(X_val_fold)
            clf = pipeline.named_steps["classifier"]
            y_pred = clf.predict(X_val_sel)
            y_proba = extract_positive_proba(clf, X_val_sel, pos_label=POSITIVE_CLASS)
            metrics = compute_classification_metrics(
                y_val_fold, y_pred, y_proba, pos_label=POSITIVE_CLASS
            )
            eval_time_sec = float(time.perf_counter() - eval_start)

        cm = metrics.pop("Confusion Matrix")
        return {
            "Model": spec["display_name"],
            "Model Key": model_key,
            "Category": spec["category"],
            "FS Method": effective_fs_method,
            "Fold": int(fold_num),
            **metrics,
            "Selected Features Count": int(selected_count),
            "Fit Time (sec)": fit_time_sec,
            "Eval Time (sec)": eval_time_sec,
            "Converged": bool(fold_converged),
            "Confusion Matrix": cm,
            "Selected Features": selected_features,
        }
    finally:
        del pipeline, clf, clf_fresh, X_fit_fold, X_val_fold
        del y_fit_fold, y_val_fold, X_val_sel, y_pred, y_proba
        del fit_zeros, val_zeros
        gc.collect()


def aggregate_cv_results(fold_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-fold CV records into Mean ± Std summary, tabular DataFrame, and OOF CM."""
    if not fold_results:
        raise ValueError("fold_results must contain at least one fold record.")

    first = fold_results[0]
    n_folds = len(fold_results)
    summary: Dict[str, Any] = {
        "Model": first["Model"],
        "Model Key": first["Model Key"],
        "Category": first["Category"],
        "FS Method": first["FS Method"],
        "CV Folds": n_folds,
    }

    for metric_name in SCALAR_METRIC_NAMES:
        values = [float(row[metric_name]) for row in fold_results]
        summary[metric_name] = float(np.mean(values))
        summary[f"{metric_name} Std"] = (
            float(np.std(values, ddof=1)) if n_folds > 1 else 0.0
        )

    fit_times = [float(row["Fit Time (sec)"]) for row in fold_results]
    eval_times = [float(row["Eval Time (sec)"]) for row in fold_results]
    feat_counts = [int(row["Selected Features Count"]) for row in fold_results]

    summary["Selected Features Mean"] = float(np.mean(feat_counts))
    summary["Selected Features Per Fold"] = feat_counts
    summary["Fit Time Mean (sec)"] = float(np.mean(fit_times))
    summary["Fit Time Total (sec)"] = float(np.sum(fit_times))
    summary["Eval Time Mean (sec)"] = float(np.mean(eval_times))
    summary["Eval Time Total (sec)"] = float(np.sum(eval_times))
    summary["Converged"] = bool(all(row["Converged"] for row in fold_results))

    total_cm = np.sum([row["Confusion Matrix"] for row in fold_results], axis=0, dtype=np.int64)
    selected_features_per_fold = [list(row["Selected Features"]) for row in fold_results]
    fold_results_df = pd.DataFrame(
        [
            {k: v for k, v in row.items() if k not in ("Confusion Matrix", "Selected Features")}
            for row in fold_results
        ]
    )

    return {
        "summary": summary,
        "fold_results_df": fold_results_df,
        "confusion_matrix": total_cm,
        "selected_features_per_fold": selected_features_per_fold,
    }


def run_cv_experiment(
    model_name: str,
    fs_method: str,
    X_train: pd.DataFrame,
    y_train: Any,
    groups_train: np.ndarray,
    numerical_features: Sequence[str],
    categorical_features: Sequence[str],
    cv_folds: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    model_overrides: Optional[Mapping[str, Any]] = None,
    fs_kwargs: Optional[Mapping[str, Any]] = None,
    random_state: int = MODEL_SEED,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run leak-free 3-fold StratifiedGroupKFold CV for a registered model and FS method."""
    if not isinstance(model_name, str):
        raise TypeError(f"model_name must be a str, got {type(model_name).__name__}.")
    model_key = model_name.strip().lower()
    if model_key not in MODEL_REGISTRY:
        supported = ", ".join(repr(k) for k in DEFAULT_MODEL_NAMES)
        raise ValueError(
            f"Unsupported model_name: {model_name!r}. Expected one of: {supported}."
        )
    spec = MODEL_REGISTRY[model_key]
    needs_pipeline = bool(
        spec["requires_preprocessing"] or spec["requires_feature_selection"]
    )
    if not isinstance(fs_method, str):
        raise TypeError(f"fs_method must be a str, got {type(fs_method).__name__}.")
    fs_key = fs_method.strip().lower()
    if needs_pipeline and fs_key not in {"tree", "mutual_info", "l1", "none"}:
        raise ValueError(
            f"Unsupported fs_method: {fs_method!r}. "
            "Expected one of: 'tree', 'mutual_info', 'l1', 'none'."
        )

    if groups_train is None:
        raise ValueError(
            "groups_train is required to verify zero group leakage across CV folds."
        )
    groups_arr = np.asarray(groups_train)
    if groups_arr.ndim != 1:
        raise ValueError(
            f"groups_train must be 1D, got shape {groups_arr.shape}."
        )
    if len(X_train) == 0:
        raise ValueError("X_train must not be empty.")
    if not (len(X_train) == len(y_train) == len(groups_arr)):
        raise ValueError(
            f"Length mismatch: X_train={len(X_train)}, "
            f"y_train={len(y_train)}, groups_train={len(groups_arr)}."
        )

    if cv_folds is None:
        y_for_split = y_train if hasattr(y_train, "iloc") else pd.Series(y_train)
        active_folds, _ = create_inner_cv_folds(X_train, y_for_split, groups_arr)
    else:
        if len(cv_folds) == 0:
            raise ValueError("cv_folds must not be empty.")
        active_folds = cv_folds
    verify_cv_folds(groups_arr, active_folds)

    effective_fs_label = "bypassed" if not needs_pipeline else fs_key
    if verbose:
        print(
            f"\n========== {spec['display_name']} | FS={effective_fs_label} "
            f"({len(active_folds)}-Fold StratifiedGroupKFold CV) =========="
        )

    fold_results: List[Dict[str, Any]] = []
    for fold_num, (tr_idx, val_idx) in enumerate(active_folds, start=1):
        fold_record = _run_single_fold(
            fold_num=fold_num,
            tr_idx=tr_idx,
            val_idx=val_idx,
            model_key=model_key,
            fs_method=fs_key,
            X_train=X_train,
            y_train=y_train,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            model_overrides=model_overrides,
            fs_kwargs=fs_kwargs,
            random_state=random_state,
        )
        fold_results.append(fold_record)

        if verbose:
            print(
                f"  Fold {fold_num}/{len(active_folds)} | "
                f"AP={fold_record['Average Precision']:.4f} | "
                f"F1-macro={fold_record['F1-macro']:.4f} | "
                f"Recall={fold_record['Recall (Attack)']:.4f} | "
                f"Feats={fold_record['Selected Features Count']} | "
                f"Fit={fold_record['Fit Time (sec)']:.2f}s | "
                f"Eval={fold_record['Eval Time (sec)']:.2f}s"
            )

    aggregated = aggregate_cv_results(fold_results)
    summary = aggregated["summary"]

    if verbose:
        print(f"\n--- {spec['display_name']} ({effective_fs_label}) CV Summary (Mean ± Std) ---")
        for metric_name in SCALAR_METRIC_NAMES:
            print(
                f"  {metric_name:20s}: {summary[metric_name]:.4f} ± "
                f"{summary[f'{metric_name} Std']:.4f}"
            )
        print(
            f"  {'Selected Features':20s}: {summary['Selected Features Mean']:.1f} "
            f"(per fold: {summary['Selected Features Per Fold']})"
        )
        print(
            f"  {'Fit Time (sec)':20s}: {summary['Fit Time Mean (sec)']:.2f}s / fold "
            f"(Total: {summary['Fit Time Total (sec)']:.2f}s)"
        )
        print(
            f"  {'Eval Time (sec)':20s}: {summary['Eval Time Mean (sec)']:.2f}s / fold "
            f"(Total: {summary['Eval Time Total (sec)']:.2f}s)"
        )
        print(f"  {'Converged':20s}: {summary['Converged']}")

    return {
        "model_name": model_key,
        "display_name": spec["display_name"],
        "category": spec["category"],
        "fs_method": summary["FS Method"],
        "n_folds": len(fold_results),
        "fold_results": fold_results,
        "fold_results_df": aggregated["fold_results_df"],
        "summary": summary,
        "confusion_matrix": aggregated["confusion_matrix"],
        "selected_features_per_fold": aggregated["selected_features_per_fold"],
    }


__all__ = [
    "_run_single_fold",
    "aggregate_cv_results",
    "run_cv_experiment",
]
