"""Fold-safe feature selection transformers and factory (`tree`, `mutual_info`, `l1`, `none`).

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Section 10 (`cp000041`).
"""

from functools import partial
import gc
from typing import Any, List, Optional

import numpy as np
from scipy import sparse
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .config import MODEL_SEED


class IdentityFeatureSelector(BaseEstimator, TransformerMixin):
    """Pass-through feature selector for method='none' keeping all columns intact."""

    def __init__(self) -> None:
        pass

    def fit(self, X: Any, y: Optional[Any] = None) -> "IdentityFeatureSelector":
        """Record input feature count and mark all features as selected."""
        if len(X.shape) != 2:
            raise ValueError(f"Expected 2D input array, got shape {X.shape}.")
        self.n_features_in_: int = int(X.shape[1])
        self.support_mask_: np.ndarray = np.ones(self.n_features_in_, dtype=bool)
        return self

    def transform(self, X: Any) -> Any:
        """Return X unchanged while validating feature dimensionality."""
        check_is_fitted(self, ["n_features_in_", "support_mask_"])
        if int(X.shape[1]) != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features in transform, got {X.shape[1]}."
            )
        return X

    def get_support(self, indices: bool = False) -> np.ndarray:
        """Return boolean support mask or integer indices of selected features."""
        check_is_fitted(self, ["support_mask_"])
        if indices:
            return np.flatnonzero(self.support_mask_)
        return self.support_mask_.copy()

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        """Return output feature names matching the retained columns."""
        check_is_fitted(self, ["n_features_in_", "support_mask_"])
        if input_features is None:
            names = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        else:
            names = np.asarray(input_features, dtype=object)
            if len(names) != self.n_features_in_:
                raise ValueError(
                    f"input_features length ({len(names)}) does not match "
                    f"n_features_in_ ({self.n_features_in_})."
                )
        return names[self.support_mask_]


class StratifiedSubsampleSelector(BaseEstimator, TransformerMixin):
    """Fold-safe wrapper that fits a cloned selector on an internal stratified training subsample.

    Subsampling happens strictly inside `fit(X, y)` using only the provided training fold
    so validation/test rows are never touched. `transform(X)` slices columns directly,
    preserving sparse matrix format and dtype without densifying full datasets.
    """

    def __init__(
        self,
        selector: Any,
        max_samples: Optional[int] = 50_000,
        random_state: int = MODEL_SEED,
        densify_for_fit: bool = False,
    ) -> None:
        self.selector = selector
        self.max_samples = max_samples
        self.random_state = random_state
        self.densify_for_fit = densify_for_fit

    def fit(self, X: Any, y: Any) -> "StratifiedSubsampleSelector":
        """Fit a fresh clone of `selector` on X (or a stratified subsample of X) and save the support mask."""
        if y is None:
            raise ValueError("StratifiedSubsampleSelector.fit requires target y.")
        if len(X.shape) != 2:
            raise ValueError(f"Expected 2D input array, got shape {X.shape}.")

        n_rows, n_cols = int(X.shape[0]), int(X.shape[1])
        y_arr = np.asarray(y)
        if len(y_arr) != n_rows:
            raise ValueError(f"X rows ({n_rows}) and y length ({len(y_arr)}) do not match.")

        # Reset fitted attributes cleanly on every fit call
        self.n_features_in_: int = n_cols

        if self.max_samples is not None and n_rows > self.max_samples:
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                train_size=self.max_samples,
                random_state=self.random_state,
            )
            sub_idx, _ = next(splitter.split(np.zeros(n_rows, dtype=np.int8), y_arr))
            X_sub = X.iloc[sub_idx] if hasattr(X, "iloc") else X[sub_idx]
            y_sub = y_arr[sub_idx]
        else:
            X_sub = X
            y_sub = y_arr

        self.fit_sample_size_: int = int(X_sub.shape[0])

        if self.densify_for_fit:
            if sparse.issparse(X_sub):
                X_fit = X_sub.toarray().astype(np.float32, copy=False)
            else:
                X_fit = np.asarray(X_sub, dtype=np.float32)
        else:
            X_fit = X_sub

        fitted_selector = clone(self.selector)
        fitted_selector.fit(X_fit, y_sub)

        mask = np.asarray(fitted_selector.get_support(), dtype=bool)
        if mask.shape != (self.n_features_in_,):
            raise ValueError(
                f"Selector produced mask of shape {mask.shape}, expected ({self.n_features_in_},)."
            )
        if int(mask.sum()) < 1:
            raise ValueError(
                "Feature selector selected 0 features. Check selector threshold or hyperparameters."
            )

        self.selector_ = fitted_selector
        self.support_mask_: np.ndarray = mask

        del X_fit, X_sub, y_sub, y_arr
        gc.collect()
        return self

    def transform(self, X: Any) -> Any:
        """Slice selected columns while preserving sparse matrix format and dtype."""
        check_is_fitted(self, ["n_features_in_", "support_mask_", "selector_"])
        if int(X.shape[1]) != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features in transform, got {X.shape[1]}."
            )
        if sparse.issparse(X):
            X_csr = X if sparse.isspmatrix_csr(X) else X.tocsr()
            return X_csr[:, self.support_mask_]
        if hasattr(X, "iloc"):
            return X.iloc[:, self.support_mask_]
        return X[:, self.support_mask_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        """Return boolean support mask or integer indices of selected features."""
        check_is_fitted(self, ["support_mask_"])
        if indices:
            return np.flatnonzero(self.support_mask_)
        return self.support_mask_.copy()

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        """Return output feature names filtered by the learned support mask."""
        check_is_fitted(self, ["n_features_in_", "support_mask_"])
        if input_features is None:
            names = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        else:
            names = np.asarray(input_features, dtype=object)
            if len(names) != self.n_features_in_:
                raise ValueError(
                    f"input_features length ({len(names)}) does not match "
                    f"n_features_in_ ({self.n_features_in_})."
                )
        return names[self.support_mask_]


def _mi_score_func(
    X: Any,
    y: Any,
    n_continuous: int = 40,
    random_state: int = MODEL_SEED,
) -> np.ndarray:
    """Compute Mutual Information scores with an explicit continuous vs. one-hot discrete mask.

    Assumes `build_preprocessor()` column order: first `n_continuous` columns are scaled
    numerical features (`discrete_features=False`), and remaining columns are one-hot
    encoded categorical indicators (`discrete_features=True`). Verify ordering via
    `preprocessor.get_feature_names_out()` when validating the pipeline.
    """
    if sparse.issparse(X):
        X_arr = X.toarray().astype(np.float32, copy=False)
    else:
        X_arr = np.asarray(X, dtype=np.float32)

    y_arr = np.asarray(y)
    n_cols = int(X_arr.shape[1])
    if n_continuous < 0 or n_continuous > n_cols:
        raise ValueError(
            f"Invalid n_continuous={n_continuous} for input with {n_cols} columns."
        )

    discrete_mask = np.zeros(n_cols, dtype=bool)
    discrete_mask[n_continuous:] = True
    if len(discrete_mask) != n_cols:
        raise ValueError("discrete_mask length mismatch.")

    return mutual_info_classif(
        X_arr,
        y_arr,
        discrete_features=discrete_mask,
        random_state=random_state,
    )


def build_feature_selector(
    method: str,
    n_numerical: int = 40,
    k_best: int = 30,
    max_samples: Optional[int] = None,
    random_state: int = MODEL_SEED,
) -> BaseEstimator:
    """Build a fold-safe feature selector for the specified team method.

    Supported methods:
        - 'tree'        : FATİH — SelectFromModel(ExtraTreesClassifier, threshold='mean')
        - 'mutual_info' : SHIMA — SelectKBest(mutual_info_classif via _mi_score_func)
        - 'l1'          : MOHAMED — SelectFromModel(LogisticRegression penalty='l1')
        - 'none'        : IdentityFeatureSelector (pass-through reference)
    """
    if not isinstance(method, str):
        raise ValueError(
            f"Unsupported feature selection method: {method!r}. "
            "Expected one of: 'tree', 'mutual_info', 'l1', 'none'."
        )

    method_key = method.strip().lower()

    if method_key == "tree":
        effective_max = 50_000 if max_samples is None else max_samples
        base_selector = SelectFromModel(
            estimator=ExtraTreesClassifier(
                n_estimators=40,
                max_depth=16,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
            threshold="mean",
        )
        return StratifiedSubsampleSelector(
            selector=base_selector,
            max_samples=effective_max,
            random_state=random_state,
            densify_for_fit=False,
        )

    if method_key == "mutual_info":
        effective_max = 20_000 if max_samples is None else max_samples
        score_fn = partial(
            _mi_score_func,
            n_continuous=n_numerical,
            random_state=random_state,
        )
        base_selector = SelectKBest(score_func=score_fn, k=k_best)
        return StratifiedSubsampleSelector(
            selector=base_selector,
            max_samples=effective_max,
            random_state=random_state,
            densify_for_fit=True,
        )

    if method_key == "l1":
        effective_max = 50_000 if max_samples is None else max_samples
        sklearn_ver = tuple(
            int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit()
        )
        l1_kwargs = {
            "solver": "liblinear",
            "C": 0.1,
            "class_weight": "balanced",
            "max_iter": 300,
            "random_state": random_state,
        }
        if sklearn_ver >= (1, 8):
            l1_kwargs["l1_ratio"] = 1
        else:
            l1_kwargs["penalty"] = "l1"
        base_selector = SelectFromModel(
            estimator=LogisticRegression(**l1_kwargs),
            threshold=1e-5,
        )
        return StratifiedSubsampleSelector(
            selector=base_selector,
            max_samples=effective_max,
            random_state=random_state,
            densify_for_fit=False,
        )

    if method_key == "none":
        return IdentityFeatureSelector()

    raise ValueError(
        f"Unsupported feature selection method: {method!r}. "
        "Expected one of: 'tree', 'mutual_info', 'l1', 'none'."
    )


def extract_selected_feature_names(fitted_pipeline: Pipeline) -> List[str]:
    """Extract selected transformed feature names in order from a fitted Pipeline.

    Expects `fitted_pipeline` to contain named steps 'preprocessor' and 'selector'
    (supports 'tree', 'mutual_info', 'l1', and 'none').
    """
    if "preprocessor" not in fitted_pipeline.named_steps:
        raise KeyError("fitted_pipeline must contain a 'preprocessor' step.")
    if "selector" not in fitted_pipeline.named_steps:
        raise KeyError("fitted_pipeline must contain a 'selector' step.")

    all_names = np.asarray(
        fitted_pipeline.named_steps["preprocessor"].get_feature_names_out(),
        dtype=object,
    )
    support_mask = np.asarray(
        fitted_pipeline.named_steps["selector"].get_support(),
        dtype=bool,
    )
    if support_mask.shape != (len(all_names),):
        raise ValueError(
            f"Support mask shape {support_mask.shape} does not match "
            f"preprocessor feature count ({len(all_names)},)."
        )
    return [str(name) for name in all_names[support_mask]]


__all__ = [
    "IdentityFeatureSelector",
    "StratifiedSubsampleSelector",
    "_mi_score_func",
    "build_feature_selector",
    "extract_selected_feature_names",
]
