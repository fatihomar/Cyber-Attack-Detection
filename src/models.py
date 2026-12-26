"""Shared Model Registry and unfitted estimator factory for the 5 approved models.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Section 11
(`cp000073`–`cp000077`).
"""

from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .config import MODEL_SEED

# Registry of the 5 approved models (1 Dummy + 2 Basic + 2 Ensemble).
# Stores estimator classes and default parameter dicts (never pre-fitted instances)
# so every factory call creates a brand-new, independent estimator.
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "dummy": {
        "display_name": "Dummy Classifier",
        "category": "dummy",
        "estimator_class": DummyClassifier,
        "default_params": {
            "strategy": "most_frequent",
        },
        "requires_preprocessing": False,
        "requires_feature_selection": False,
        "sparse_csr_compatible": True,
    },
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "category": "basic",
        "estimator_class": LogisticRegression,
        "default_params": {
            "solver": "lbfgs",
            "max_iter": 500,
            "tol": 1e-3,
            "class_weight": "balanced",
            "verbose": 0,
        },
        "requires_preprocessing": True,
        "requires_feature_selection": True,
        "sparse_csr_compatible": True,
    },
    "decision_tree": {
        "display_name": "Decision Tree",
        "category": "basic",
        "estimator_class": DecisionTreeClassifier,
        "default_params": {
            "class_weight": "balanced",
            "max_depth": 30,
        },
        "requires_preprocessing": True,
        "requires_feature_selection": True,
        "sparse_csr_compatible": True,
    },
    "random_forest": {
        "display_name": "Random Forest",
        "category": "ensemble",
        "estimator_class": RandomForestClassifier,
        "default_params": {
            "n_estimators": 40,
            "max_depth": 20,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "n_jobs": 1,
            "verbose": 0,
        },
        "requires_preprocessing": True,
        "requires_feature_selection": True,
        "sparse_csr_compatible": True,
    },
    "extra_trees": {
        "display_name": "Extra Trees",
        "category": "ensemble",
        "estimator_class": ExtraTreesClassifier,
        "default_params": {
            "n_estimators": 40,
            "max_depth": 20,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "n_jobs": 1,
            "verbose": 0,
        },
        "requires_preprocessing": True,
        "requires_feature_selection": True,
        "sparse_csr_compatible": True,
    },
}

DEFAULT_MODEL_NAMES: Tuple[str, ...] = tuple(MODEL_REGISTRY.keys())


def build_model(
    model_name: str,
    random_state: int = MODEL_SEED,
    **overrides: Any,
) -> BaseEstimator:
    """Instantiate a fresh, unfitted estimator from MODEL_REGISTRY.

    Parameters
    ----------
    model_name : str
        Registered model key ('dummy', 'logistic_regression', 'decision_tree',
        'random_forest', or 'extra_trees').
    random_state : int, default=MODEL_SEED
        Random seed passed to the estimator.
    **overrides : Any
        Optional estimator keyword arguments overriding default_params.

    Returns
    -------
    BaseEstimator
        A newly constructed, unfitted scikit-learn estimator instance.
    """
    if not isinstance(model_name, str):
        raise TypeError(f"model_name must be a str, got {type(model_name).__name__}.")

    key = model_name.strip().lower()
    if key not in MODEL_REGISTRY:
        supported = ", ".join(repr(k) for k in DEFAULT_MODEL_NAMES)
        raise ValueError(
            f"Unsupported model_name: {model_name!r}. Expected one of: {supported}."
        )

    spec = MODEL_REGISTRY[key]
    params: Dict[str, Any] = dict(spec["default_params"])
    params["random_state"] = random_state
    if overrides:
        params.update(overrides)

    return spec["estimator_class"](**params)


def get_model_factories(
    model_names: Optional[Sequence[str]] = None,
    random_state: int = MODEL_SEED,
    overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Callable[[], BaseEstimator]]:
    """Return {model_name: zero-arg factory} callables for CV loops.

    Calling any returned factory produces a fresh, independent, unfitted
    estimator via `build_model(...)`, without attaching a preprocessing or
    feature-selection pipeline.
    """
    raw_names = DEFAULT_MODEL_NAMES if model_names is None else model_names
    if isinstance(raw_names, str):
        raise TypeError(
            "model_names must be a sequence of model names (e.g. ['dummy']), not a single str."
        )
    if not raw_names:
        raise ValueError("model_names must contain at least one registered model name.")

    selected_keys = []
    for name in raw_names:
        if not isinstance(name, str):
            raise TypeError(f"Each model name must be a str, got {type(name).__name__}.")
        key = name.strip().lower()
        if key not in MODEL_REGISTRY:
            supported = ", ".join(repr(k) for k in DEFAULT_MODEL_NAMES)
            raise ValueError(
                f"Unsupported model_name: {name!r}. Expected one of: {supported}."
            )
        if key in selected_keys:
            raise ValueError(f"Duplicate model_name in model_names: {key!r}.")
        selected_keys.append(key)

    normalized_overrides: Dict[str, Dict[str, Any]] = {}
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping of {model_name: param_dict}.")
        for name, param_map in overrides.items():
            if not isinstance(name, str):
                raise TypeError(
                    f"Override keys must be str, got {type(name).__name__}."
                )
            key = name.strip().lower()
            if key not in selected_keys:
                raise ValueError(
                    f"Override key {name!r} is not in selected model_names {selected_keys}."
                )
            if not isinstance(param_map, Mapping):
                raise TypeError(
                    f"Overrides for {key!r} must be a mapping, got {type(param_map).__name__}."
                )
            normalized_overrides[key] = dict(param_map)

    factories: Dict[str, Callable[[], BaseEstimator]] = {}
    for key in selected_keys:
        model_kwargs = dict(normalized_overrides.get(key, {}))
        model_seed = model_kwargs.pop("random_state", random_state)
        factories[key] = partial(
            build_model,
            key,
            random_state=model_seed,
            **model_kwargs,
        )
    return factories


__all__ = [
    "MODEL_REGISTRY",
    "DEFAULT_MODEL_NAMES",
    "build_model",
    "get_model_factories",
]
