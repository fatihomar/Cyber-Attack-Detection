"""Train the CV-selected winner on all of X_train, export it, and evaluate the holdout ONCE.

Run from the repository root:  python -m src.final_evaluation

The winner is read from results/final_comparison/final_selection_decision.json and cannot be
changed here. The script refuses to run when any of its outputs already exists, so the holdout
cannot be re-scored by accident, and it never touches models/selected_final_pipeline.joblib.
"""

import gc
import hashlib
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from .config import MODEL_SEED, PROJECT_ROOT
from .data_cleaning import clean_dataset, remove_exact_duplicates, separate_features_and_target
from .data_loading import load_raw_dataset
from .data_split import optimize_split_dtypes, prepare_shared_splits
from .evaluation import SCALAR_METRIC_NAMES, compute_classification_metrics, extract_positive_proba
from .feature_selection import build_feature_selector, extract_selected_feature_names
from .models import build_model
from .preprocessing import build_preprocessor

CMP_DIR = PROJECT_ROOT / "results" / "final_comparison"
HOLDOUT_DIR = CMP_DIR / "holdout"
DECISION = CMP_DIR / "final_selection_decision.json"


def load_splits():
    """Rebuild the shared deterministic split; attack_cat is kept for error analysis only."""
    df = load_raw_dataset(str(PROJECT_ROOT / "data" / "raw"))
    df = clean_dataset(df)
    df, audit = remove_exact_duplicates(df)
    gc.collect()
    X, y, _, num, cat = separate_features_and_target(df)
    splits = prepare_shared_splits(X, y)
    splits["test_attack_cat"] = df["attack_cat"].iloc[splits["test_index"]].astype("string").str.strip()
    splits["dedup_audit"] = audit
    del df, X, y
    gc.collect()
    splits["X_train"], splits["X_test"] = optimize_split_dtypes(splits["X_train"], splits["X_test"], num, cat)
    return splits, num, cat


def build_winner(winner, num, cat):
    return Pipeline([
        ("preprocessor", build_preprocessor(num, cat)),
        ("selector", build_feature_selector(winner["fs_method"], n_numerical=len(num), random_state=MODEL_SEED)),
        ("classifier", build_model(winner["model_key"], random_state=MODEL_SEED, **winner["model_overrides"])),
    ])


def model_path(winner):
    name = f"final_{winner['fs_method']}_{winner['variant'].lower()}_{winner['model_key']}_pipeline.joblib"
    return PROJECT_ROOT / "models" / name


def main():
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    winner = decision["winner"]
    out_model = model_path(winner)
    existing = [str(p) for p in (out_model, HOLDOUT_DIR) if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: outputs already exist {existing}. The holdout is evaluated once.")

    splits, num, cat = load_splits()
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    print("train", X_train.shape, "test", X_test.shape, "overlap", splits["split_audit"]["outer_group_overlap"], flush=True)

    pipe = build_winner(winner, num, cat)
    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_sec = time.perf_counter() - start
    features = extract_selected_feature_names(pipe)
    joblib.dump(pipe, out_model, compress=3)
    print(f"fitted in {fit_sec:.1f}s, {len(features)} features, saved {out_model.name}", flush=True)

    # ---- the single holdout evaluation ----
    y_pred = pipe.predict(X_test)
    y_proba = extract_positive_proba(pipe, X_test)
    metrics = compute_classification_metrics(y_test, y_pred, y_proba)
    (tn, fp), (fn, tp) = metrics.pop("Confusion Matrix").tolist()

    HOLDOUT_DIR.mkdir(parents=True)
    np.savez_compressed(HOLDOUT_DIR / "final_holdout_predictions.npz", test_index=splits["test_index"],
                        y_true=y_test.to_numpy(np.int8), y_pred=np.asarray(y_pred, np.int8), y_proba=y_proba)
    cv = winner["cv_metrics"]
    pd.DataFrame([{"Metric": m, "CV Mean": cv[m]["mean"], "CV Std": cv[m]["std_ddof1"], "Holdout": metrics[m],
                   "Holdout - CV": metrics[m] - cv[m]["mean"]} for m in SCALAR_METRIC_NAMES]
                 ).to_csv(HOLDOUT_DIR / "final_holdout_metrics.csv", index=False)
    pd.DataFrame([[tn, fp], [fn, tp]], index=["True Normal", "True Attack"],
                 columns=["Predicted Normal", "Predicted Attack"]
                 ).to_csv(HOLDOUT_DIR / "final_holdout_confusion_matrix.csv")

    names = splits["test_attack_cat"].fillna("Normal").replace({"": "Normal", "Backdoors": "Backdoor"})
    err = pd.DataFrame({"Category": names.to_numpy(), "y": y_test.to_numpy(), "wrong": np.asarray(y_pred) != y_test.to_numpy()})
    err = err.groupby("Category").agg(Rows=("y", "size"), Attacks=("y", "sum"), Errors=("wrong", "sum")).reset_index()
    err["Error Rate (%)"] = (100 * err["Errors"] / err["Rows"]).round(4)
    err.sort_values("Errors", ascending=False).to_csv(HOLDOUT_DIR / "final_holdout_errors_by_category.csv", index=False)

    pd.DataFrame({"Feature": features, "Gini Importance": pipe.named_steps["classifier"].feature_importances_}
                 ).sort_values("Gini Importance", ascending=False
                 ).to_csv(HOLDOUT_DIR / "final_model_feature_importance.csv", index=False)

    meta = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout_policy": "Single evaluation after the winner was fixed from CV; result not used for selection.",
        "winner": {k: winner[k] for k in ("feature_selection", "fs_method", "model_key", "variant", "model_overrides")},
        "train_rows": len(X_train), "test_rows": len(X_test),
        "outer_group_overlap": splits["split_audit"]["outer_group_overlap"],
        "test_index_sha256": hashlib.sha256(np.asarray(splits["test_index"], np.int64).tobytes()).hexdigest(),
        "metrics": metrics, "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "fit_time_sec": round(fit_sec, 2), "input_columns": list(X_train.columns), "selected_features": features,
        "model_file": f"models/{out_model.name}",
        "model_sha256": hashlib.sha256(out_model.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    (HOLDOUT_DIR / "final_holdout_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "cm": meta["confusion_matrix"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
