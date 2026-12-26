"""Final cross-team comparison (No-FS / Tree / MI / L1) built ONLY from saved CV artifacts.

Run from the repository root:  python -m src.final_comparison

No model is trained and neither X_test nor y_test is loaded here. The winner is fixed by a
rule written before the holdout evaluation: highest mean 3-fold CV Average Precision; a tie at
4 decimals is broken by F1-macro, then by the smaller number of selected features.
"""

import json

import pandas as pd

from .config import CV_SEED, MODEL_SEED, N_CV_SPLITS, OUTER_SEED, PROJECT_ROOT
from .evaluation import SCALAR_METRIC_NAMES

RESULTS = PROJECT_ROOT / "results"
OUT_DIR = RESULTS / "final_comparison"
METRICS = list(SCALAR_METRIC_NAMES)
AP = "Average Precision"

# label: (fs key, member, default-model folds, tuned-RF folds, tuning summary)
PATHS = {
    "Tree": ("tree", "FATIH OMER", "fatih/evaluation/fatih_tree_fs_cv_folds.csv",
             "fatih/tuning/rf_tuned_cv_folds.csv", "fatih/tuning/rf_tuning_best_summary.json"),
    "Mutual Information": ("mutual_info", "SHIMA DELAVAR", "shima/evaluation/shima_mi_fs_cv_folds.csv",
                           "shima/overfitting/shima_mi_fs_rf_overfitting_cv_folds.csv",
                           "shima/tuning/shima_mi_fs_rf_tuning_best_summary.json"),
    "L1": ("l1", "MOHAMED ALHAMID", "mohamed/evaluation/mohamed_l1_fs_cv_folds.csv",
           "mohamed/tuning/rf_tuned_cv_folds.csv", "mohamed/tuning/rf_tuning_best_summary.json"),
}
NOFS_CSV = "shima/evaluation/shima_mi_fs_vs_nofs_full_comparison.csv"
SELECTION_RULE = ("Highest mean 3-fold CV Average Precision; ties at 4 decimals broken by "
                  "F1-macro, then by fewer selected features.")


def _aggregate(folds, label, fs_key, member, variant, source):
    if len(folds) != N_CV_SPLITS:
        raise ValueError(f"{source}: expected {N_CV_SPLITS} folds, got {len(folds)}")
    row = {"Feature Selection": label, "FS Key": fs_key, "Member": member,
           "Model": folds["Model"].iloc[0], "Model Key": folds["Model Key"].iloc[0], "Variant": variant}
    for m in METRICS:
        row[m] = float(folds[m].mean())
        row[f"{m} Std"] = float(folds[m].std(ddof=1))
    row["Selected Features Mean"] = float(folds["Selected Features Count"].mean())
    row["AP Min Fold"], row["AP Max Fold"] = float(folds[AP].min()), float(folds[AP].max())
    row["Source"] = f"results/{source}"
    return row


def _tuned_mi_folds(overfit, default_rf):
    """Map Shima's Section 10 validation scores to the shared schema.

    That table stores 7 of the 9 metrics. F1 (Attack) follows from precision and recall, and
    Accuracy from recall, specificity and the fold's attack rate, which is recovered from the
    default RF row of the same fold; both are identities, not estimates.
    """
    sub = overfit[overfit["Variant"] == "Tuned RF (MI-FS)"].set_index("Fold").sort_index()
    ref = default_rf.set_index("Fold").sort_index()
    out = pd.DataFrame({m: sub[f"Val {m}"] for m in METRICS if f"Val {m}" in sub.columns})
    p, r = out["Precision (Attack)"], out["Recall (Attack)"]
    out["F1 (Attack)"] = 2 * p * r / (p + r)
    ref_spec = 2 * ref["Balanced Accuracy"] - ref["Recall (Attack)"]
    rate = (ref["Accuracy"] - ref_spec) / (ref["Recall (Attack)"] - ref_spec)
    out["Accuracy"] = r * rate + (2 * out["Balanced Accuracy"] - r) * (1 - rate)
    out["Selected Features Count"] = ref["Selected Features Count"]  # SelectKBest(k=30) in every fold
    return out.reset_index().assign(**{"Model": "Random Forest", "Model Key": "random_forest"})


def load_all():
    """Return (summary of every model/path, per-fold RF rows)."""
    rows, rf_folds = [], []
    nofs = pd.read_csv(RESULTS / NOFS_CSV)
    for key, sub in nofs.groupby("Model Key", sort=False):
        row = {"Feature Selection": "No-FS", "FS Key": "none", "Member": "Shared reference",
               "Model": sub["Model"].iloc[0], "Model Key": key, "Variant": "Default"}
        for _, r in sub.iterrows():
            row[r["Metric"]], row[f"{r['Metric']} Std"] = float(r["No-FS Mean"]), float(r["No-FS Std"])
        row["Selected Features Mean"] = float(sub["No-FS Features"].iloc[0])
        row["Source"] = f"results/{NOFS_CSV} (COMMON_PIPELINE Stage 5.5/5.6, 4 decimals)"
        rows.append(row)
    for label, (fs_key, member, default_csv, tuned_csv, _) in PATHS.items():
        frame = pd.read_csv(RESULTS / default_csv)
        for _, sub in frame.groupby("Model Key", sort=False):
            rows.append(_aggregate(sub, label, fs_key, member, "Default", default_csv))
        tuned = pd.read_csv(RESULTS / tuned_csv)
        if fs_key == "mutual_info":
            tuned = _tuned_mi_folds(tuned, frame[frame["Model Key"] == "random_forest"])
        tuned = tuned[tuned["Model Key"] == "random_forest"]
        rows.append(_aggregate(tuned, label, fs_key, member, "Tuned", tuned_csv))
        for variant, part in (("Default", frame[frame["Model Key"] == "random_forest"]), ("Tuned", tuned)):
            rf_folds.append(part[["Fold", *METRICS, "Selected Features Count"]].assign(
                **{"Feature Selection": label, "Variant": variant}))
    return pd.DataFrame(rows), pd.concat(rf_folds, ignore_index=True)


def rank(df):
    keyed = df.assign(_ap=df[AP].round(4), _f1=df["F1-macro"].round(4))
    keyed = keyed.sort_values(["_ap", "_f1", "Selected Features Mean"], ascending=[False, False, True])
    out = keyed.drop(columns=["_ap", "_f1"]).reset_index(drop=True)
    out.insert(0, "Rank", range(1, len(out) + 1))
    return out


def plot(rf, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    colors = {"Default": "#257de0", "Tuned": "#f47230"}
    order = ["No-FS", "Tree", "Mutual Information", "L1"]
    metrics = [AP, "F1-macro", "MCC", "Precision (Attack)", "Recall (Attack)", "ROC-AUC"]
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": ink})
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), dpi=160, sharey=True, facecolor="#ffffff")
    for ax, metric in zip(axes.flat, metrics):
        ax.set_facecolor("#ffffff")
        for variant, dy in (("Default", -0.15), ("Tuned", 0.15)):
            sub = rf[rf["Variant"] == variant]
            y = [order.index(v) + dy for v in sub["Feature Selection"]]
            ax.errorbar(sub[metric], y, xerr=sub[f"{metric} Std"], fmt="o" if variant == "Default" else "D",
                        ms=8, lw=2, capsize=3, color=colors[variant], label=f"{variant} RF")
            for x, s, yy in zip(sub[metric], sub[f"{metric} Std"], y):
                ax.annotate(f"{x:.4f}", (x + s, yy), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=ink)
        lo = (rf[metric] - rf[f"{metric} Std"]).min()
        hi = (rf[metric] + rf[f"{metric} Std"]).max()
        ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.32 * (hi - lo))
        ax.set_title(metric, loc="left", fontweight="bold", fontsize=11)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(length=0)
    axes[0, 0].set_yticks(range(4), order)
    axes[0, 0].set_ylim(3.6, -0.6)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.suptitle("Random Forest by feature selection method: 3-fold CV mean ± std", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.text(0.01, 0.008, "Each panel has its own zoomed axis. No tuned No-FS run exists. Tuned scores come from "
             "the folds used for the search (selection bias). Training data only.", fontsize=8.5, color=muted)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(path)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    everything, rf_folds = load_all()
    all_ranked = rank(everything)
    rf_ranked = rank(everything[everything["Model Key"] == "random_forest"])
    win, second = rf_ranked.iloc[0], rf_ranked.iloc[1]
    if all_ranked.iloc[0]["Model Key"] != "random_forest":
        raise RuntimeError("The top-ranked model is not a Random Forest; review before continuing.")

    overrides = {}
    if win["Variant"] == "Tuned":
        summary = json.loads((RESULTS / PATHS[win["Feature Selection"]][4]).read_text(encoding="utf-8"))
        overrides = summary["best_trial"]["best_rf_overrides"]

    def folds_of(r):
        sub = rf_folds[(rf_folds["Feature Selection"] == r["Feature Selection"]) & (rf_folds["Variant"] == r["Variant"])]
        return sub.sort_values("Fold")[AP].to_numpy()

    paired = None
    if "No-FS" not in (win["Feature Selection"], second["Feature Selection"]):
        paired = [round(float(d), 6) for d in folds_of(win) - folds_of(second)]

    all_ranked.to_csv(OUT_DIR / "final_all_models_cv_comparison.csv", index=False)
    rf_ranked.to_csv(OUT_DIR / "final_rf_cv_comparison.csv", index=False)
    rf_folds.to_csv(OUT_DIR / "final_rf_cv_folds.csv", index=False)
    plot(rf_ranked, OUT_DIR / "final_rf_cv_comparison.png")
    decision = {
        "selection_rule": SELECTION_RULE,
        "data_used": "Saved 3-fold StratifiedGroupKFold CV results on X_train only; holdout not accessed.",
        "seeds": {"OUTER_SEED": OUTER_SEED, "CV_SEED": CV_SEED, "MODEL_SEED": MODEL_SEED},
        "winner": {
            "feature_selection": win["Feature Selection"], "fs_method": win["FS Key"], "member": win["Member"],
            "model_key": win["Model Key"], "variant": win["Variant"], "model_overrides": overrides,
            "cv_metrics": {m: {"mean": float(win[m]), "std_ddof1": float(win[f"{m} Std"])} for m in METRICS},
            "selected_features_mean": float(win["Selected Features Mean"]),
        },
        "runner_up": {
            "feature_selection": second["Feature Selection"], "variant": second["Variant"],
            "average_precision": {"mean": float(second[AP]), "std_ddof1": float(second[f"{AP} Std"])},
            "ap_margin_winner_minus_runner_up": float(win[AP] - second[AP]),
            "paired_fold_ap_differences": paired,
        },
        "caveats": [
            "Tuned scores were measured on the folds used for the search and are optimistically biased.",
            "No tuned No-FS Random Forest exists, so No-FS is compared at default settings only.",
            "No-FS values are available to 4 decimals only.",
            "Three folds do not support a statistical significance claim; differences are descriptive.",
        ],
    }
    (OUT_DIR / "final_selection_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    cols = ["Rank", "Feature Selection", "Variant", AP, f"{AP} Std", "F1-macro", "Recall (Attack)",
            "Precision (Attack)", "ROC-AUC", "MCC", "Selected Features Mean"]
    print(rf_ranked[cols].to_string(index=False))
    print(json.dumps(decision["winner"], indent=1)[:900])
    print("runner-up:", json.dumps(decision["runner_up"]))


if __name__ == "__main__":
    main()
