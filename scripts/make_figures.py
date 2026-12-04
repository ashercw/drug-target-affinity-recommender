"""M8: report-ready figures for Tasks 2 and 3.

Reads the result CSVs in results/ (and the saved checkpoints for the case-study
scatter) and writes PNGs to figures/. Colourblind-safe Okabe-Ito palette, one
y-axis per panel, value labels on bars, recessive grid.

Run after run_task2.py and run_task3.py:
    python3 scripts/make_figures.py
"""
import _path  # noqa: F401
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

from dtta.config import FIGURE_DIR, RESULTS_DIR, SAVED_MODELS_DIR, DEEPDTA_REFERENCE, SCORE_DISPLAY_NAME
from dtta.splits import load_warm_split
from dtta.models.mf import MatrixFactorisationModel
from dtta.models.knn_cf import LigandKNNModel

# ---- shared style ---------------------------------------------------------
rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#888888", "figure.facecolor": "white", "axes.facecolor": "white",
})
BLUE, VERMILION, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
DATASET_COLOR = {"davis": BLUE, "kiba": VERMILION}
INK = "#222222"

T2_ORDER = ["global_mean", "ligand_mean", "target_mean", "bias", "knn_cf", "mf"]
T2_LABEL = {"global_mean": "Global\nmean", "ligand_mean": "Ligand\nmean", "target_mean": "Target\nmean",
            "bias": "Bias", "knn_cf": "kNN CF", "mf": "MF"}
T3_ORDER = ["ligand_mean", "knn_cf_cold", "mf_cold", "similarity_gba", "feature_regressor"]
T3_LABEL = {"ligand_mean": "Ligand mean\n(fallback)", "knn_cf_cold": "kNN CF\n(cold)",
            "mf_cold": "MF\n(cold)", "similarity_gba": "Similarity\nGBA",
            "feature_regressor": "Feature\nregressor"}


def grid_y_only(ax):
    ax.grid(axis="x", visible=False)
    ax.tick_params(colors=INK)


def label_bars(ax, bars, fmt="{:.3f}", size=8, rotation=0):
    for bar in bars:
        height = bar.get_height()
        if np.isnan(height):
            continue
        ax.annotate(fmt.format(height), (bar.get_x() + bar.get_width() / 2, height),
                    ha="center", va="bottom", fontsize=size, color=INK, rotation=rotation,
                    xytext=(0, 1), textcoords="offset points")


def load_metrics(name):
    return pd.read_csv(RESULTS_DIR / name)


def in_order(frame, order, col="model"):
    frame = frame.set_index(col).reindex(order).reset_index()
    return frame


# ===========================================================================
# Task 2
# ===========================================================================
def fig_task2_model_comparison():
    metrics = load_metrics("task2_metrics_all.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(len(T2_ORDER))
    width = 0.38

    for ax, metric, title, ref_key in [
            (axes[0], "test_mse", "Test MSE (lower is better)", "mse"),
            (axes[1], "test_ci", "Test CI (higher is better)", "ci")]:
        for offset, dataset in zip([-width / 2, width / 2], ["davis", "kiba"]):
            sub = in_order(metrics[metrics.dataset == dataset], T2_ORDER)
            bars = ax.bar(x + offset, sub[metric], width, label=dataset.upper(),
                          color=DATASET_COLOR[dataset], edgecolor="white", linewidth=0.5)
            label_bars(ax, bars, size=7)
            ref = DEEPDTA_REFERENCE[dataset][ref_key]
            ax.axhline(ref, color=DATASET_COLOR[dataset], ls="--", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([T2_LABEL[m] for m in T2_ORDER])
        ax.set_title(title, color=INK)
        grid_y_only(ax)
    axes[1].set_ylim(0.6, 0.95)
    axes[0].legend(frameon=False, title="dataset")
    fig.suptitle("Task 2 — recommender vs baselines (dashed = DeepDTA reference)",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task2_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_task2_ranking():
    metrics = load_metrics("task2_metrics_all.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(len(T2_ORDER)); width = 0.38
    for ax, dataset in zip(axes, ["davis", "kiba"]):
        sub = in_order(metrics[metrics.dataset == dataset], T2_ORDER)
        b1 = ax.bar(x - width / 2, sub["test_hit@1"], width, label="Hit@1", color=BLUE, edgecolor="white")
        b5 = ax.bar(x + width / 2, sub["test_hit@5"], width, label="Hit@5", color=GREEN, edgecolor="white")
        label_bars(ax, b1, "{:.2f}", 7); label_bars(ax, b5, "{:.2f}", 7)
        ax.set_xticks(x); ax.set_xticklabels([T2_LABEL[m] for m in T2_ORDER])
        ax.set_title(f"{dataset.upper()}", color=INK); grid_y_only(ax)
    axes[0].set_ylabel("recommendation hit rate"); axes[0].legend(frameon=False)
    fig.suptitle("Task 2 — recommendation quality (true-best target in top k)",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task2_ranking.png", bbox_inches="tight")
    plt.close(fig)


def fig_task2_censoring():
    metrics = in_order(load_metrics("task2_metrics_davis.csv"), T2_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(T2_ORDER)); width = 0.38
    b1 = ax.bar(x - width / 2, metrics["test_mse"], width, label="all test pairs",
                color=BLUE, edgecolor="white")
    b2 = ax.bar(x + width / 2, metrics["test_mse_uncensored"], width, label="uncensored only",
                color=VERMILION, edgecolor="white")
    label_bars(ax, b1, "{:.2f}", 7); label_bars(ax, b2, "{:.2f}", 7)
    ax.set_xticks(x); ax.set_xticklabels([T2_LABEL[m] for m in T2_ORDER])
    ax.set_ylabel("MSE (pKd$^2$)"); grid_y_only(ax); ax.legend(frameon=False)
    ax.set_title("DAVIS — censoring hides the real error\n(69.6% of pairs are censored at pKd=5)",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task2_davis_censoring.png", bbox_inches="tight")
    plt.close(fig)


def fig_task2_tuning():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for row, dataset in enumerate(["davis", "kiba"]):
        knn = load_metrics(f"task2_search_{dataset}_knn.csv")
        for overlap, colour in zip(sorted(knn.min_overlap.unique()), [BLUE, VERMILION, GREEN]):
            part = knn[knn.min_overlap == overlap].sort_values("k")
            axes[row, 0].plot(part["k"], part["val_mse"], "-o", color=colour,
                              label=f"min overlap {overlap}", markersize=5)
        axes[row, 0].set_title(f"{dataset.upper()} — kNN tuning", color=INK)
        axes[row, 0].set_xlabel("k (neighbours)"); axes[row, 0].set_ylabel("validation MSE")
        axes[row, 0].legend(frameon=False, fontsize=8); grid_y_only(axes[row, 0])

        mf = load_metrics(f"task2_search_{dataset}_mf.csv")
        for reg, colour in zip(sorted(mf.regularisation.unique()), [BLUE, VERMILION, GREEN]):
            part = mf[mf.regularisation == reg].sort_values("n_factors")
            axes[row, 1].plot(part["n_factors"], part["val_mse"], "-o", color=colour,
                              label=f"reg {reg}", markersize=5)
        axes[row, 1].set_title(f"{dataset.upper()} — MF tuning", color=INK)
        axes[row, 1].set_xlabel("number of factors"); axes[row, 1].set_ylabel("validation MSE")
        axes[row, 1].legend(frameon=False, fontsize=8); grid_y_only(axes[row, 1])
    fig.suptitle("Task 2 — hyper-parameter search (validation only)", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task2_tuning.png", bbox_inches="tight")
    plt.close(fig)


def _load_cf(dataset):
    path = SAVED_MODELS_DIR / f"{dataset}_cf.npz"
    kind = json.loads(str(np.load(path)["__meta__"]))["kind"]
    return (MatrixFactorisationModel if kind == "mf" else LigandKNNModel).load(path)


def fig_task2_case_study():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    colours = [BLUE, VERMILION, GREEN]
    for ax, dataset in zip(axes, ["davis", "kiba"]):
        model = _load_cf(dataset)
        test = load_warm_split(dataset)
        test = test[test.split == "test"]
        case = pd.read_csv(RESULTS_DIR / f"task2_case_{dataset}.csv", dtype={"ligand_id": str})
        for colour, ligand_id in zip(colours, case["ligand_id"]):
            rows = test[test.ligand_id == ligand_id]
            pred = model.predict(rows)
            ax.scatter(rows["score"], pred, s=22, color=colour, alpha=0.7,
                       edgecolor="white", linewidth=0.4, label=f"ligand {ligand_id}")
        lo = min(test["score"].min(), 4.8)
        hi = test["score"].max()
        ax.plot([lo, hi], [lo, hi], color="#999999", ls="--", lw=1, zorder=0)
        ax.set_xlabel(f"true {SCORE_DISPLAY_NAME[dataset]}")
        ax.set_ylabel(f"predicted {SCORE_DISPLAY_NAME[dataset]}")
        ax.set_title(f"{dataset.upper()} case ligands", color=INK)
        ax.legend(frameon=False, fontsize=8); grid_y_only(ax)
    fig.suptitle("Task 2 — case study: predicted vs true on held-out targets (dashed = perfect)",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task2_case_study.png", bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Task 3
# ===========================================================================
def fig_task3_coldtarget():
    metrics = load_metrics("task3_metrics_all.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    x = np.arange(len(T3_ORDER)); width = 0.38
    for ax, dataset in zip(axes, ["davis", "kiba"]):
        sub = in_order(metrics[metrics.dataset == dataset], T3_ORDER)
        b1 = ax.bar(x - width / 2, sub["test_hit@1"], width, label="Hit@1", color=BLUE, edgecolor="white")
        b5 = ax.bar(x + width / 2, sub["test_hit@5"], width, label="Hit@5", color=GREEN, edgecolor="white")
        label_bars(ax, b1, "{:.2f}", 7); label_bars(ax, b5, "{:.2f}", 7)
        ax.set_xticks(x); ax.set_xticklabels([T3_LABEL[m] for m in T3_ORDER], fontsize=8)
        ax.set_title(dataset.upper(), color=INK); grid_y_only(ax)
    axes[0].set_ylabel("cold-target hit rate"); axes[0].legend(frameon=False)
    fig.suptitle("Task 3 — CF collapses to the fallback; sequence features recover ranking",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task3_coldtarget.png", bbox_inches="tight")
    plt.close(fig)


def fig_task3_ablation():
    metrics = load_metrics("task3_metrics_all.csv")
    order = ["regressor_fp_only", "regressor_target_only", "feature_regressor"]
    label = {"regressor_fp_only": "Fingerprint\nonly", "regressor_target_only": "Target\nonly",
             "feature_regressor": "Both"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(len(order)); width = 0.38
    for ax, dataset in zip(axes, ["davis", "kiba"]):
        sub = in_order(metrics[metrics.dataset == dataset], order)
        b1 = ax.bar(x - width / 2, sub["test_mse"], width, label="MSE", color=VERMILION, edgecolor="white")
        b5 = ax.bar(x + width / 2, sub["test_hit@5"], width, label="Hit@5", color=GREEN, edgecolor="white")
        label_bars(ax, b1, "{:.2f}", 8); label_bars(ax, b5, "{:.2f}", 8)
        ax.set_xticks(x); ax.set_xticklabels([label[m] for m in order])
        ax.set_title(dataset.upper(), color=INK); grid_y_only(ax)
    axes[0].legend(frameon=False)
    fig.suptitle("Task 3 — feature ablation (target features enable cold-target ranking)",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task3_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig_task3_similarity():
    strat = load_metrics("task3_similarity_stratified.csv")
    strat = strat[strat.model.isin(["feature_regressor", "ligand_mean"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, dataset in zip(axes, ["davis", "kiba"]):
        sub = strat[strat.dataset == dataset]
        bins = sorted(sub.sim_bin.unique())
        x = np.arange(len(bins)); width = 0.38
        for offset, model, colour, name in [(-width / 2, "ligand_mean", BLUE, "ligand mean"),
                                            (width / 2, "feature_regressor", VERMILION, "feature regressor")]:
            vals = [sub[(sub.model == model) & (sub.sim_bin == b)]["mse"].mean() for b in bins]
            bars = ax.bar(x + offset, vals, width, label=name, color=colour, edgecolor="white")
            label_bars(ax, bars, "{:.2f}", 7)
        ax.set_xticks(x); ax.set_xticklabels(bins)
        ax.set_xlabel("test-target similarity to training")
        ax.set_title(dataset.upper(), color=INK); grid_y_only(ax)
    axes[0].set_ylabel("cold-target MSE"); axes[0].legend(frameon=False)
    fig.suptitle("Task 3 — error by how similar the cold target is to training",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_task3_similarity.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_task2_model_comparison()
    fig_task2_ranking()
    fig_task2_censoring()
    fig_task2_tuning()
    fig_task2_case_study()
    fig_task3_coldtarget()
    fig_task3_ablation()
    fig_task3_similarity()
    print("Figures written to", FIGURE_DIR)
    for path in sorted(FIGURE_DIR.glob("*.png")):
        print("  ", path.name)


if __name__ == "__main__":
    main()
