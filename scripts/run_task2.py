"""M5: full Task 2 pipeline for both datasets.

  1. Baselines + CF models (kNN, biased MF).
  2. Tune CF hyper-parameters on validation only, then evaluate on test once.
  3. Save checkpoints saved_models/{dataset}_{knn,mf,cf}.npz.
  4. "Not a lookup" analysis: CF vs baselines on held-out pairs (+ KIBA
     neighbour availability and fallback share).
  5. Case study: three test ligands per dataset, predicted from the reloaded
     .npz checkpoint.

Run:  python3 scripts/run_task2.py
"""
import _path  # noqa: F401
import itertools
import json

import numpy as np
import pandas as pd

from dtta import DATASETS, set_seed
from dtta.config import SCORE_DISPLAY_NAME, SAVED_MODELS_DIR, RESULTS_DIR, DEEPDTA_REFERENCE
from dtta.splits import load_warm_split
from dtta.metrics import mse, concordance_index
from dtta.models.baselines import GlobalMeanModel, LigandMeanModel, TargetMeanModel, BiasModel
from dtta.models.knn_cf import LigandKNNModel
from dtta.models.mf import MatrixFactorisationModel
from dtta.evaluation import full_evaluation, grid_search, recommend_for_ligand, choose_case_ligands

pd.set_option("display.width", 220, "display.max_columns", 60)

SUGGESTED_CASE_LIGANDS = {
    "davis": ["10127622", "11338033", "44259"],
    "kiba": ["CHEMBL1967538", "CHEMBL2004544", "CHEMBL565612"],
}
KNN_GRID = [dict(k=k, min_overlap=o) for k, o in itertools.product([10, 20, 40], [3, 5, 10])]
MF_GRID = [dict(n_factors=f, regularisation=r)
           for f, r in itertools.product([10, 20, 40], [0.02, 0.05, 0.1])]
METRIC_COLUMNS = ["model", "train_mse", "val_mse", "test_mse", "test_mse_uncensored",
                  "train_ci", "val_ci", "test_ci",
                  "test_hit@1", "test_hit@5", "test_ndcg@5", "test_mrr",
                  "test_mean_rank_of_best", "test_n_ligands_evaluated"]


def tune_and_fit(dataset, score_name, train, validation):
    """Return fitted best kNN and best MF (refit on train with frozen settings)."""
    best_knn_params, knn_log = grid_search(
        lambda **p: LigandKNNModel(dataset=dataset, score_name=score_name, **p),
        KNN_GRID, train, validation, select_by="mse")
    best_mf_params, mf_log = grid_search(
        lambda **p: MatrixFactorisationModel(dataset=dataset, score_name=score_name, **p),
        MF_GRID, train, validation, select_by="mse")

    knn_log.to_csv(RESULTS_DIR / f"task2_search_{dataset}_knn.csv", index=False)
    mf_log.to_csv(RESULTS_DIR / f"task2_search_{dataset}_mf.csv", index=False)

    knn = LigandKNNModel(dataset=dataset, score_name=score_name, **best_knn_params).fit(train)
    mf = MatrixFactorisationModel(dataset=dataset, score_name=score_name, **best_mf_params).fit(train)
    return knn, best_knn_params, mf, best_mf_params


def not_a_lookup_analysis(dataset, knn, baselines, test):
    """Show CF beats memorisation baselines on held-out pairs, plus KIBA detail."""
    ligand_mean_model = baselines["ligand_mean"]
    knn_pred = knn.predict(test)
    lm_pred = ligand_mean_model.predict(test)
    neighbour_counts = knn.neighbour_counts(test)
    has_neighbour = neighbour_counts > 0

    info = {
        "dataset": dataset,
        "test_pairs": len(test),
        "fallback_share": float((~has_neighbour).mean()),
        "knn_mse_all": mse(test["score"], knn_pred),
        "ligand_mean_mse_all": mse(test["score"], lm_pred),
    }
    # Where kNN actually had neighbours, compare to the ligand-mean baseline.
    if has_neighbour.any():
        info["knn_mse_where_neighbours"] = mse(test["score"][has_neighbour], knn_pred[has_neighbour])
        info["ligand_mean_mse_where_neighbours"] = mse(test["score"][has_neighbour], lm_pred[has_neighbour])
    return info


def run_case_study(dataset, score_name, test):
    """Load the saved CF from disk and analyse three test ligands."""
    cf = LigandKNNModel.load(SAVED_MODELS_DIR / f"{dataset}_cf.npz") if DATASET_CF[dataset] == "knn" \
        else MatrixFactorisationModel.load(SAVED_MODELS_DIR / f"{dataset}_cf.npz")

    ligands, reasons = choose_case_ligands(test, SUGGESTED_CASE_LIGANDS[dataset], n=3)
    records, target_tables = [], []
    print(f"\n--- {dataset.upper()} case study (model loaded from {dataset}_cf.npz = {DATASET_CF[dataset]}) ---")
    for ligand_id in ligands:
        top5, all_ranked = recommend_for_ligand(cf, test, ligand_id, top_k=5)
        y_true = all_ranked["score"].to_numpy()
        y_pred = all_ranked["prediction"].to_numpy()
        rank_of_best = int(all_ranked.loc[all_ranked["score"].idxmax(), "predicted_rank"])
        per_ligand = {
            "dataset": dataset, "ligand_id": ligand_id, "reason": reasons[ligand_id],
            "n_test_targets": len(all_ranked),
            "mse": mse(y_true, y_pred), "ci": concordance_index(y_true, y_pred),
            "rank_of_true_best": rank_of_best, "hit@1": float(rank_of_best <= 1),
            "hit@5": float(rank_of_best <= 5),
        }
        records.append(per_ligand)

        # Show the top-5 recommendations plus the true-best row (so "correct" is visible).
        best_row = all_ranked[all_ranked["verdict"] == "correct"].head(1)[top5.columns]
        shown = pd.concat([top5, best_row]).drop_duplicates(subset="target_id")
        shown = shown.assign(dataset=dataset, ligand_id=ligand_id)
        target_tables.append(shown)

        print(f"\nLigand {ligand_id} ({reasons[ligand_id]}): "
              f"{len(all_ranked)} test targets, MSE={per_ligand['mse']:.3f}, "
              f"CI={per_ligand['ci']:.3f}, true-best predicted rank={rank_of_best}")
        print(shown.drop(columns=["dataset", "ligand_id"]).to_string(index=False))

    pd.DataFrame(records).to_csv(RESULTS_DIR / f"task2_case_{dataset}.csv", index=False)
    pd.concat(target_tables, ignore_index=True).to_csv(
        RESULTS_DIR / f"task2_case_targets_{dataset}.csv", index=False)
    return records


DATASET_CF = {}   # filled per dataset: which model type became {dataset}_cf.npz


def main():
    set_seed()
    all_metrics, all_lookup, all_case = [], [], []

    for dataset in DATASETS:
        score_name = SCORE_DISPLAY_NAME[dataset]
        pairs = load_warm_split(dataset)
        parts = {p: pairs[pairs["split"] == p] for p in ["train", "val", "test"]}
        train = parts["train"]
        print(f"\n{'='*70}\n{dataset.upper()} ({score_name})  "
              f"train={len(train)} val={len(parts['val'])} test={len(parts['test'])}\n{'='*70}")

        # Baselines.
        baselines = {}
        metric_rows = []
        for ModelClass in [GlobalMeanModel, LigandMeanModel, TargetMeanModel, BiasModel]:
            model = ModelClass(dataset=dataset, score_name=score_name).fit(train)
            baselines[model.kind] = model
            metric_rows.append(full_evaluation(model, parts))

        # CF: tune on val, refit, evaluate on test once.
        knn, knn_params, mf, mf_params = tune_and_fit(dataset, score_name, train, parts["val"])
        print(f"best kNN: {knn_params}   best MF: {mf_params}")
        metric_rows.append(full_evaluation(knn, parts))
        metric_rows.append(full_evaluation(mf, parts))

        # Save checkpoints; the better CF by validation MSE becomes {dataset}_cf.npz.
        knn.save(SAVED_MODELS_DIR / f"{dataset}_knn.npz")
        mf.save(SAVED_MODELS_DIR / f"{dataset}_mf.npz")
        knn_val = mse(parts["val"]["score"], knn.predict(parts["val"]))
        mf_val = mse(parts["val"]["score"], mf.predict(parts["val"]))
        if knn_val <= mf_val:
            DATASET_CF[dataset] = "knn"; knn.save(SAVED_MODELS_DIR / f"{dataset}_cf.npz")
        else:
            DATASET_CF[dataset] = "mf"; mf.save(SAVED_MODELS_DIR / f"{dataset}_cf.npz")

        # Verify the saved checkpoint reproduces predictions exactly (spec 2.2 step 3).
        canonical = knn if DATASET_CF[dataset] == "knn" else mf
        CanonicalClass = LigandKNNModel if DATASET_CF[dataset] == "knn" else MatrixFactorisationModel
        reloaded = CanonicalClass.load(SAVED_MODELS_DIR / f"{dataset}_cf.npz")
        assert np.allclose(canonical.predict(parts["test"]), reloaded.predict(parts["test"]), equal_nan=True), \
            f"{dataset}_cf.npz reload does not reproduce predictions"
        print(f"reload check: {dataset}_cf.npz reproduces predictions exactly")

        # Metrics table.
        metrics = pd.DataFrame(metric_rows)
        for column in METRIC_COLUMNS:
            if column not in metrics.columns:
                metrics[column] = np.nan
        metrics = metrics[METRIC_COLUMNS]
        metrics.insert(0, "dataset", dataset)
        metrics.to_csv(RESULTS_DIR / f"task2_metrics_{dataset}.csv", index=False)
        all_metrics.append(metrics)
        ref = DEEPDTA_REFERENCE[dataset]
        print(f"\nTest metrics (DeepDTA reference: MSE {ref['mse']}, CI {ref['ci']}):")
        print(metrics[["model", "test_mse", "test_ci", "test_hit@1", "test_hit@5",
                       "test_mrr", "test_mean_rank_of_best", "test_n_ligands_evaluated"]].to_string(index=False))

        # Not-a-lookup + case study.
        all_lookup.append(not_a_lookup_analysis(dataset, knn, baselines, parts["test"]))
        all_case.extend(run_case_study(dataset, score_name, parts["test"]))

    pd.concat(all_metrics, ignore_index=True).to_csv(RESULTS_DIR / "task2_metrics_all.csv", index=False)
    lookup_table = pd.DataFrame(all_lookup)
    lookup_table.to_csv(RESULTS_DIR / "task2_notalookup.csv", index=False)
    print(f"\n{'='*70}\nNOT-A-LOOKUP SUMMARY\n{'='*70}")
    print(lookup_table.to_string(index=False))
    print(f"\nResults written to {RESULTS_DIR}; checkpoints to {SAVED_MODELS_DIR}")
    print("Canonical CF per dataset:", DATASET_CF)


if __name__ == "__main__":
    main()
