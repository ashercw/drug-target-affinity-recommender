"""M7: cold-target generalisation experiments for both datasets.

  1. Fallback baselines (global mean, ligand mean).
  2. CF collapse: fit kNN / MF on the COLD train split and apply to cold test;
     with the cold targets absent from training, CF reverts to a per-ligand
     constant, so its within-ligand ranking is chance.
  3. Guilt-by-association similarity model (tuned k) and feature regressor.
  4. Ablations: feature regressor with fingerprint-only / target-only / both.
  5. Honesty check: cold-test error stratified by each test target's maximum
     sequence similarity to training.

Run:  python3 scripts/run_task3.py
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd

from dtta import DATASETS, set_seed, load_pairs
from dtta.config import SCORE_DISPLAY_NAME, RESULTS_DIR, SAVED_MODELS_DIR
from dtta.splits import load_cold_split
from dtta.metrics import mse, concordance_index
from dtta.features import build_ligand_features, build_target_features
from dtta.evaluation import full_evaluation, grid_search
from dtta.models.baselines import GlobalMeanModel, LigandMeanModel
from dtta.models.knn_cf import LigandKNNModel
from dtta.models.mf import MatrixFactorisationModel
from dtta.models.similarity_gba import SimilarityGBAModel
from dtta.models.feature_regressor import FeatureRegressorModel

pd.set_option("display.width", 220, "display.max_columns", 60)

FINGERPRINT_BITS = 1024
GBA_GRID = [dict(k=k) for k in [5, 10, 20, 40]]
REGRESSOR_GRID = [dict(max_leaf_nodes=n, max_iter=150) for n in [31, 63]]
SHOW_COLUMNS = ["model", "test_mse", "test_mse_uncensored", "test_ci",
                "test_hit@1", "test_hit@5", "test_mean_rank_of_best", "test_n_ligands_evaluated"]


def max_similarity_to_train(test_sequences, train_sequences, feature_matrix, feature_index):
    """For each test sequence, its highest cosine similarity to any train sequence."""
    def normed(seqs):
        rows = np.array([feature_index[s] for s in seqs])
        block = feature_matrix[rows]
        norms = np.sqrt((block ** 2).sum(1, keepdims=True))
        return block / np.where(norms > 0, norms, 1.0)

    train_norm = normed(sorted(set(train_sequences)))
    out = {}
    for sequence in set(test_sequences):
        vector = normed([sequence])[0]
        out[sequence] = float((train_norm @ vector).max())
    return out


def stratified_error(dataset, test_pairs, predictions_by_model, similarity_of_sequence):
    """MSE within quartiles of test-target similarity to training."""
    frame = test_pairs[["target_sequence", "score"]].copy()
    frame["max_sim"] = frame["target_sequence"].map(similarity_of_sequence)
    frame["sim_bin"] = pd.qcut(frame["max_sim"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"],
                               duplicates="drop")
    rows = []
    for model_name, pred in predictions_by_model.items():
        work = frame.copy()
        work["pred"] = pred
        for sim_bin, part in work.groupby("sim_bin", observed=True):
            rows.append({"dataset": dataset, "model": model_name, "sim_bin": str(sim_bin),
                         "n_pairs": len(part), "mean_sim": part["max_sim"].mean(),
                         "mse": mse(part["score"], part["pred"])})
    return pd.DataFrame(rows)


def main():
    set_seed()
    all_metrics, all_strat = [], []

    for dataset in DATASETS:
        score_name = SCORE_DISPLAY_NAME[dataset]
        pairs = load_cold_split(dataset)
        parts = {p: pairs[pairs["split"] == p] for p in ["train", "val", "test"]}
        train, val, test = parts["train"], parts["val"], parts["test"]
        print(f"\n{'='*70}\n{dataset.upper()} cold-target ({score_name})  "
              f"train={len(train)} val={len(val)} test={len(test)}\n{'='*70}")

        # Features (label-free; built over all ligands and sequences in the dataset).
        full_table = load_pairs(dataset, "id")
        ligand_bundle = build_ligand_features(full_table["ligand_smiles_isomeric"], n_bits=FINGERPRINT_BITS)[:2]
        target_matrix, target_index = build_target_features(full_table["target_sequence"])
        target_bundle = (target_matrix, target_index)

        metric_rows, predictions_for_strat = [], {}

        # 1. Fallback baselines.
        for ModelClass in [GlobalMeanModel, LigandMeanModel]:
            model = ModelClass(dataset=dataset, score_name=score_name).fit(train)
            metric_rows.append(full_evaluation(model, parts))
            if ModelClass is LigandMeanModel:
                predictions_for_strat["ligand_mean"] = model.predict(test)

        # 2. CF collapse on the cold split.
        for ModelClass in [LigandKNNModel, MatrixFactorisationModel]:
            cf = ModelClass(dataset=dataset, score_name=score_name).fit(train)
            row = full_evaluation(cf, parts)
            row["model"] = f"{cf.kind}_cold"
            metric_rows.append(row)

        # 3. Guilt-by-association similarity model (tune k on cold val).
        best_gba, gba_log = grid_search(
            lambda **p: SimilarityGBAModel(dataset=dataset, score_name=score_name,
                                           target_feature_matrix=target_matrix,
                                           target_feature_index=target_index, **p),
            GBA_GRID, train, val, select_by="mse")
        gba_log.to_csv(RESULTS_DIR / f"task3_search_{dataset}_gba.csv", index=False)
        gba = SimilarityGBAModel(dataset=dataset, score_name=score_name,
                                 target_feature_matrix=target_matrix,
                                 target_feature_index=target_index, **best_gba).fit(train)
        metric_rows.append(full_evaluation(gba, parts))
        predictions_for_strat["similarity_gba"] = gba.predict(test)
        print(f"best GBA: {best_gba}")

        # 4. Feature regressor (tune on cold val), then ablations.
        best_reg, reg_log = grid_search(
            lambda **p: FeatureRegressorModel(dataset=dataset, score_name=score_name,
                                              ligand_bundle=ligand_bundle, target_bundle=target_bundle, **p),
            REGRESSOR_GRID, train, val, select_by="mse")
        reg_log.to_csv(RESULTS_DIR / f"task3_search_{dataset}_regressor.csv", index=False)
        print(f"best regressor: {best_reg}")

        regressor = FeatureRegressorModel(dataset=dataset, score_name=score_name,
                                          ligand_bundle=ligand_bundle, target_bundle=target_bundle,
                                          **best_reg).fit(train)
        regressor.save(SAVED_MODELS_DIR / f"{dataset}_feature_regressor.joblib")
        metric_rows.append(full_evaluation(regressor, parts))
        predictions_for_strat["feature_regressor"] = regressor.predict(test)

        # Ablations: fingerprint-only and target-only.
        for use_ligand, use_target, tag in [(True, False, "regressor_fp_only"),
                                            (False, True, "regressor_target_only")]:
            ablation = FeatureRegressorModel(dataset=dataset, score_name=score_name,
                                             ligand_bundle=ligand_bundle, target_bundle=target_bundle,
                                             use_ligand=use_ligand, use_target=use_target, **best_reg).fit(train)
            row = full_evaluation(ablation, parts)
            row["model"] = tag
            metric_rows.append(row)

        # Metrics table.
        metrics = pd.DataFrame(metric_rows)
        metrics.insert(0, "dataset", dataset)
        metrics.to_csv(RESULTS_DIR / f"task3_metrics_{dataset}.csv", index=False)
        all_metrics.append(metrics)
        show = [c for c in SHOW_COLUMNS if c in metrics.columns]
        print("\nCold-target test metrics:")
        print(metrics[show].to_string(index=False))

        # 5. Similarity-stratified honesty check.
        similarity_of_sequence = max_similarity_to_train(
            test["target_sequence"], train["target_sequence"], target_matrix, target_index)
        strat = stratified_error(dataset, test, predictions_for_strat, similarity_of_sequence)
        all_strat.append(strat)

    pd.concat(all_metrics, ignore_index=True).to_csv(RESULTS_DIR / "task3_metrics_all.csv", index=False)
    strat_all = pd.concat(all_strat, ignore_index=True)
    strat_all.to_csv(RESULTS_DIR / "task3_similarity_stratified.csv", index=False)
    print(f"\n{'='*70}\nSIMILARITY-STRATIFIED COLD-TEST MSE (feature_regressor vs fallback)\n{'='*70}")
    view = strat_all[strat_all["model"].isin(["feature_regressor", "ligand_mean"])]
    print(view.pivot_table(index=["dataset", "sim_bin"], columns="model", values="mse").to_string())
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
