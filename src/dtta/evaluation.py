"""One evaluation harness that scores any model with the shared interface.

`full_evaluation` returns regression error (MSE) and ranking agreement (CI) on
each split, plus recommendation metrics (Hit@k, NDCG@k, MRR, mean rank of the
true-best target) on the test split. The same function is used for Task 2 and
Task 3, so every model is judged identically.
"""
import numpy as np
import pandas as pd

from .metrics import mse, concordance_index, aggregate_ranking_metrics
from .config import RANDOM_SEED


def _with_prediction(model, pairs: pd.DataFrame) -> pd.DataFrame:
    out = pairs.copy()
    out["prediction"] = model.predict(pairs)
    return out


def regression_scores(model, part: pd.DataFrame) -> dict:
    pred = model.predict(part)
    return {"mse": mse(part["score"], pred), "ci": concordance_index(part["score"], pred)}


def full_evaluation(model, parts: dict, k_values=(1, 5),
                    min_targets_per_ligand=6, ranking_on="test") -> dict:
    """parts is {"train": df, "val": df, "test": df}. Returns a flat result row."""
    result = {"model": model.kind}
    for split_name, part in parts.items():
        scores = regression_scores(model, part)
        result[f"{split_name}_mse"] = scores["mse"]
        result[f"{split_name}_ci"] = scores["ci"]

    # DAVIS is ~70% censored at pKd=5, which dominates raw MSE. Report the test
    # MSE on uncensored pairs separately so the real error is visible.
    test_part = parts.get("test")
    if test_part is not None and "is_censored" in test_part:
        censored = test_part["is_censored"].to_numpy(dtype=bool)
        test_pred = model.predict(test_part)
        if (~censored).any():
            result["test_mse_uncensored"] = mse(test_part["score"].to_numpy()[~censored], test_pred[~censored])
        if censored.any():
            result["test_mse_censored"] = mse(test_part["score"].to_numpy()[censored], test_pred[censored])

    ranked = _with_prediction(model, parts[ranking_on])
    ranking = aggregate_ranking_metrics(
        ranked, k_values=k_values, min_targets_per_ligand=min_targets_per_ligand, seed=RANDOM_SEED)
    for key, value in ranking.items():
        result[f"test_{key}"] = value
    return result


# ---------------------------------------------------------------------------
# Hyper-parameter search (validation only)
# ---------------------------------------------------------------------------
def grid_search(build_model, parameter_grid, train, validation, select_by="mse"):
    """Fit each parameter setting on train, score on validation, keep the best.

    `build_model(**params)` returns a fresh model. Lower MSE is better; higher CI
    is better. Returns (best_params, search_log_dataframe).
    """
    log_rows = []
    best_params, best_key = None, None
    for params in parameter_grid:
        model = build_model(**params)
        model.fit(train)
        scores = regression_scores(model, validation)
        row = dict(params)
        row.update({"val_mse": scores["mse"], "val_ci": scores["ci"]})
        log_rows.append(row)

        key = scores["mse"] if select_by == "mse" else -scores["ci"]
        if best_key is None or key < best_key:
            best_key, best_params = key, params

    return best_params, pd.DataFrame(log_rows)


# ---------------------------------------------------------------------------
# Case study helpers
# ---------------------------------------------------------------------------
def recommend_for_ligand(model, test_pairs: pd.DataFrame, ligand_id: str, top_k=5) -> pd.DataFrame:
    """Rank one ligand's held-out targets by predicted score.

    Returns a table sorted best-first with predicted and true scores, the
    predicted rank, and a 'verdict' marking the true-best target as correct.
    """
    rows = test_pairs[test_pairs["ligand_id"] == ligand_id].copy()
    rows["prediction"] = model.predict(rows)
    rows = rows.sort_values("prediction", ascending=False).reset_index(drop=True)
    rows["predicted_rank"] = np.arange(1, len(rows) + 1)

    true_best_value = rows["score"].max()
    rows["verdict"] = np.where(rows["score"] == true_best_value, "correct", "wrong")
    columns = ["target_id", "prediction", "score", "is_censored", "predicted_rank", "verdict"]
    columns = [c for c in columns if c in rows.columns]
    return rows[columns].head(top_k), rows


def choose_case_ligands(test_pairs: pd.DataFrame, suggested_ids, n=3, min_targets=6):
    """Pick n case-study ligands, preferring the suggested example IDs.

    A ligand is eligible if it has at least `min_targets` held-out targets with at
    least one uncensored score. Suggested-and-eligible IDs come first; remaining
    slots are filled to span conditions: data-rich, sparse, and selective.
    """
    per_ligand = test_pairs.groupby("ligand_id").agg(
        n_test_targets=("score", "size"),
        n_uncensored=("is_censored", lambda s: int((~s).sum())),
        mean_score=("score", "mean"),
    )
    eligible = per_ligand[(per_ligand["n_test_targets"] >= min_targets) &
                          (per_ligand["n_uncensored"] >= 1)]

    chosen, reasons = [], {}
    for sid in suggested_ids:
        if sid in eligible.index and sid not in chosen:
            chosen.append(sid)
            reasons[sid] = "suggested example"

    if len(chosen) < n and len(eligible) > 0:
        remaining = eligible.drop(index=[c for c in chosen if c in eligible.index])
        # data-rich: most test targets
        if len(remaining) and len(chosen) < n:
            pick = remaining["n_test_targets"].idxmax()
            chosen.append(pick); reasons[pick] = "data-rich (most held-out targets)"
            remaining = remaining.drop(index=pick)
        # sparse: fewest test targets (still eligible)
        if len(remaining) and len(chosen) < n:
            pick = remaining["n_test_targets"].idxmin()
            chosen.append(pick); reasons[pick] = "sparse (fewest held-out targets)"
            remaining = remaining.drop(index=pick)
        # selective: lowest mean score
        if len(remaining) and len(chosen) < n:
            pick = remaining["mean_score"].idxmin()
            chosen.append(pick); reasons[pick] = "selective (low mean score)"

    return chosen[:n], reasons
