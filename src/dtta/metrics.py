"""Evaluation metrics: regression error, ranking agreement, and recommendation
quality. All metrics work on plain NumPy arrays or a labelled DataFrame, so the
same functions score every model.

Concordance Index (CI)
----------------------
CI is the share of comparable pairs that the model orders correctly, giving half
credit for predicted ties, counted only over pairs whose *true* scores differ:

    CI = (concordant + 0.5 * predicted_ties) / (pairs with different true scores)

Computing that directly is O(n^2). We use an identity with Kendall's tau-b
instead, which SciPy computes in O(n log n):

    CI = (tau_b * sqrt(B / A) + 1) / 2

where A = number of pairs with different true scores and B = number of pairs with
different predicted scores. This is the standard concordance index, and
`concordance_index_bruteforce` below confirms the two agree.
"""
import numpy as np
from scipy.stats import kendalltau


# ---------------------------------------------------------------------------
# Regression error
# ---------------------------------------------------------------------------
def mse(y_true, y_pred) -> float:
    """Mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


# ---------------------------------------------------------------------------
# Concordance index
# ---------------------------------------------------------------------------
def _tie_pair_count(values) -> int:
    """Number of unordered pairs that share a value (summed over tied groups)."""
    _, counts = np.unique(np.asarray(values), return_counts=True)
    return int(np.sum(counts * (counts - 1) // 2))


def concordance_index(y_true, y_pred) -> float:
    """CI via the tau-b identity (fast). Returns NaN if no comparable pair exists."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n < 2:
        return float("nan")

    total_pairs = n * (n - 1) // 2
    pairs_different_true = total_pairs - _tie_pair_count(y_true)      # A
    pairs_different_pred = total_pairs - _tie_pair_count(y_pred)      # B
    if pairs_different_true == 0 or pairs_different_pred == 0:
        return float("nan")

    tau_b, _ = kendalltau(y_true, y_pred)   # SciPy default variant is 'b'
    if np.isnan(tau_b):
        return float("nan")

    ci = (tau_b * np.sqrt(pairs_different_pred / pairs_different_true) + 1.0) / 2.0
    return float(ci)


def concordance_index_bruteforce(y_true, y_pred) -> float:
    """Direct O(n^2) CI, used only to cross-check `concordance_index` on samples."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)

    comparable = 0
    score = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue                      # not comparable
            comparable += 1
            true_higher = y_true[i] > y_true[j]
            pred_diff = y_pred[i] - y_pred[j]
            if pred_diff == 0:
                score += 0.5                  # predicted tie: half credit
            elif (pred_diff > 0) == true_higher:
                score += 1.0                  # concordant
    return score / comparable if comparable else float("nan")


# ---------------------------------------------------------------------------
# Ranking / recommendation quality (per ligand)
# ---------------------------------------------------------------------------
def rank_by_prediction(y_pred, rng) -> np.ndarray:
    """1-based rank of each item when sorted by predicted score (highest first).

    Ties are broken at random (via `rng`) rather than by array order, so a
    constant predictor does not get an accidental advantage from input ordering.
    """
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_pred)
    shuffled = rng.permutation(n)
    order = shuffled[np.argsort(-y_pred[shuffled], kind="stable")]
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    return ranks


def _ndcg_at_k(gains, ranks, k) -> float:
    """Normalised discounted cumulative gain at k, with linear gains (>= 0)."""
    gains = np.asarray(gains, dtype=float)
    in_top_k = ranks <= k
    dcg = np.sum(gains[in_top_k] / np.log2(ranks[in_top_k] + 1))

    ideal_order = np.argsort(-gains, kind="stable")
    ideal_rank = np.empty(len(gains), dtype=int)
    ideal_rank[ideal_order] = np.arange(1, len(gains) + 1)
    ideal_top_k = ideal_rank <= k
    idcg = np.sum(gains[ideal_top_k] / np.log2(ideal_rank[ideal_top_k] + 1))

    return float(dcg / idcg) if idcg > 0 else float("nan")


def ranking_metrics_for_one_ligand(y_true, y_pred, k_values, rng) -> dict:
    """Hit@k, NDCG@k, MRR and the predicted rank of the true-best target.

    The 'true best' is the target with the highest true score; if several tie for
    the top, a hit is counted when any of them lands in the top k.
    """
    y_true = np.asarray(y_true, dtype=float)
    ranks = rank_by_prediction(y_pred, rng)

    is_best = y_true == y_true.max()
    rank_of_best = int(ranks[is_best].min())

    result = {"n_targets": len(y_true), "rank_of_best": rank_of_best,
              "mrr": 1.0 / rank_of_best}
    for k in k_values:
        result[f"hit@{k}"] = float(rank_of_best <= k)
        result[f"ndcg@{k}"] = _ndcg_at_k(y_true, ranks, k)
    return result


def aggregate_ranking_metrics(test_pairs, prediction_column="prediction",
                              k_values=(1, 5), min_targets_per_ligand=6,
                              seed=0) -> dict:
    """Average the per-ligand ranking metrics over ligands that qualify.

    A ligand qualifies when it has at least `min_targets_per_ligand` held-out
    targets (so Hit@5 is not trivially 1), at least one *uncensored* target (so
    the true best is a real measurement, not a censored DAVIS 5), and at least
    two distinct true scores (so there is something to rank).
    """
    rng = np.random.default_rng(seed)
    per_ligand = []
    for _, group in test_pairs.groupby("ligand_id"):
        y_true = group["score"].to_numpy(dtype=float)
        y_pred = group[prediction_column].to_numpy(dtype=float)
        if "is_censored" in group:
            censored = group["is_censored"].to_numpy(dtype=bool)
        else:
            censored = np.zeros(len(group), dtype=bool)

        if len(group) < min_targets_per_ligand:
            continue
        if (~censored).sum() == 0:
            continue
        if len(np.unique(y_true)) < 2:
            continue
        per_ligand.append(ranking_metrics_for_one_ligand(y_true, y_pred, k_values, rng))

    if not per_ligand:
        return {"n_ligands_evaluated": 0}

    aggregate = {"n_ligands_evaluated": len(per_ligand)}
    aggregate["mean_n_targets"] = float(np.mean([r["n_targets"] for r in per_ligand]))
    aggregate["mean_rank_of_best"] = float(np.mean([r["rank_of_best"] for r in per_ligand]))
    aggregate["mrr"] = float(np.mean([r["mrr"] for r in per_ligand]))
    for k in k_values:
        aggregate[f"hit@{k}"] = float(np.mean([r[f"hit@{k}"] for r in per_ligand]))
        aggregate[f"ndcg@{k}"] = float(np.nanmean([r[f"ndcg@{k}"] for r in per_ligand]))
    return aggregate
