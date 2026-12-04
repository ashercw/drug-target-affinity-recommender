"""M2 check: confirm the fast CI equals the brute-force CI (including on tied
data like DAVIS), and that ranking metrics behave on known inputs."""
import _path  # noqa: F401

import numpy as np

from dtta.metrics import (
    mse, concordance_index, concordance_index_bruteforce,
    rank_by_prediction, ranking_metrics_for_one_ligand,
)

rng = np.random.default_rng(0)

# --- CI: extreme cases ------------------------------------------------------
assert concordance_index([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0, "perfect order -> CI 1"
assert concordance_index([1, 2, 3, 4], [4, 3, 2, 1]) == 0.0, "reversed order -> CI 0"

# --- CI: fast vs brute force on random data, with and without heavy ties ----
print("fast-vs-brute CI agreement:")
for trial in range(5):
    n = rng.integers(30, 120)
    y_true = rng.normal(size=n)
    y_pred = y_true + rng.normal(scale=1.5, size=n)         # correlated
    fast = concordance_index(y_true, y_pred)
    brute = concordance_index_bruteforce(y_true, y_pred)
    assert abs(fast - brute) < 1e-9, f"mismatch {fast} vs {brute}"

# DAVIS-like: ~70% of true values tied at 5, predictions noisy.
for trial in range(5):
    n = 200
    y_true = np.where(rng.random(n) < 0.7, 5.0, 5.0 + rng.random(n) * 5)
    y_pred = y_true + rng.normal(scale=1.0, size=n)
    tie_mask = rng.random(n) < 0.1
    y_pred[tie_mask] = np.round(y_pred[tie_mask])          # inject some predicted ties
    fast = concordance_index(y_true, y_pred)
    brute = concordance_index_bruteforce(y_true, y_pred)
    assert abs(fast - brute) < 1e-9, f"tied mismatch {fast} vs {brute}"
    print(f"  tied trial {trial}: fast={fast:.6f} brute={brute:.6f}  OK")

# --- ranking metrics on a hand example -------------------------------------
# True best is target index 2 (score 9). A predictor that ranks it first:
y_true = np.array([5, 6, 9, 7, 5, 8], dtype=float)
good_pred = np.array([0.1, 0.5, 9.9, 0.6, 0.0, 0.7])   # best clearly on top
m = ranking_metrics_for_one_ligand(y_true, good_pred, k_values=(1, 5), rng=rng)
assert m["rank_of_best"] == 1 and m["hit@1"] == 1.0 and abs(m["ndcg@1"] - 1.0) < 1e-9
print("\ngood predictor:", {k: round(v, 3) for k, v in m.items()})

# A constant predictor: best lands at a random rank, hit@1 ~ 1/6 in expectation.
const_pred = np.ones(6)
hits = [ranking_metrics_for_one_ligand(y_true, const_pred, (1, 5), rng)["hit@1"]
        for _ in range(6000)]
print(f"constant predictor mean hit@1 = {np.mean(hits):.3f}  (expected ~{1/6:.3f})")
assert 0.12 < np.mean(hits) < 0.21

print("\nMSE sanity:", mse([1, 2, 3], [1, 2, 4]), "(expected 0.333)")
print("\nAll M2 metric checks passed.")
