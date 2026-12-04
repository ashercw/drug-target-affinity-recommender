"""M1: build and save the warm and cold-target splits for both datasets.

Run once from the project root:

    python3 scripts/make_splits.py

The split files land in data/splits/ and must not be regenerated afterwards.
"""
import _path  # noqa: F401

import pandas as pd

from dtta import DATASETS, set_seed, load_pairs
from dtta.config import RANDOM_SEED, SPLIT_DIR, RESULTS_DIR
from dtta.splits import (
    make_warm_split, save_warm_split, load_warm_split,
    make_cold_target_split, apply_cold_split, save_cold_split, load_cold_split,
    summarise_split,
)


def build_warm(dataset: str) -> dict:
    id_table = load_pairs(dataset, "id")
    warm = make_warm_split(id_table, seed=RANDOM_SEED)

    # Invariants.
    assert len(warm) == len(id_table), "warm split changed the number of pairs"
    assert warm["split"].isin(["train", "val", "test"]).all(), "unexpected split label"
    summary = summarise_split(warm, kind=f"{dataset}-warm")
    assert summary["val_ligands_not_in_train"] == 0, "a val ligand is missing from train"
    assert summary["val_targets_not_in_train"] == 0, "a val target is missing from train"
    assert summary["test_ligands_not_in_train"] == 0, "a test ligand is missing from train"
    assert summary["test_targets_not_in_train"] == 0, "a test target is missing from train"

    save_warm_split(dataset, warm)
    # Round-trip check: reload and confirm it covers every pair once.
    reloaded = load_warm_split(dataset)
    assert len(reloaded) == len(id_table)
    return summary


def build_cold(dataset: str) -> dict:
    id_table = load_pairs(dataset, "id")
    cold_sequences = make_cold_target_split(id_table, seed=RANDOM_SEED)
    labelled = apply_cold_split(id_table, cold_sequences)

    # Invariant: a sequence appears in exactly one split (no twin leakage).
    sequence_split_counts = labelled.groupby("target_sequence")["split"].nunique()
    assert (sequence_split_counts == 1).all(), "a target sequence leaked across splits"

    save_cold_split(dataset, cold_sequences)
    reloaded = load_cold_split(dataset)
    assert len(reloaded) == len(id_table)

    summary = summarise_split(labelled, kind=f"{dataset}-cold")
    # How many ligands have no training pair (can only fall back to global mean)?
    train_ligands = set(labelled.loc[labelled["split"] == "train", "ligand_id"])
    all_ligands = set(labelled["ligand_id"])
    summary["ligands_with_no_train_pair"] = len(all_ligands - train_ligands)
    summary["unique_sequences"] = int(labelled["target_sequence"].nunique())
    for part in ["train", "val", "test"]:
        summary[f"{part}_sequences"] = int(
            cold_sequences[cold_sequences["split"] == part].shape[0])
    return summary


def main() -> None:
    set_seed()
    warm_summaries, cold_summaries = [], []
    for dataset in DATASETS:
        warm_summaries.append(build_warm(dataset))
        cold_summaries.append(build_cold(dataset))

    warm_table = pd.DataFrame(warm_summaries)
    cold_table = pd.DataFrame(cold_summaries)

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n=== WARM SPLIT (Task 2) ===")
    print(warm_table[["kind", "total_pairs", "train_pairs", "val_pairs", "test_pairs",
                      "train_frac", "val_frac", "test_frac"]].to_string(index=False))

    print("\n=== COLD-TARGET SPLIT (Task 3) ===")
    print(cold_table[["kind", "total_pairs", "unique_sequences",
                      "train_sequences", "val_sequences", "test_sequences",
                      "train_pairs", "val_pairs", "test_pairs",
                      "test_targets_not_in_train", "ligands_with_no_train_pair"]].to_string(index=False))

    warm_table.to_csv(RESULTS_DIR / "warm_split_summary.csv", index=False)
    cold_table.to_csv(RESULTS_DIR / "cold_split_summary.csv", index=False)
    print(f"\nSplit files written to {SPLIT_DIR}")
    print(f"Summaries written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
