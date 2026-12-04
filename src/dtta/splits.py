"""Train / validation / test splits.

Two different splits are built here and saved once to data/splits/ as committed
artifacts, so that every model is evaluated on exactly the same partition.

1. Warm split (Task 2). Observed pairs are divided 70/15/15. Every ligand and
   every target is guaranteed at least one training pair, so "all evaluation
   ligands and targets occur in training" holds. No pair is in two splits.

2. Cold-target split (Task 3). Whole *targets* are held out: ~15% of targets for
   validation and ~15% for test, with targets grouped by their exact amino-acid
   sequence so that no held-out target has a sequence twin left in training.
   All ligands stay in training.

The split is stored as a plain label per row/sequence, which is easy to inspect
and join back onto the score tables.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SPLIT_DIR, RANDOM_SEED
from .io import load_pairs


# ---------------------------------------------------------------------------
# Warm split (Task 2)
# ---------------------------------------------------------------------------
def make_warm_split(id_table: pd.DataFrame, seed: int = RANDOM_SEED,
                    fractions=(0.70, 0.15, 0.15)) -> pd.DataFrame:
    """Return the id_table with an added 'split' column in {train, val, test}.

    Method:
      1. Reserve one random pair of every ligand, and one of every target that is
         not yet covered, into train. This is the coverage guarantee.
      2. Shuffle the remaining pairs and hand them out so the overall train share
         reaches `fractions[0]`, then validation, then test.
    """
    train_fraction, validation_fraction, _ = fractions
    rng = np.random.default_rng(seed)

    pairs = id_table.reset_index(drop=True)
    number_of_pairs = len(pairs)

    # Positional row indices grouped by each ligand and by each target.
    rows_per_ligand = pairs.groupby("ligand_id").indices
    rows_per_target = pairs.groupby("target_id").indices

    reserved_for_train = np.zeros(number_of_pairs, dtype=bool)

    # Every ligand contributes one training pair.
    for rows in rows_per_ligand.values():
        reserved_for_train[rng.choice(rows)] = True

    # Every target not already covered contributes one training pair.
    for rows in rows_per_target.values():
        if not reserved_for_train[rows].any():
            reserved_for_train[rng.choice(rows)] = True

    number_reserved = int(reserved_for_train.sum())

    # Target counts for the whole dataset.
    target_train_count = round(train_fraction * number_of_pairs)
    target_validation_count = round(validation_fraction * number_of_pairs)

    # How many more train pairs we still need after the reserved ones.
    extra_train_needed = max(0, target_train_count - number_reserved)

    remaining_positions = np.where(~reserved_for_train)[0]
    rng.shuffle(remaining_positions)

    train_positions = remaining_positions[:extra_train_needed]
    validation_positions = remaining_positions[extra_train_needed:extra_train_needed + target_validation_count]
    test_positions = remaining_positions[extra_train_needed + target_validation_count:]

    split_label = np.empty(number_of_pairs, dtype=object)
    split_label[reserved_for_train] = "train"
    split_label[train_positions] = "train"
    split_label[validation_positions] = "val"
    split_label[test_positions] = "test"

    result = pairs.copy()
    result["split"] = split_label
    return result


# ---------------------------------------------------------------------------
# Cold-target split (Task 3)
# ---------------------------------------------------------------------------
def make_cold_target_split(id_table: pd.DataFrame, seed: int = RANDOM_SEED,
                           fractions=(0.70, 0.15, 0.15)) -> pd.DataFrame:
    """Return a table [target_sequence, split] assigning whole sequences to splits.

    Targets that share an identical amino-acid sequence are always placed in the
    same split, so a held-out target can never have an exact sequence twin in
    training. Splitting is done over unique sequences, not pairs.
    """
    train_fraction, validation_fraction, _ = fractions
    rng = np.random.default_rng(seed)

    unique_sequences = np.array(sorted(id_table["target_sequence"].unique()), dtype=object)
    rng.shuffle(unique_sequences)

    number_of_sequences = len(unique_sequences)
    number_train = round(train_fraction * number_of_sequences)
    number_validation = round(validation_fraction * number_of_sequences)

    split_label = np.empty(number_of_sequences, dtype=object)
    split_label[:number_train] = "train"
    split_label[number_train:number_train + number_validation] = "val"
    split_label[number_train + number_validation:] = "test"

    return pd.DataFrame({"target_sequence": unique_sequences, "split": split_label})


def apply_cold_split(id_table: pd.DataFrame, cold_split: pd.DataFrame) -> pd.DataFrame:
    """Attach the cold-target split label to every pair by its target sequence."""
    merged = id_table.merge(cold_split, on="target_sequence", how="left")
    if merged["split"].isna().any():
        raise ValueError("Some target sequences had no split label; the split is incomplete.")
    return merged


# ---------------------------------------------------------------------------
# Saving / loading split artifacts
# ---------------------------------------------------------------------------
def save_warm_split(dataset: str, warm_split: pd.DataFrame, split_dir: Path = SPLIT_DIR) -> Path:
    path = Path(split_dir) / f"{dataset}_warm_split.csv"
    warm_split[["ligand_id", "target_id", "split"]].to_csv(path, index=False)
    return path


def save_cold_split(dataset: str, cold_split: pd.DataFrame, split_dir: Path = SPLIT_DIR) -> Path:
    path = Path(split_dir) / f"{dataset}_cold_target_split.csv"
    cold_split.to_csv(path, index=False)
    return path


def load_warm_split(dataset: str, split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    """Load the committed warm split and merge the scores back on.

    Returns the id-level table with ligand_id, target_id, score, is_censored and
    a 'split' column, ready for any model to consume.
    """
    path = Path(split_dir) / f"{dataset}_warm_split.csv"
    split = pd.read_csv(path, dtype={"ligand_id": str, "target_id": str})
    scores = load_pairs(dataset, "id")
    merged = scores.merge(split, on=["ligand_id", "target_id"], how="inner")
    if len(merged) != len(scores):
        raise ValueError("Warm split does not cover every observed pair exactly once.")
    return merged


def load_cold_split(dataset: str, split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    """Load the committed cold-target split and attach it to the id-level pairs."""
    path = Path(split_dir) / f"{dataset}_cold_target_split.csv"
    cold_split = pd.read_csv(path)
    return apply_cold_split(load_pairs(dataset, "id"), cold_split)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def summarise_split(labelled_pairs: pd.DataFrame, kind: str) -> dict:
    """Counts and coverage checks for a labelled pair table."""
    counts = labelled_pairs["split"].value_counts()
    total = len(labelled_pairs)

    train_ligands = set(labelled_pairs.loc[labelled_pairs["split"] == "train", "ligand_id"])
    train_targets = set(labelled_pairs.loc[labelled_pairs["split"] == "train", "target_id"])

    summary = {"kind": kind, "total_pairs": total}
    for part in ["train", "val", "test"]:
        n = int(counts.get(part, 0))
        summary[f"{part}_pairs"] = n
        summary[f"{part}_frac"] = n / total

    # Coverage: do evaluation ligands/targets appear in training?
    for part in ["val", "test"]:
        part_rows = labelled_pairs[labelled_pairs["split"] == part]
        ligands_outside = set(part_rows["ligand_id"]) - train_ligands
        targets_outside = set(part_rows["target_id"]) - train_targets
        summary[f"{part}_ligands_not_in_train"] = len(ligands_outside)
        summary[f"{part}_targets_not_in_train"] = len(targets_outside)

    return summary
