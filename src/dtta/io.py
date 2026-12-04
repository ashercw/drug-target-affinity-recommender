"""Loading the cleaned DAVIS and KIBA datasets.

This is the single door through which every later module reads the data, so the
loading rules (read IDs as text, keep censoring flags, never pool the two score
scales) are enforced in exactly one place.

The cleaning step exports two identity levels, used by different tasks:

  level="id"        one row per (ligand_id, target_id).
                    Input for ID-based collaborative filtering (Task 2).

  level="sequence"  one row per (isomeric SMILES, amino-acid sequence), with
                    repeated pairs averaged. Input for sequence/feature models
                    (Task 3).
"""
from pathlib import Path

import pandas as pd

from .config import PROCESSED_DIR, DATASETS

# Columns we expect in each file, used to fail loudly if a wrong file is loaded.
ID_LEVEL_COLUMNS = [
    "ligand_id", "target_id", "ligand_smiles_isomeric", "ligand_smiles_canonical",
    "target_sequence", "score", "is_censored",
]
SEQUENCE_LEVEL_COLUMNS = [
    "ligand_smiles_isomeric", "target_sequence", "score", "score_std",
    "number_of_raw_rows", "number_of_original_target_ids", "number_of_original_ligand_ids",
    "is_censored", "is_partially_censored", "censored_fraction",
]


def _file_name(dataset: str, level: str) -> str:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if level == "id":
        return f"{dataset}_pairs_by_id.csv.gz"
    if level == "sequence":
        return f"{dataset}_pairs_by_sequence.csv"
    raise ValueError(f"level must be 'id' or 'sequence', got {level!r}")


def load_pairs(dataset: str, level: str = "id", processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load one cleaned table as a pandas DataFrame.

    IDs are read as strings on purpose: DAVIS ligand IDs are PubChem numbers and
    would otherwise be parsed as integers, which makes later string joins fail
    silently (noted in the data README).
    """
    path = Path(processed_dir) / _file_name(dataset, level)
    if not path.exists():
        raise FileNotFoundError(
            f"Expected cleaned file at {path}. Put the cleaned data files in "
            f"{processed_dir} (see data/processed/README_data.txt)."
        )

    # Only the id-level file has ID columns to force to string.
    dtype = {"ligand_id": str, "target_id": str} if level == "id" else None
    table = pd.read_csv(path, dtype=dtype)

    expected = ID_LEVEL_COLUMNS if level == "id" else SEQUENCE_LEVEL_COLUMNS
    missing = [c for c in expected if c not in table.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")

    return table


def unique_entities(id_level_table: pd.DataFrame):
    """Return the sorted unique ligand IDs and target IDs of an id-level table.

    Sorting gives a stable, reproducible order. Later modules turn these lists
    into fixed integer indices so that train/validation/test share the same
    ligand and target numbering.
    """
    ligand_ids = sorted(id_level_table["ligand_id"].unique())
    target_ids = sorted(id_level_table["target_id"].unique())
    return ligand_ids, target_ids


def describe(dataset: str, processed_dir: Path = PROCESSED_DIR) -> dict:
    """A few headline numbers for one dataset, used by the data-check script."""
    table = load_pairs(dataset, "id", processed_dir)
    ligand_ids, target_ids = unique_entities(table)
    number_of_positions = len(ligand_ids) * len(target_ids)
    return {
        "dataset": dataset,
        "ligands": len(ligand_ids),
        "targets": len(target_ids),
        "observed_pairs": len(table),
        "density": len(table) / number_of_positions,
        "score_min": float(table["score"].min()),
        "score_median": float(table["score"].median()),
        "score_max": float(table["score"].max()),
        "censored_fraction": float(table["is_censored"].mean()),
    }
