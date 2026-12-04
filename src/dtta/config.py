"""Project-wide paths and constants.

Everything that the rest of the code needs to know about *where files live* and
*what the datasets are* is collected here, so there are no magic strings spread
across the modules. Import this module instead of hard-coding paths.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Folder layout. PROJECT_ROOT is the folder that contains data/, src/, etc.
# This file lives at  <root>/src/dtta/config.py , so the root is three levels up.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"      # cleaned CSVs (gzipped)
SPLIT_DIR = DATA_DIR / "splits"             # split files we create in M1
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
FIGURE_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

# Make sure the folders we will write to exist.
for _folder in [SPLIT_DIR, SAVED_MODELS_DIR, FIGURE_DIR, RESULTS_DIR]:
    _folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
DATASETS = ("davis", "kiba")

# Human-readable name of the score column, per dataset. The two scales are
# different and must never be pooled or compared directly.
SCORE_DISPLAY_NAME = {"davis": "pKd", "kiba": "KIBA score"}

# DAVIS screening limit: Kd >= 10,000 nM was recorded as exactly pKd = 5.
# These rows carry is_censored = True and mean "true pKd <= 5", not "= 5".
DAVIS_CENSORED_PKD = 5.0

# One fixed seed for the whole project (seed 42, fixed once).
RANDOM_SEED = 42

# DeepDTA reference results (Ozturk et al., 2018), from the
# DeepDTA paper. Used only as context in the report, never as a target to tune to.
DEEPDTA_REFERENCE = {
    "davis": {"mse": 0.261, "ci": 0.878},
    "kiba": {"mse": 0.194, "ci": 0.863},
}
