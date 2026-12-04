"""Shared base class for every model and baseline.

The contract (every model, baselines included, exposes fit, predict, save and
load) is:

    model.fit(train_df)          train_df has columns ligand_id, target_id, score
    preds = model.predict(df)    returns a NumPy array aligned to df's rows
    model.save(path)             writes a .npz checkpoint
    Model.load(path)             rebuilds an identical model

`fit` is expected to call `self._build_index_maps(train_df)` so that ligand and
target IDs get stable integer positions; `predict` uses `self._map_ids(df)` to
turn a query table's IDs into those positions (with -1 for anything unseen).

Checkpoints are plain .npz: subclasses return their arrays from `_get_state` and
restore them in `_set_state`. IDs are stored as text arrays (no pickling), so the
files are safe and portable, and reloading reproduces predictions exactly.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


class BaseAffinityModel:
    kind = "base"

    def __init__(self, dataset: str = None, score_name: str = None):
        self.dataset = dataset
        self.score_name = score_name
        self.ligand_ids = None          # np.ndarray of str, position = index
        self.target_ids = None
        self.ligand_index = {}          # id -> int
        self.target_index = {}
        self.global_mean = 0.0

    # -- API the subclasses implement ---------------------------------------
    def fit(self, train_df: pd.DataFrame):
        raise NotImplementedError

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def _get_state(self) -> dict:
        """Return a dict of NumPy-saveable arrays/scalars specific to the model."""
        raise NotImplementedError

    def _set_state(self, state: dict) -> None:
        raise NotImplementedError

    # -- index helpers ------------------------------------------------------
    def _build_index_maps(self, train_df: pd.DataFrame) -> None:
        """Assign every training ligand and target a stable integer position."""
        self.ligand_ids = np.array(sorted(train_df["ligand_id"].unique()), dtype=str)
        self.target_ids = np.array(sorted(train_df["target_id"].unique()), dtype=str)
        self.ligand_index = {lid: i for i, lid in enumerate(self.ligand_ids)}
        self.target_index = {tid: j for j, tid in enumerate(self.target_ids)}
        self.global_mean = float(train_df["score"].mean())

    def _map_ids(self, pairs_df: pd.DataFrame):
        """Vectorised id -> position lookup; unseen ids map to -1."""
        ligand_positions = pairs_df["ligand_id"].map(self.ligand_index).to_numpy()
        target_positions = pairs_df["target_id"].map(self.target_index).to_numpy()
        ligand_positions = np.where(pd.isna(ligand_positions), -1, ligand_positions).astype(int)
        target_positions = np.where(pd.isna(target_positions), -1, target_positions).astype(int)
        return ligand_positions, target_positions

    # -- checkpointing ------------------------------------------------------
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"kind": self.kind, "dataset": self.dataset, "score_name": self.score_name,
                "global_mean": self.global_mean}
        arrays = {
            "__meta__": np.array(json.dumps(meta)),
            "ligand_ids": self.ligand_ids,
            "target_ids": self.target_ids,
        }
        arrays.update(self._get_state())
        np.savez(path, **arrays)
        # np.savez appends .npz if missing; return the real path.
        return path if path.suffix == ".npz" else path.with_suffix(".npz")

    @classmethod
    def load(cls, path):
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["__meta__"]))
        model = cls(dataset=meta["dataset"], score_name=meta["score_name"])
        model.global_mean = float(meta["global_mean"])
        model.ligand_ids = data["ligand_ids"].astype(str)
        model.target_ids = data["target_ids"].astype(str)
        model.ligand_index = {lid: i for i, lid in enumerate(model.ligand_ids)}
        model.target_index = {tid: j for j, tid in enumerate(model.target_ids)}
        state = {name: data[name] for name in data.files
                 if name not in ("__meta__", "ligand_ids", "target_ids")}
        model._set_state(state)
        return model
