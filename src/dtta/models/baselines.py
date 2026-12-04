"""Simple baselines. The recommender must beat these to be worth anything.

- GlobalMeanModel : predict the one training mean everywhere.
- LigandMeanModel : predict each ligand's own training mean (drug effect).
- TargetMeanModel : predict each target's own training mean (protein effect).
- BiasModel       : predict mu + ligand_bias + target_bias (both effects, the
                    strongest non-personalised baseline).

For an unseen ligand or target a model falls back to the global mean / zero bias.
"""
import numpy as np
import pandas as pd

from .base import BaseAffinityModel


def _means_in_index_order(train_df, key_column, index_ids):
    """Per-entity mean score, returned as an array aligned to `index_ids`."""
    means = train_df.groupby(key_column)["score"].mean()
    return np.array([means.get(entity, np.nan) for entity in index_ids], dtype=float)


class GlobalMeanModel(BaseAffinityModel):
    kind = "global_mean"

    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        return self

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return np.full(len(pairs_df), self.global_mean, dtype=float)

    def _get_state(self):
        return {}

    def _set_state(self, state):
        pass


class LigandMeanModel(BaseAffinityModel):
    kind = "ligand_mean"

    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        self.ligand_means = _means_in_index_order(train_df, "ligand_id", self.ligand_ids)
        return self

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        ligand_positions, _ = self._map_ids(pairs_df)
        safe = np.where(ligand_positions >= 0, ligand_positions, 0)
        values = self.ligand_means[safe]
        return np.where(ligand_positions >= 0, values, self.global_mean)

    def _get_state(self):
        return {"ligand_means": self.ligand_means}

    def _set_state(self, state):
        self.ligand_means = state["ligand_means"]


class TargetMeanModel(BaseAffinityModel):
    kind = "target_mean"

    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        self.target_means = _means_in_index_order(train_df, "target_id", self.target_ids)
        return self

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        _, target_positions = self._map_ids(pairs_df)
        safe = np.where(target_positions >= 0, target_positions, 0)
        values = self.target_means[safe]
        return np.where(target_positions >= 0, values, self.global_mean)

    def _get_state(self):
        return {"target_means": self.target_means}

    def _set_state(self, state):
        self.target_means = state["target_means"]


class BiasModel(BaseAffinityModel):
    """Predict mu + b_ligand + c_target.

    Biases are shrunk towards zero by a regularisation count so that entities
    with few observations do not get extreme biases:

        b_i = sum_over_i(score - mu) / (count_i + ligand_reg)
        c_j = sum_over_j(score - mu - b_i) / (count_j + target_reg)
    """
    kind = "bias"

    def __init__(self, dataset=None, score_name=None, ligand_reg=5.0, target_reg=5.0):
        super().__init__(dataset, score_name)
        self.ligand_reg = float(ligand_reg)
        self.target_reg = float(target_reg)

    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        mu = self.global_mean

        # Ligand bias from (score - mu).
        grouped_by_ligand = train_df.groupby("ligand_id")["score"]
        ligand_residual_sum = grouped_by_ligand.sum() - mu * grouped_by_ligand.size()
        ligand_count = grouped_by_ligand.size()
        ligand_bias = ligand_residual_sum / (ligand_count + self.ligand_reg)
        self.ligand_bias = np.array([ligand_bias.get(lid, 0.0) for lid in self.ligand_ids], dtype=float)

        # Target bias from the remaining residual (score - mu - b_i).
        ligand_position_of_row = train_df["ligand_id"].map(self.ligand_index).to_numpy()
        residual = train_df["score"].to_numpy() - mu - self.ligand_bias[ligand_position_of_row]
        residual_frame = pd.DataFrame({"target_id": train_df["target_id"].to_numpy(), "residual": residual})
        grouped_by_target = residual_frame.groupby("target_id")["residual"]
        target_bias = grouped_by_target.sum() / (grouped_by_target.size() + self.target_reg)
        self.target_bias = np.array([target_bias.get(tid, 0.0) for tid in self.target_ids], dtype=float)
        return self

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        ligand_positions, target_positions = self._map_ids(pairs_df)
        safe_ligand = np.where(ligand_positions >= 0, ligand_positions, 0)
        safe_target = np.where(target_positions >= 0, target_positions, 0)
        b = np.where(ligand_positions >= 0, self.ligand_bias[safe_ligand], 0.0)
        c = np.where(target_positions >= 0, self.target_bias[safe_target], 0.0)
        return self.global_mean + b + c

    def _get_state(self):
        return {"ligand_bias": self.ligand_bias, "target_bias": self.target_bias,
                "ligand_reg": np.array(self.ligand_reg), "target_reg": np.array(self.target_reg)}

    def _set_state(self, state):
        self.ligand_bias = state["ligand_bias"]
        self.target_bias = state["target_bias"]
        self.ligand_reg = float(state["ligand_reg"])
        self.target_reg = float(state["target_reg"])
