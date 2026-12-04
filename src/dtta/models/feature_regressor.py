"""Feature-based regressor for cold targets (Task 3).

A gradient-boosted regressor is trained on [ligand fingerprint | target
composition] -> score. Because the inputs are chemistry and sequence (not IDs),
it can produce a different prediction for a cold target, which is exactly what
collaborative filtering cannot do.

The two switches `use_ligand` / `use_target` support the ablation: with target
features off the model cannot tell a ligand's cold targets apart (ranking becomes
chance, like the fallback); with them on it can.
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

from .base import BaseAffinityModel


class FeatureRegressorModel(BaseAffinityModel):
    kind = "feature_regressor"

    def __init__(self, dataset=None, score_name=None, ligand_bundle=None, target_bundle=None,
                 use_ligand=True, use_target=True, regressor=None,
                 max_iter=200, learning_rate=0.1, max_leaf_nodes=31, seed=42):
        super().__init__(dataset, score_name)
        # Distinct names from the base class's id-index maps, which fit() rebuilds.
        self.ligand_feature_matrix, self.ligand_feature_index = (ligand_bundle or (None, None))
        self.target_feature_matrix, self.target_feature_index = (target_bundle or (None, None))
        self.use_ligand = bool(use_ligand)
        self.use_target = bool(use_target)
        self.regressor = regressor or HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes, random_state=seed)

    def _features(self, pairs_df: pd.DataFrame) -> np.ndarray:
        blocks = []
        if self.use_ligand:
            ligand_rows = pairs_df["ligand_smiles_isomeric"].map(self.ligand_feature_index).to_numpy().astype(int)
            blocks.append(self.ligand_feature_matrix[ligand_rows])
        if self.use_target:
            target_rows = pairs_df["target_sequence"].map(self.target_feature_index).to_numpy().astype(int)
            blocks.append(self.target_feature_matrix[target_rows])
        return np.hstack(blocks).astype(np.float32)

    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        self.regressor.fit(self._features(train_df), train_df["score"].to_numpy(dtype=float))
        return self

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return self.regressor.predict(self._features(pairs_df))

    # Scikit-learn models are saved with joblib rather than .npz.
    def save(self, path):
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"regressor": self.regressor, "use_ligand": self.use_ligand,
                     "use_target": self.use_target, "dataset": self.dataset,
                     "score_name": self.score_name}, path)
        return path

    @classmethod
    def load(cls, path, ligand_bundle=None, target_bundle=None):
        blob = joblib.load(path)
        model = cls(dataset=blob["dataset"], score_name=blob["score_name"],
                    ligand_bundle=ligand_bundle, target_bundle=target_bundle,
                    use_ligand=blob["use_ligand"], use_target=blob["use_target"],
                    regressor=blob["regressor"])
        return model
