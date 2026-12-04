"""Guilt-by-association similarity model for cold targets (Task 3).

A cold target has no training scores, so collaborative filtering can only fall
back to the ligand mean. This model instead borrows scores from *training targets
whose sequence is most similar to the cold target*: if a ligand bound the similar
training kinases strongly, it is predicted to bind the new one strongly too. This
is the guilt-by-association idea behind the MixingDTA reference.

    r_hat(i, t) = ( sum_s sim(t, s) * r(i, s) ) / ( sum_s sim(t, s) )

over the top-k training targets s (by sequence similarity) that ligand i was
measured on. Sequence similarity is cosine similarity between the targets'
amino-acid/dipeptide composition vectors. Falls back to the ligand's training
mean when the ligand has no score on any similar training target.
"""
import numpy as np
import pandas as pd

from .base import BaseAffinityModel


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.sqrt((matrix ** 2).sum(axis=1, keepdims=True))
    return matrix / np.where(norms > 0, norms, 1.0)


class SimilarityGBAModel(BaseAffinityModel):
    kind = "similarity_gba"

    def __init__(self, dataset=None, score_name=None, k=10,
                 target_feature_matrix=None, target_feature_index=None):
        super().__init__(dataset, score_name)
        self.k = int(k)
        # Feature cache over ALL sequences (train + cold); label-free, so no leakage.
        self.target_feature_matrix = target_feature_matrix
        self.target_feature_index = target_feature_index

    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        n_lig, n_tgt = len(self.ligand_ids), len(self.target_ids)

        ligand_position = train_df["ligand_id"].map(self.ligand_index).to_numpy()
        target_position = train_df["target_id"].map(self.target_index).to_numpy()
        matrix = np.full((n_lig, n_tgt), np.nan)
        matrix[ligand_position, target_position] = train_df["score"].to_numpy()
        self.train_matrix = matrix
        self.observed_train = ~np.isnan(matrix)
        self.ligand_mean = np.where(self.observed_train.any(axis=1),
                                    np.nanmean(matrix, axis=1), self.global_mean)

        # Normalised feature vector of each training target (by its sequence).
        sequence_of_target = (train_df[["target_id", "target_sequence"]]
                              .drop_duplicates().set_index("target_id")["target_sequence"])
        train_feature_rows = np.array(
            [self.target_feature_index[sequence_of_target[tid]] for tid in self.target_ids])
        self.train_target_features = _normalise_rows(self.target_feature_matrix[train_feature_rows])
        return self

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        ligand_position, _ = self._map_ids(pairs_df)
        safe_ligand = np.where(ligand_position >= 0, ligand_position, 0)
        prediction = np.where(ligand_position >= 0,
                              self.ligand_mean[safe_ligand], self.global_mean)

        sequences = pairs_df["target_sequence"].to_numpy()
        for sequence in np.unique(sequences):
            if sequence not in self.target_feature_index:
                continue
            rows = np.where(sequences == sequence)[0]
            known = ligand_position[rows] >= 0
            query_rows = rows[known]
            query_ligands = ligand_position[query_rows]
            if query_ligands.size == 0:
                continue

            # Cosine similarity of this cold target to every training target.
            feature = self.target_feature_matrix[self.target_feature_index[sequence]]
            feature = feature / (np.linalg.norm(feature) or 1.0)
            similarity_to_train = self.train_target_features @ feature          # (n_tgt,)

            scores_for_ligands = self.train_matrix[query_ligands]               # (q, n_tgt) with NaN
            observed = self.observed_train[query_ligands]
            usable = observed & (similarity_to_train[None, :] > 0)
            similarity_block = np.where(usable, similarity_to_train[None, :], 0.0)

            if self.train_matrix.shape[1] > self.k:
                top = np.argpartition(-similarity_block, self.k, axis=1)[:, :self.k]
                similarity_top = np.take_along_axis(similarity_block, top, axis=1)
                score_top = np.take_along_axis(np.nan_to_num(scores_for_ligands), top, axis=1)
            else:
                similarity_top = similarity_block
                score_top = np.nan_to_num(scores_for_ligands)

            weight_sum = similarity_top.sum(axis=1)
            weighted = (similarity_top * score_top).sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                borrowed = np.where(weight_sum > 0, weighted / weight_sum,
                                    self.ligand_mean[query_ligands])
            prediction[query_rows] = borrowed

        return prediction

    def _get_state(self):
        return {"train_matrix": self.train_matrix, "train_target_features": self.train_target_features,
                "ligand_mean": self.ligand_mean, "k": np.array(self.k)}

    def _set_state(self, state):
        self.train_matrix = state["train_matrix"]
        self.observed_train = ~np.isnan(self.train_matrix)
        self.train_target_features = state["train_target_features"]
        self.ligand_mean = state["ligand_mean"]
        self.k = int(state["k"])
