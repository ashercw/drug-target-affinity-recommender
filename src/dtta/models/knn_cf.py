"""Ligand-based k-nearest-neighbour collaborative filtering.

Idea: to predict ligand i's score on target j, look at *other ligands that were
measured on target j* and whose binding profile is most similar to ligand i, and
take a similarity-weighted average of their (mean-centred) scores.

Similarity is adjusted cosine between ligand rows: each ligand's scores are
centred by that ligand's own mean, then cosine similarity is taken over the
targets the two ligands share. Pairs that share fewer than `min_overlap` targets
get zero similarity, because a correlation from one or two shared targets is
noise. If a ligand has no usable neighbour on a target, the prediction falls back
to the ligand's own training mean.

Prediction:
    r_hat(i, j) = mean_i + ( sum_n S(i,n) * (r(n,j) - mean_n) ) / ( sum_n |S(i,n)| )
over the top-k neighbours n (positive similarity) that were measured on target j.
"""
import numpy as np
import pandas as pd

from .base import BaseAffinityModel


class LigandKNNModel(BaseAffinityModel):
    kind = "knn_cf"

    def __init__(self, dataset=None, score_name=None, k=20, min_overlap=5):
        super().__init__(dataset, score_name)
        self.k = int(k)
        self.min_overlap = int(min_overlap)

    # -- fitting ------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        number_of_ligands = len(self.ligand_ids)
        number_of_targets = len(self.target_ids)

        ligand_position = train_df["ligand_id"].map(self.ligand_index).to_numpy()
        target_position = train_df["target_id"].map(self.target_index).to_numpy()

        matrix = np.full((number_of_ligands, number_of_targets), np.nan)
        matrix[ligand_position, target_position] = train_df["score"].to_numpy()
        self.train_matrix = matrix
        self._prepare_similarity()
        return self

    def _prepare_similarity(self):
        """Recompute everything that predictions need from self.train_matrix.

        Kept separate from fit() so that loading a checkpoint (which restores only
        the matrix and hyper-parameters) reproduces the similarity exactly.
        """
        matrix = self.train_matrix
        observed = ~np.isnan(matrix)
        self.observed_mask = observed

        # Each ligand's mean over its observed targets.
        self.ligand_mean = np.where(observed.any(axis=1),
                                    np.nanmean(np.where(observed, matrix, np.nan), axis=1),
                                    self.global_mean)

        # Mean-centred matrix, zero where unobserved.
        centred = np.where(observed, matrix - self.ligand_mean[:, None], 0.0)
        self.centred_matrix = centred

        # Adjusted cosine similarity between ligand rows.
        norms = np.sqrt((centred ** 2).sum(axis=1))
        numerator = centred @ centred.T
        denominator = np.outer(norms, norms)
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = np.where(denominator > 0, numerator / denominator, 0.0)
        np.fill_diagonal(similarity, 0.0)

        # Zero out pairs that share too few targets.
        overlap = observed.astype(float) @ observed.astype(float).T
        similarity[overlap < self.min_overlap] = 0.0
        self.similarity = similarity

    # -- prediction ---------------------------------------------------------
    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        ligand_position, target_position = self._map_ids(pairs_df)

        # Default prediction: ligand mean if the ligand is known, else global mean.
        safe_ligand = np.where(ligand_position >= 0, ligand_position, 0)
        prediction = np.where(ligand_position >= 0,
                              self.ligand_mean[safe_ligand], self.global_mean)

        # Work target by target so each target's observers are gathered once.
        for target in np.unique(target_position):
            if target < 0:
                continue
            rows_for_target = np.where(target_position == target)[0]
            known = ligand_position[rows_for_target] >= 0
            query_rows = rows_for_target[known]
            query_ligands = ligand_position[query_rows]
            if query_ligands.size == 0:
                continue

            observers = np.where(self.observed_mask[:, target])[0]
            if observers.size == 0:
                continue  # no neighbour measured this target -> keep ligand mean

            neighbour_centred = self.centred_matrix[observers, target]   # (p,)
            similarity_block = self.similarity[np.ix_(query_ligands, observers)]  # (q, p)
            similarity_block = np.where(similarity_block > 0, similarity_block, 0.0)

            # Keep only the top-k neighbours per query ligand.
            if observers.size > self.k:
                top_k_columns = np.argpartition(-similarity_block, self.k, axis=1)[:, :self.k]
                similarity_top = np.take_along_axis(similarity_block, top_k_columns, axis=1)
                centred_top = neighbour_centred[top_k_columns]
            else:
                similarity_top = similarity_block
                centred_top = np.broadcast_to(neighbour_centred, similarity_block.shape)

            weight_sum = similarity_top.sum(axis=1)
            weighted = (similarity_top * centred_top).sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                offset = np.where(weight_sum > 0, weighted / weight_sum, 0.0)
            prediction[query_rows] = self.ligand_mean[query_ligands] + offset

        return prediction

    def neighbour_counts(self, pairs_df: pd.DataFrame) -> np.ndarray:
        """Per row: how many positive-similarity neighbours were measured on the
        target. A count of 0 means the prediction fell back to the ligand mean
        (the kNN model added nothing beyond a baseline for that pair)."""
        ligand_position, target_position = self._map_ids(pairs_df)
        counts = np.zeros(len(pairs_df), dtype=int)
        for target in np.unique(target_position):
            if target < 0:
                continue
            rows_for_target = np.where(target_position == target)[0]
            known = ligand_position[rows_for_target] >= 0
            query_rows = rows_for_target[known]
            query_ligands = ligand_position[query_rows]
            if query_ligands.size == 0:
                continue
            observers = np.where(self.observed_mask[:, target])[0]
            if observers.size == 0:
                continue
            similarity_block = self.similarity[np.ix_(query_ligands, observers)]
            usable = (similarity_block > 0).sum(axis=1)
            counts[query_rows] = np.minimum(usable, self.k)
        return counts

    # -- checkpoint ---------------------------------------------------------
    def _get_state(self):
        return {"train_matrix": self.train_matrix,
                "k": np.array(self.k), "min_overlap": np.array(self.min_overlap)}

    def _set_state(self, state):
        self.k = int(state["k"])
        self.min_overlap = int(state["min_overlap"])
        self.train_matrix = state["train_matrix"]
        self._prepare_similarity()
