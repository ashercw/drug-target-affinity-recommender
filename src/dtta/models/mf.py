"""Biased matrix factorisation.

Each prediction is

    r_hat(i, j) = mu + b_i + c_j + u_i . v_j

where mu is the global training mean, b_i and c_j are ligand and target biases,
and u_i, v_j are k-dimensional latent factor vectors. The factors let the model
learn *which* targets a ligand prefers, beyond the overall level set by the
biases.

Fitting minimises regularised squared error on the observed training pairs by
mini-batch gradient descent. Gradients are scattered back to the touched rows
with np.add.at, so a whole batch updates at once.
"""
import numpy as np
import pandas as pd

from .base import BaseAffinityModel


class MatrixFactorisationModel(BaseAffinityModel):
    kind = "mf"

    def __init__(self, dataset=None, score_name=None, n_factors=20, learning_rate=0.01,
                 regularisation=0.05, n_epochs=40, batch_size=512, seed=42):
        super().__init__(dataset, score_name)
        self.n_factors = int(n_factors)
        self.learning_rate = float(learning_rate)
        self.regularisation = float(regularisation)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

    def fit(self, train_df: pd.DataFrame):
        self._build_index_maps(train_df)
        rng = np.random.default_rng(self.seed)

        ligand = train_df["ligand_id"].map(self.ligand_index).to_numpy()
        target = train_df["target_id"].map(self.target_index).to_numpy()
        score = train_df["score"].to_numpy(dtype=float)
        number_of_pairs = len(score)

        mu = self.global_mean
        n_lig, n_tgt, k = len(self.ligand_ids), len(self.target_ids), self.n_factors

        # Small random factors; zero biases.
        scale = 0.1
        U = rng.normal(0.0, scale, size=(n_lig, k))
        V = rng.normal(0.0, scale, size=(n_tgt, k))
        b = np.zeros(n_lig)
        c = np.zeros(n_tgt)

        lr, reg = self.learning_rate, self.regularisation
        order = np.arange(number_of_pairs)

        for epoch in range(self.n_epochs):
            rng.shuffle(order)
            for start in range(0, number_of_pairs, self.batch_size):
                rows = order[start:start + self.batch_size]
                i, j, r = ligand[rows], target[rows], score[rows]

                prediction = mu + b[i] + c[j] + np.einsum("bk,bk->b", U[i], V[j])
                error = r - prediction

                # Bias updates.
                np.add.at(b, i, lr * (error - reg * b[i]))
                np.add.at(c, j, lr * (error - reg * c[j]))

                # Factor updates (use pre-update U[i], V[j] consistently).
                factor_update_U = lr * (error[:, None] * V[j] - reg * U[i])
                factor_update_V = lr * (error[:, None] * U[i] - reg * V[j])
                np.add.at(U, i, factor_update_U)
                np.add.at(V, j, factor_update_V)

        self.ligand_bias, self.target_bias = b, c
        self.ligand_factors, self.target_factors = U, V
        return self

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        ligand_position, target_position = self._map_ids(pairs_df)
        safe_ligand = np.where(ligand_position >= 0, ligand_position, 0)
        safe_target = np.where(target_position >= 0, target_position, 0)

        b = np.where(ligand_position >= 0, self.ligand_bias[safe_ligand], 0.0)
        c = np.where(target_position >= 0, self.target_bias[safe_target], 0.0)

        # Dot product of factors, zero when either side is unseen.
        dot = np.einsum("bk,bk->b", self.ligand_factors[safe_ligand], self.target_factors[safe_target])
        both_known = (ligand_position >= 0) & (target_position >= 0)
        dot = np.where(both_known, dot, 0.0)

        return self.global_mean + b + c + dot

    def _get_state(self):
        return {"ligand_bias": self.ligand_bias, "target_bias": self.target_bias,
                "ligand_factors": self.ligand_factors, "target_factors": self.target_factors,
                "n_factors": np.array(self.n_factors)}

    def _set_state(self, state):
        self.ligand_bias = state["ligand_bias"]
        self.target_bias = state["target_bias"]
        self.ligand_factors = state["ligand_factors"]
        self.target_factors = state["target_factors"]
        self.n_factors = int(state["n_factors"])
