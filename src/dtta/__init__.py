"""dtta — Drug-Target Affinity recommender project (SC4020 Project 2).

Core helpers are re-exported here so callers can write, e.g.

    from dtta import load_pairs, set_seed
"""
from .config import DATASETS, SCORE_DISPLAY_NAME, RANDOM_SEED, DEEPDTA_REFERENCE
from .seeds import set_seed, new_generator
from .io import load_pairs, unique_entities, describe

__all__ = [
    "DATASETS", "SCORE_DISPLAY_NAME", "RANDOM_SEED", "DEEPDTA_REFERENCE",
    "set_seed", "new_generator",
    "load_pairs", "unique_entities", "describe",
]
