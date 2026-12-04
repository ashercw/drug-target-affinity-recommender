"""One place to control randomness.

Call set_seed() once at the top of a script or notebook. Use new_generator()
whenever a function needs its own random stream (e.g. shuffling a split), so the
randomness is explicit and reproducible rather than hidden in global state.
"""
import os
import random

import numpy as np

from .config import RANDOM_SEED


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python's `random` and NumPy's legacy global RNG.

    This makes any code that uses `random.*` or `np.random.*` reproducible.
    Prefer new_generator() for new code, but seeding the globals too means that
    library calls which reach for the global RNG also behave deterministically.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def new_generator(seed: int = RANDOM_SEED) -> np.random.Generator:
    """Return a fresh NumPy random Generator with a fixed seed.

    A Generator is preferred over the global np.random functions because the
    source of randomness is passed around explicitly, so two functions cannot
    accidentally interfere with each other's draws.
    """
    return np.random.default_rng(seed)
