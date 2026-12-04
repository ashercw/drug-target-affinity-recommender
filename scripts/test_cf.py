"""M4 check: fit kNN CF and biased MF on the warm split, report MSE/CI on all
three parts, and confirm reload reproduces predictions exactly."""
import _path  # noqa: F401

import time
import numpy as np

from dtta import DATASETS
from dtta.config import SCORE_DISPLAY_NAME, SAVED_MODELS_DIR
from dtta.splits import load_warm_split
from dtta.metrics import mse, concordance_index
from dtta.models.knn_cf import LigandKNNModel
from dtta.models.mf import MatrixFactorisationModel


def report(model, parts):
    row = f"{model.kind:8s}"
    for name, part in parts.items():
        pred = model.predict(part)
        row += f"  | {name}: MSE={mse(part['score'], pred):.4f} CI={concordance_index(part['score'], pred):.4f}"
    return row


for dataset in DATASETS:
    pairs = load_warm_split(dataset)
    parts = {p: pairs[pairs["split"] == p] for p in ["train", "val", "test"]}
    train = parts["train"]
    print(f"\n=== {dataset.upper()} ({SCORE_DISPLAY_NAME[dataset]}) ===")

    for ModelClass in [LigandKNNModel, MatrixFactorisationModel]:
        model = ModelClass(dataset=dataset, score_name=SCORE_DISPLAY_NAME[dataset])
        t0 = time.time()
        model.fit(train)
        fit_time = time.time() - t0
        print(report(model, parts) + f"   [fit {fit_time:.1f}s]")

        # Reload exactness on the test part.
        pred = model.predict(parts["test"])
        path = model.save(SAVED_MODELS_DIR / f"_tmp_{dataset}_{model.kind}.npz")
        reloaded = ModelClass.load(path)
        assert np.allclose(pred, reloaded.predict(parts["test"]), equal_nan=True), "reload mismatch"
        path.unlink()

print("\nAll CF models fit, predict, and reload exactly.")
