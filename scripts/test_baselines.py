"""M3 check: fit each baseline on the real warm train split, report test MSE/CI,
and confirm that saving then reloading reproduces predictions exactly."""
import _path  # noqa: F401

import numpy as np

from dtta import DATASETS
from dtta.config import SCORE_DISPLAY_NAME, SAVED_MODELS_DIR
from dtta.splits import load_warm_split
from dtta.metrics import mse, concordance_index
from dtta.models.baselines import GlobalMeanModel, LigandMeanModel, TargetMeanModel, BiasModel

BASELINES = [GlobalMeanModel, LigandMeanModel, TargetMeanModel, BiasModel]

for dataset in DATASETS:
    pairs = load_warm_split(dataset)
    train = pairs[pairs["split"] == "train"]
    test = pairs[pairs["split"] == "test"]
    print(f"\n=== {dataset.upper()} ({SCORE_DISPLAY_NAME[dataset]}) "
          f"train={len(train)} test={len(test)} ===")
    print(f"{'model':14s} {'test MSE':>9s} {'test CI':>8s}")

    for ModelClass in BASELINES:
        model = ModelClass(dataset=dataset, score_name=SCORE_DISPLAY_NAME[dataset])
        model.fit(train)
        pred = model.predict(test)
        print(f"{model.kind:14s} {mse(test['score'], pred):9.4f} {concordance_index(test['score'], pred):8.4f}")

        # save / load exactness
        path = model.save(SAVED_MODELS_DIR / f"_tmp_{dataset}_{model.kind}.npz")
        reloaded = ModelClass.load(path)
        pred_reloaded = reloaded.predict(test)
        assert np.allclose(pred, pred_reloaded, equal_nan=True), f"{model.kind} reload mismatch"
        path.unlink()  # clean up temporary checkpoint

print("\nAll baselines fit, predict, and reload exactly.")
