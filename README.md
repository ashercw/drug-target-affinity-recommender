# Drug–target affinity: recommender and cold-start models

Group project for SC4020 Data Analytics and Mining at Nanyang Technological University (NTU).

**The question:** given a drug compound, which protein targets (kinases) is it most likely to bind strongly? We treat this like a recommender system, with compounds as "users", proteins as "items" and measured binding strength as the "rating", on the two standard DeepDTA benchmarks:

| | DAVIS | KIBA |
|---|---|---|
| Compounds | 68 | 2,111 |
| Protein targets | 442 | 229 |
| Measured pairs | 30,056 (every pair) | 118,254 (24% of pairs) |
| Score | pKd | KIBA score |

The project has two parts:

1. **Warm split (Task 2).** Every compound and protein has some training data. Collaborative filtering (ligand-based k-nearest neighbours and biased matrix factorisation) predicts the missing scores and ranks targets for each compound.
2. **Cold targets (Task 3).** Whole proteins are held out, so collaborative filtering has nothing to go on and falls back to each compound's average. Two models use the molecules themselves instead: a similarity model that borrows scores from proteins with similar sequences, and a gradient-boosted regressor on Morgan fingerprints (compound) plus amino-acid and dipeptide composition (protein).

## Results at a glance

**Warm split**, test set (lower MSE is better; CI = concordance index; hit@5 = the compound's true best target is in the top 5):

| Model | DAVIS MSE | DAVIS CI | KIBA MSE | KIBA CI | KIBA hit@5 |
|---|---|---|---|---|---|
| Best baseline (global + compound + target bias) | 0.570 | 0.794 | 0.377 | 0.775 | 66% |
| k-NN collaborative filtering | 0.389 | 0.860 | 0.221 | **0.847** | 86% |
| Matrix factorisation | **0.281** | **0.885** | **0.209** | 0.843 | **87%** |
| *DeepDTA (deep learning, for reference)* | *0.261* | *0.878* | *0.194* | *0.863* | |

Matrix factorisation cuts test MSE by 51% (DAVIS) and 45% (KIBA) against the best baseline and comes close to the published deep-learning results with a far simpler model.

**Cold targets**, test set:

| Model | DAVIS MSE | DAVIS hit@5 | KIBA MSE | KIBA hit@5 |
|---|---|---|---|---|
| Collaborative filtering (falls back to compound average) | 0.527 | 5% | 0.409 | 41% |
| Sequence-similarity model | 0.528 | **48%** | 0.425 | 52% |
| Gradient-boosted regressor on molecular features | **0.475** | 26% | **0.384** | **56%** |

An ablation (`results/task3_metrics_*.csv`) confirms that the protein features do the work: with them removed, ranking falls back to the same level as the compound-average fallback.

![Model comparison](figures/fig_task2_model_comparison.png)
![Cold-target results](figures/fig_task3_coldtarget.png)

## Layout
```
data/processed/      cleaned DAVIS and KIBA tables (see README_data.txt)
data/splits/         fixed warm and cold-target splits (built once, seed 42)
src/dtta/            the project package: config, data loading, splits, metrics, features, models
scripts/             one runnable script per step, plus unit checks
saved_models/        fitted models (.npz and .joblib)
results/             metrics tables (CSV)
figures/             plots
```

## Setup
```bash
pip install -r requirements.txt
```
Scripts add `src/` to the path themselves (via `scripts/_path.py`), so no install step is needed. `scikit-learn` is pinned because the saved `.joblib` models only load reliably with the version that made them.

## Data
The cleaned ID-level tables in `data/processed/` are the only input the pipeline reads. They come from the DeepDTA benchmark files ([Öztürk et al., 2018](https://github.com/hkmztrk/DeepDTA)) and are gzipped to stay under GitHub's file-size limit; pandas reads them directly. `data/processed/README_data.txt` explains the columns, the two score scales and DAVIS censoring (about 70% of DAVIS scores are "at most 5", not exact values).

## Run order
```bash
python3 scripts/check_data.py     # verify the cleaned data loads
python3 scripts/make_splits.py    # build warm + cold-target splits (writes data/splits/)
python3 scripts/run_task2.py      # collaborative filtering: tune on validation, test once, case study
python3 scripts/run_task3.py      # cold-target experiments and ablation
python3 scripts/make_figures.py   # figures from the results tables
```
Unit checks (optional): `test_metrics.py`, `test_baselines.py`, `test_cf.py`, `test_features.py`. Results are written to `results/`, models to `saved_models/`. Everything uses seed 42 and is deterministic.

## Conventions
- Seed is 42 everywhere (`dtta.seeds`).
- IDs are read as text, and the two score scales (DAVIS pKd, KIBA score) are never pooled.
- Every model and baseline exposes `fit / predict / save / load`.
- Hyperparameters are chosen on the validation split only; the test split is used once per model.
