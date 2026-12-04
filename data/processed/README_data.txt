CLEANED DAVIS AND KIBA DATASETS

Source: DeepDTA benchmark files (Ozturk et al., 2018), https://github.com/hkmztrk/DeepDTA
Produced by: the data-cleaning and EDA notebook (drug_target_eda.ipynb, not
included in this repository).


FILES

davis_pairs_by_id.csv.gz      30,056 rows, one per (ligand_id, target_id)
kiba_pairs_by_id.csv.gz       118,254 rows, one per (ligand_id, target_id)
davis_pairs_by_sequence.csv   25,772 rows, one per (isomeric SMILES, sequence)
kiba_pairs_by_sequence.csv    118,254 rows, one per (isomeric SMILES, sequence)

The ID-level files are gzipped to stay under GitHub's file-size limit; pandas
reads them directly. The sequence-level files are not included (the pipeline
does not use them).

Use the ID-level files for ID-based collaborative filtering.
Use the sequence-level files for models that take SMILES and sequences as input.


SCORES (higher = stronger binding in both datasets)

DAVIS: score = pKd = 9 - log10(Kd in nM)
KIBA:  score = the supplied KIBA score, used as given.

The two scores are on different scales. Never pool or compare raw scores
across the two datasets.


IMPORTANT FLAGS

is_censored (DAVIS): True if Kd >= 10,000 nM, i.e. pKd = 5. The true pKd is
5 or lower, not exactly 5. About 70% of DAVIS pairs are censored, so report
evaluation metrics on uncensored pairs as well as on all pairs.

KIBA pairs that do not appear in the files were never measured. A missing
pair does NOT mean "does not bind".


SEQUENCE-LEVEL FILES ONLY

Rows with the same (SMILES, sequence) were merged by averaging their scores.
In DAVIS this merges mutant forms of the same kinase (e.g. 15 ABL1 variants),
which can bind differently. In KIBA no rows were merged.

score_std              spread of the merged scores (0 if only one row)
number_of_raw_rows     how many rows were merged into this one
is_partially_censored  some but not all merged rows were censored; the score
                       is then an upper bound on the true mean


LOADING

Read the ID columns as text. Otherwise DAVIS ligand IDs (PubChem numbers)
are read as integers and joins against string IDs fail silently:

    pd.read_csv("davis_pairs_by_id.csv.gz", dtype={"ligand_id": str, "target_id": str})