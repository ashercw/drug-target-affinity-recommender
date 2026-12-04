"""M6 check: fingerprints and sequence descriptors on known inputs, then build
features for every unique ligand and target in both datasets."""
import _path  # noqa: F401

import time
import numpy as np

from dtta import DATASETS, load_pairs
from dtta.features import (
    morgan_fingerprint, amino_acid_composition, dipeptide_composition, target_features,
    build_ligand_features, build_target_features,
)

# CDK2 worked example.
cdk2 = ("MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNHPNIVKLLDVIHTENKLYLVFEFL"
        "HQDLKKFMDASALTGIPLPLIKSYLFQLLQGLAFCHSHRVLHRDLKPQNLLINTEGAIKLADFGLARAFGVPVRTYTHEVVTLW"
        "YRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLFRIFRTLGTPDEVVWPGVTSMPDYKPSFPKWARQDFSKV"
        "VPPLDEDGRSLLSQMLHYDPNKRISAKAALAHPFFQDVTKPVPHLRL")

fp = morgan_fingerprint("CCO")  # ethanol
print(f"ethanol fingerprint: {fp.shape[0]} bits, {int(fp.sum())} set")
assert fp.shape == (1024,) and fp.sum() > 0

aac = amino_acid_composition(cdk2)
dpc = dipeptide_composition(cdk2)
print(f"CDK2 AAC sum={aac.sum():.4f} (~1), DPC sum={dpc.sum():.4f} (~1), "
      f"target vector dim={target_features(cdk2).shape[0]}")
assert abs(aac.sum() - 1.0) < 1e-5 and abs(dpc.sum() - 1.0) < 1e-5
assert target_features(cdk2).shape == (420,)

invalid_fp = morgan_fingerprint("not_a_molecule")
print(f"invalid SMILES -> all-zero fingerprint: {invalid_fp.sum() == 0}")

for dataset in DATASETS:
    table = load_pairs(dataset, "id")
    t0 = time.time()
    lig_matrix, lig_index, n_invalid = build_ligand_features(table["ligand_smiles_isomeric"])
    tgt_matrix, tgt_index = build_target_features(table["target_sequence"])
    dt = time.time() - t0
    print(f"\n{dataset.upper()}: {lig_matrix.shape[0]} unique ligands "
          f"({n_invalid} invalid SMILES), {tgt_matrix.shape[0]} unique targets, "
          f"ligand dim={lig_matrix.shape[1]}, target dim={tgt_matrix.shape[1]}  [{dt:.1f}s]")

print("\nAll M6 feature checks passed.")
