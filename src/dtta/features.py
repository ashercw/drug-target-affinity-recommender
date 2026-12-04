"""Features for the cold-target models (Task 3).

A cold target has no training scores, so the only way to say anything about it is
to describe the ligand and the target by their chemistry and sequence:

- Ligand: Morgan fingerprint from the SMILES string (which substructures are
  present), computed with RDKit.
- Target: amino-acid composition (20 numbers) and dipeptide composition (400
  numbers) of the protein sequence -- simple, sequence-only descriptors that need
  no external model or download.

Each unique SMILES / sequence is featurised once and cached, because the same
ligand or target appears in many pairs.
"""
import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
_DIPEPTIDES = [a + b for a in AMINO_ACIDS for b in AMINO_ACIDS]          # 400, fixed order
_DIPEPTIDE_INDEX = {dp: i for i, dp in enumerate(_DIPEPTIDES)}


# ---------------------------------------------------------------------------
# Ligand features: Morgan fingerprint
# ---------------------------------------------------------------------------
def _morgan_generator(radius, n_bits):
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 1024,
                       generator=None) -> np.ndarray:
    """Binary Morgan fingerprint as a 0/1 array. All zeros if SMILES is invalid."""
    from rdkit import Chem
    from rdkit import DataStructs

    generator = generator or _morgan_generator(radius, n_bits)
    molecule = Chem.MolFromSmiles(smiles)
    array = np.zeros((n_bits,), dtype=np.uint8)
    if molecule is None:
        return array
    bit_vector = generator.GetFingerprint(molecule)
    DataStructs.ConvertToNumpyArray(bit_vector, array)
    return array


def build_ligand_features(smiles_values, radius: int = 2, n_bits: int = 1024):
    """Featurise each unique SMILES once. Returns (matrix, {smiles: row_index})."""
    unique_smiles = sorted(set(smiles_values))
    generator = _morgan_generator(radius, n_bits)
    matrix = np.zeros((len(unique_smiles), n_bits), dtype=np.float32)
    index = {}
    n_invalid = 0
    for row, smiles in enumerate(unique_smiles):
        fingerprint = morgan_fingerprint(smiles, radius, n_bits, generator)
        if not fingerprint.any():
            n_invalid += 1
        matrix[row] = fingerprint
        index[smiles] = row
    return matrix, index, n_invalid


# ---------------------------------------------------------------------------
# Target features: amino-acid + dipeptide composition
# ---------------------------------------------------------------------------
def amino_acid_composition(sequence: str) -> np.ndarray:
    """Fraction of each of the 20 standard amino acids (length-normalised)."""
    counts = np.zeros(len(AMINO_ACIDS), dtype=np.float32)
    for residue in sequence:
        position = _AA_INDEX.get(residue)
        if position is not None:
            counts[position] += 1.0
    total = len(sequence)
    return counts / total if total > 0 else counts


def dipeptide_composition(sequence: str) -> np.ndarray:
    """Fraction of each of the 400 standard dipeptides (overlapping, normalised)."""
    counts = np.zeros(len(_DIPEPTIDES), dtype=np.float32)
    for i in range(len(sequence) - 1):
        position = _DIPEPTIDE_INDEX.get(sequence[i:i + 2])
        if position is not None:
            counts[position] += 1.0
    total = len(sequence) - 1
    return counts / total if total > 0 else counts


def target_features(sequence: str) -> np.ndarray:
    """420-dim target descriptor: amino-acid composition then dipeptide composition."""
    return np.concatenate([amino_acid_composition(sequence), dipeptide_composition(sequence)])


def build_target_features(sequence_values):
    """Featurise each unique sequence once. Returns (matrix, {sequence: row_index})."""
    unique_sequences = sorted(set(sequence_values))
    matrix = np.zeros((len(unique_sequences), 420), dtype=np.float32)
    index = {}
    for row, sequence in enumerate(unique_sequences):
        matrix[row] = target_features(sequence)
        index[sequence] = row
    return matrix, index


# ---------------------------------------------------------------------------
# Assembling per-pair feature matrices
# ---------------------------------------------------------------------------
def pair_feature_matrix(pairs_df, ligand_matrix, ligand_index, target_matrix, target_index,
                        smiles_column="ligand_smiles_isomeric", sequence_column="target_sequence"):
    """Stack [ligand fingerprint | target features] for every row of pairs_df."""
    ligand_rows = pairs_df[smiles_column].map(ligand_index).to_numpy().astype(int)
    target_rows = pairs_df[sequence_column].map(target_index).to_numpy().astype(int)
    left = ligand_matrix[ligand_rows]
    right = target_matrix[target_rows]
    return np.hstack([left, right]).astype(np.float32)
