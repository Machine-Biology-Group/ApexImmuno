#!/usr/bin/env python3
"""
Anti-inflammatory Peptide Prediction Script
Predicts the anti-inflammatory activity probability for input peptide sequences
"""

import csv
from functools import lru_cache
from pathlib import Path
import pickle
import numpy as np
from modlamp.descriptors import PeptideDescriptor, GlobalDescriptor


MODEL_PATH = Path(__file__).resolve().with_name(
    'Anti_inflammatory_peptide_prediction_models2.pkl'
)


def _load_aaindex(file_path):
    """Load property rows as residue columns, matching the training pipeline."""
    with open(file_path, newline='') as handle:
        reader = csv.reader(handle)
        amino_acids = next(reader)[1:]
        rows = []
        for row in reader:
            values = []
            for value in row[1:]:
                try:
                    values.append(float(value))
                except ValueError:
                    values.append(0.0)
            rows.append(values)
    matrix = np.array(rows, dtype=float)
    return {aa: matrix[:, i] for i, aa in enumerate(amino_acids)}


# Load AAindex
AAindex_dict = _load_aaindex(Path(__file__).resolve().with_name('aaindex1.csv'))

# Amino acid sets for k-mer calculations
aa_set = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

# Build twomer and onemer dictionaries
twomer_dict = {pair: index for index, pair in enumerate(
    a + b for a in aa_set for b in aa_set
)}
onemer_dict = {aa: index for index, aa in enumerate(aa_set)}


def gap_kmer(a_seq, g):
    """Calculate gap k-mer features"""
    x = np.zeros(len(twomer_dict))
    for i in range(len(a_seq)):
        if i+g+1 >= len(a_seq):
            continue
        else:
            x[twomer_dict[a_seq[i]+a_seq[i+g+1]]] += 1
    return x


def protein_feature(a_seq, gap_num):
    """Extract protein features including k-mers, AAindex, and global descriptors"""
    aa_dim = len(AAindex_dict['R'])
    D = PeptideDescriptor(a_seq)
    D.count_ngrams([2, 1])
    x_2 = np.zeros(len(twomer_dict))
    x_1 = np.zeros(len(onemer_dict))
    x_aa = np.zeros(aa_dim)

    for key, value in D.descriptor.items():
        if len(key) == 2:
            x_2[twomer_dict[key]] = value
        if len(key) == 1:
            x_1[onemer_dict[key]] = value

    for aa in a_seq:
        if aa not in AAindex_dict:
            continue
        else:
            x_aa += AAindex_dict[aa]

    x = x_1.reshape(-1).tolist() + x_2.reshape(-1).tolist() + x_aa.reshape(-1).tolist()

    for i in np.arange(gap_num):
        gapped_feat = gap_kmer(a_seq, g=i+1)
        x = x + gapped_feat.reshape(-1).tolist()

    desc = GlobalDescriptor(a_seq)

    desc.length()
    x.append(desc.descriptor[0][0])
    desc.calculate_charge()
    x.append(desc.descriptor[0][0])
    desc.isoelectric_point()
    x.append(desc.descriptor[0][0])
    desc.aromaticity()
    x.append(desc.descriptor[0][0])
    desc.aliphatic_index()
    x.append(desc.descriptor[0][0])
    desc.hydrophobic_ratio()
    x.append(desc.descriptor[0][0])

    return np.array(x)


def count_feats(seqs, gap_num):
    """Extract features for a list of sequences"""
    X = []
    for a_seq in seqs:
        X.append(protein_feature(a_seq, gap_num))
    return np.array(X)


@lru_cache(maxsize=1)
def _load_ensemble(model_path):
    """Load the saved [gaps, fitted scalers, fitted classifiers] bundle once."""
    with model_path.open('rb') as handle:
        return pickle.load(handle)


def predict_anti_inflammatory(peptide_sequences, model_path=None):
    """
    Predict anti-inflammatory activity for input peptides

    Args:
        peptide_sequences: iterable of peptide strings using the 20 standard amino acids
        model_path: optional path to the pretrained model bundle

    Returns:
        numpy array of predicted probabilities (0-1)
    """
    sequences = [sequence.strip().upper() for sequence in peptide_sequences]
    if not sequences:
        return np.array([], dtype=float)

    path = MODEL_PATH if model_path is None else Path(model_path).expanduser().resolve()
    gaps, scalers, models = _load_ensemble(path)
    predictions = np.zeros(len(sequences), dtype=float)
    features_by_gap = {}
    for gap, scaler, model in zip(gaps, scalers, models):
        if gap not in features_by_gap:
            features_by_gap[gap] = count_feats(sequences, gap)
        features = scaler.transform(features_by_gap[gap])
        predictions += model.predict_proba(features)[:, 1]
    return predictions / len(models)


if __name__ == "__main__":
    # Example usage
    test_peptides = [
        "SIIKSLAALLTKLAIIVK",  # From filtered list
        "KYLLNYTAKLIIKKLAKI",
        "PKLIYKIGALIKAVKKI"
    ]

    print("Testing anti-inflammatory predictor...")
    print(f"Input peptides: {len(test_peptides)}")

    probabilities = predict_anti_inflammatory(test_peptides)

    print("\nResults:")
    for seq, prob in zip(test_peptides, probabilities):
        print(f"{seq}: {prob:.4f}")
