# Anti-inflammatory Peptide Predictor

Predict anti-inflammatory activity with the pretrained ensemble of 10 scikit-learn Extra Trees classifiers. Each model uses its saved gap setting and fitted scaler; the predictor returns the mean probability for class 1.

## Setup

Use Python 3.10 and the original scikit-learn version used to save the models:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `Anti_inflammatory_peptide_prediction_models2.pkl` from the [pretrained model record on Zenodo](https://zenodo.org/records/19596074) into this directory. The file is 11.5 GB and is loaded into memory on the first prediction, then reused for subsequent calls.

```bash
curl -L --fail --continue-at - \
  --output Anti_inflammatory_peptide_prediction_models2.pkl.part \
  https://zenodo.org/api/records/19596074/files/Anti_inflammatory_peptide_prediction_models2.pkl/content
mv Anti_inflammatory_peptide_prediction_models2.pkl.part Anti_inflammatory_peptide_prediction_models2.pkl
```

Published MD5: `c2723457011816e7541e46edae4ca30d`.

## Usage

```python
from predict_anti_inflammatory import predict_anti_inflammatory

peptides = ["SIIKSLAALLTKLAIIVK", "KYLLNYTAKLIIKKLAKI", "PKLIYKIGALIKAVKKI"]
probabilities = predict_anti_inflammatory(peptides)

for sequence, probability in zip(peptides, probabilities):
    print(f"{sequence}: {probability:.4f}")
```

To load a model bundle from another location:

```python
probabilities = predict_anti_inflammatory(peptides, model_path="/path/to/ensemble.pkl")
```

Inputs may contain the 20 standard amino acids. Lowercase sequences and surrounding whitespace are normalized. The function returns one probability between 0 and 1 per peptide, in input order. Missing or incompatible models raise an error.

Run the included example:

```bash
python predict_anti_inflammatory.py
```

## Files

- `predict_anti_inflammatory.py`: feature extraction, cached model loading, and ensemble inference.
- `aaindex1.csv`: the 566 AAindex properties used during training.
- `requirements.txt`: compatible inference dependencies.
- `test_predictor.py`: regression tests using small fitted Extra Trees ensembles.

The feature order matches training: 20 residue counts, 400 adjacent-pair counts, 566 summed AAindex properties, 400 counts per gap, and six global descriptors. The model bundle stores `[gap_list, scaler_list, model_list]`; all saved ensemble members are used.

## Tests

```bash
python test_predictor.py
```

The tests check feature layout, saved scaling, ensemble probabilities, repeatability, and use from another working directory. They do not require the large pretrained download.
