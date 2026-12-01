#!/usr/bin/env python3
"""Regression tests for real ensemble inference, without a pretrained download.

Run with ``python test_predictor.py`` or ``python -m unittest -v``.
The test bundles contain small, genuinely fitted scikit-learn classifiers.
"""

import csv
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler

import predict_anti_inflammatory as predictor


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary_directory.cleanup)
        cls.model_path = Path(cls.temporary_directory.name) / "ensemble.pkl"
        cls.training_sequences = [
            "AAAAAA", "KKKKKK", "DDDDDD", "RRRRRR", "EEEEEE", "WWWWWW",
            "GGGGGG", "KLRKLR", "SSSSSS", "FIFIFI", "NNNNNN", "RWRWRW",
        ]
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        cls.gaps = [1, 3]
        cls.scalers = []
        cls.models = []
        for index, gap in enumerate(cls.gaps):
            features = predictor.count_feats(cls.training_sequences, gap)
            scaler = StandardScaler().fit(features)
            model_labels = labels.copy()
            # Distinct ensemble members make averaging observable.
            if index == 1:
                model_labels[0] = 1
            model = ExtraTreesClassifier(
                n_estimators=17, max_depth=4, random_state=27 + index, n_jobs=1
            ).fit(scaler.transform(features), model_labels)
            cls.scalers.append(scaler)
            cls.models.append(model)
        with cls.model_path.open("wb") as handle:
            pickle.dump([cls.gaps, cls.scalers, cls.models], handle)
        cls.query_sequences = ["AAAAAA", "KKKKKK", "DDDDDD", "KALWRA"]

    def direct_probabilities(self, sequences):
        predictions = []
        for gap, scaler, model in zip(self.gaps, self.scalers, self.models):
            features = predictor.count_feats(sequences, gap)
            positive_column = np.flatnonzero(model.classes_ == 1)[0]
            predictions.append(
                model.predict_proba(scaler.transform(features))[:, positive_column]
            )
        return np.mean(predictions, axis=0)

    def test_predictions_match_fitted_scalers_and_ensemble(self):
        expected = self.direct_probabilities(self.query_sequences)
        actual = predictor.predict_anti_inflammatory(
            self.query_sequences, model_path=self.model_path
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        self.assertEqual(actual.shape, (len(self.query_sequences),))
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(((actual >= 0) & (actual <= 1)).all())
        self.assertGreater(np.ptp(actual), 0.1)
        self.assertAlmostEqual(actual[0], 0.5)
        # This fixture would detect accidentally passing unscaled features.
        unscaled = np.mean([
            model.predict_proba(predictor.count_feats(self.query_sequences, gap))[:, 1]
            for gap, model in zip(self.gaps, self.models)
        ], axis=0)
        self.assertFalse(np.allclose(unscaled, expected))

    def test_predictions_are_repeatable_and_independent_of_batch(self):
        first = predictor.predict_anti_inflammatory(
            self.query_sequences, model_path=self.model_path
        )
        repeated = predictor.predict_anti_inflammatory(
            self.query_sequences, model_path=self.model_path
        )
        individual = np.array([
            predictor.predict_anti_inflammatory([sequence], model_path=self.model_path)[0]
            for sequence in self.query_sequences
        ])
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(first, individual)
        duplicated = predictor.predict_anti_inflammatory(
            [self.query_sequences[0]] * 2, model_path=self.model_path
        )
        np.testing.assert_array_equal(duplicated, [first[0], first[0]])

    def test_normalizes_sequences_and_accepts_an_iterable(self):
        sequences = ("  " + sequence.lower() + "\n" for sequence in self.query_sequences)
        actual = predictor.predict_anti_inflammatory(sequences, model_path=str(self.model_path))
        np.testing.assert_allclose(
            actual, self.direct_probabilities(self.query_sequences), rtol=0, atol=1e-12
        )

    def test_empty_input_needs_no_model_file(self):
        missing_path = Path(self.temporary_directory.name) / "missing.pkl"
        actual = predictor.predict_anti_inflammatory([], model_path=missing_path)
        self.assertIsInstance(actual, np.ndarray)
        self.assertEqual(actual.shape, (0,))

    def test_missing_model_raises_instead_of_fabricating_scores(self):
        missing_path = Path(self.temporary_directory.name) / "missing.pkl"
        with self.assertRaises(FileNotFoundError):
            predictor.predict_anti_inflammatory(["ACDE"], model_path=missing_path)

    def test_aaindex_and_feature_layout_match_training(self):
        csv_path = Path(predictor.__file__).resolve().with_name("aaindex1.csv")
        with csv_path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        # Reproduce the training CSV convention independently: columns are
        # residues, rows are properties, and nonnumeric entries become zero.
        matrix = np.array([
            [0.0 if value == "NA" else float(value) for value in row[1:]]
            for row in rows[1:]
        ])
        self.assertEqual(matrix.shape, (566, 20))
        for index, amino_acid in enumerate(rows[0][1:]):
            np.testing.assert_array_equal(predictor.AAindex_dict[amino_acid], matrix[:, index])
        sequence = "ARARA"
        features = predictor.protein_feature(sequence, 2)
        self.assertEqual(features.shape, (992 + 400 * 2,))
        expected_counts = np.zeros(20)
        expected_counts[0:2] = [3, 2]
        np.testing.assert_array_equal(features[:20], expected_counts)
        pairs = np.zeros(400)
        pairs[1] = pairs[20] = 2  # AR and RA, in training residue order.
        np.testing.assert_array_equal(features[20:420], pairs)
        np.testing.assert_allclose(features[420:986], 3 * matrix[:, 0] + 2 * matrix[:, 1])
        gapped_pairs = np.zeros(400)
        gapped_pairs[0], gapped_pairs[21] = 2, 1  # AA and RR at separation 2.
        np.testing.assert_array_equal(features[986:1386], gapped_pairs)
        self.assertTrue(np.isfinite(features).all())

    def test_import_and_prediction_work_outside_repository(self):
        module_directory = str(Path(predictor.__file__).resolve().parent)
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import predict_anti_inflammatory as predictor; "
            "result = predictor.predict_anti_inflammatory(['AAAAAA'], model_path=sys.argv[2]); "
            "assert result.shape == (1,); assert abs(result[0] - 0.5) < 1e-12"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, module_directory, str(self.model_path)],
            cwd=self.temporary_directory.name,
            capture_output=True,
            text=True,
            timeout=30,
            env=os.environ.copy(),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
