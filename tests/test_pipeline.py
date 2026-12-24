"""Veri doğrulama ve eğitim hattı için birim testleri."""

import unittest

from src.data_loader import load_dataset
from src.evaluate import evaluate_classification, evaluate_regression
from src.train import build_models


class TestGuncelPipeline(unittest.TestCase):
    def test_datasets_load_without_missing_values(self):
        expected_shapes = {
            "iris": [150, 5],
            "wine": [178, 14],
            "diabetes": [442, 11],
        }
        for name, shape in expected_shapes.items():
            X, y, meta = load_dataset(name)
            self.assertEqual(meta["shape"], shape)
            self.assertEqual(meta["missing_values"], 0)
            self.assertEqual(len(X), len(y))

    def test_iris_scores(self):
        X, y, _ = load_dataset("iris")
        df, artifacts = evaluate_classification(build_models()["iris"], X, y)
        self.assertEqual(len(df), 3)
        self.assertGreaterEqual(float(df["Accuracy"].max()), 0.90)
        self.assertEqual(artifacts["confusion_matrix"].shape, (3, 3))

    def test_wine_scores(self):
        X, y, _ = load_dataset("wine")
        df, _ = evaluate_classification(build_models()["wine"], X, y)
        self.assertEqual(len(df), 3)
        self.assertGreaterEqual(float(df["Accuracy"].max()), 0.95)

    def test_diabetes_scores(self):
        X, y, _ = load_dataset("diabetes")
        df, _ = evaluate_regression(build_models()["diabetes"], X, y)
        self.assertEqual(len(df), 3)
        self.assertGreater(float(df["R2"].max()), 0.40)


if __name__ == "__main__":
    unittest.main()
