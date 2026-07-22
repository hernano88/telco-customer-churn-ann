import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import (
    build_preprocessor,
    choose_recall_weighted_threshold,
    clean_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "telco_sample.csv"


class TestTelcoPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(SAMPLE_PATH)
        cls.cleaned, cls.invalid_rows = clean_dataset(cls.raw)

    def test_cleaning_contract(self) -> None:
        self.assertEqual(self.invalid_rows, 1)
        self.assertEqual(len(self.cleaned), 12)
        self.assertNotIn("customerID", self.cleaned.columns)
        self.assertEqual(set(self.cleaned["Churn"].unique()), {0, 1})
        self.assertFalse(self.cleaned.isna().any().any())

    def test_feature_contract_has_26_inputs(self) -> None:
        features = self.cleaned.drop(columns=["Churn"])
        preprocessor = build_preprocessor(list(features.columns))
        encoded = preprocessor.fit_transform(features)
        self.assertEqual(encoded.shape, (12, 26))

    def test_threshold_selection_is_validation_driven(self) -> None:
        y_validation = pd.Series([0, 0, 0, 1, 1, 1])
        probabilities = np.array([0.10, 0.30, 0.55, 0.35, 0.60, 0.90])
        threshold, rows = choose_recall_weighted_threshold(
            y_validation, probabilities
        )
        self.assertGreaterEqual(threshold, 0.20)
        self.assertLessEqual(threshold, 0.80)
        self.assertEqual(len(rows), 61)
        self.assertIn("f2_churn", rows[0])


if __name__ == "__main__":
    unittest.main()
