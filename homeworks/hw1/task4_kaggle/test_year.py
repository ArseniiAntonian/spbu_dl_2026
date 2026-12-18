import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from .year import load_tables, run


class TestYear(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        train = pd.DataFrame(
            {
                "id": range(100),
                "x": range(100),
                "const": 3,
                "year": [1950 + i // 2 for i in range(100)],
            }
        )
        train.to_csv(self.folder / "train.csv", index=False)
        pd.DataFrame({"id": [101, 102], "const": 3, "x": [80, 20]}).to_csv(
            self.folder / "test.csv", index=False
        )
        pd.DataFrame({"id": [102, 101], "prediction": 0}).to_csv(
            self.folder / "sample_submission.csv", index=False
        )

    def test_feature_and_row_order(self):
        x, _, test, _, _ = load_tables(self.folder)
        self.assertEqual(x.shape, (100, 2))
        self.assertEqual(test.tolist(), [[20, 3], [80, 3]])

    def test_train_and_export(self):
        run(self.folder, epochs=3)
        output = pd.read_csv(self.folder / "submission.csv")
        self.assertEqual(output.columns.tolist(), ["id", "prediction"])
        self.assertEqual(output.id.tolist(), [102, 101])
        self.assertTrue(torch.isfinite(torch.tensor(output.prediction.values)).all())
        history = pd.read_csv(self.folder / "year_history.csv")
        self.assertEqual(len(history), 6)
        self.assertEqual(history.optimizer.nunique(), 2)
