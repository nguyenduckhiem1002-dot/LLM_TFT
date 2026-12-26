from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from coach.winprob import FEATURE_NAMES, WinProbModel, board_features
from finetune.winprob_train import train_winprob_from_arrays


class WinProbTests(unittest.TestCase):
    def test_antisymmetry_exact(self):
        m = WinProbModel()
        fa = board_features({"gold_value": 45, "n_2star": 3, "completed_items": 4, "level": 7})
        fb = board_features({"gold_value": 25, "n_2star": 1, "completed_items": 2, "level": 6})
        p_ab = m.predict(fa, fb)
        p_ba = m.predict(fb, fa)
        self.assertAlmostEqual(p_ab + p_ba, 1.0, places=9)
        self.assertGreater(p_ab, 0.5)

    def test_train_separable_synthetic_auc_above_09_and_save_load(self):
        rng = np.random.default_rng(123)
        diffs = rng.normal(0.0, 0.8, size=(300, len(FEATURE_NAMES)))
        true_w = np.array([2.0, 1.0, 1.5, 1.0, 0.8, 0.5, 1.0, 0.4])
        labels = (diffs @ true_w > 0).astype(np.float64)
        model, metrics = train_winprob_from_arrays(diffs, labels, iters=200, lr=0.1)
        self.assertGreater(metrics["auc"], 0.9)

        with TemporaryDirectory() as d:
            p = Path(d) / "winprob.npz"
            model.save(p)
            loaded = WinProbModel.load(p)
            self.assertTrue(np.allclose(model.weights, loaded.weights))


if __name__ == "__main__":
    unittest.main()
