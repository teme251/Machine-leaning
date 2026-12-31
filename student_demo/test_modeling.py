import json
import unittest

import numpy as np

from modeling import FEATURES, run_experiment, synthetic_assessments


class ModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_experiment(200, 42)

    def test_synthetic_shape_and_range(self):
        x, y = synthetic_assessments(100, 42)
        self.assertEqual(x.shape, (100, len(FEATURES)))
        self.assertEqual(y.shape, (100,))
        self.assertTrue(np.all((y >= 0) & (y <= 100)))

    def test_seed_reproducible(self):
        x, y = synthetic_assessments(100, 42)
        x2, y2 = synthetic_assessments(100, 42)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2)

    def test_invalid_size(self):
        for rows in (99, 10_001):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                synthetic_assessments(rows)

    def test_holdout_split(self):
        self.assertEqual(self.report["split"], {"train": 160, "held_out": 40, "cv_folds": 5})

    def test_selection_uses_cv(self):
        regression = self.report["regression"]
        scores = regression["cv_mean_rmse_by_model"]
        self.assertEqual(len(scores), 3)
        self.assertEqual(regression["selected_model"], min(scores, key=scores.get))
        self.assertTrue(all(value >= 0 for value in scores.values()))

    def test_metrics_valid(self):
        metrics = self.report["regression"]["held_out"]
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assertGreaterEqual(metrics["rmse"], 0)
        self.assertGreaterEqual(metrics["mae"], 0)

    def test_cluster_and_anomaly_counts(self):
        exploration = self.report["exploration"]
        self.assertEqual(sum(exploration["cluster_counts"].values()), 40)
        self.assertGreaterEqual(exploration["anomaly_count"], 0)
        self.assertLessEqual(exploration["anomaly_count"], 40)
        self.assertAlmostEqual(exploration["anomaly_fraction"], exploration["anomaly_count"] / 40)

    def test_json_is_serializable_and_discloses_scope(self):
        self.assertIn("fictional", self.report["limitations"])
        self.assertEqual(self.report["data"]["kind"], "synthetic")
        json.dumps(self.report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
