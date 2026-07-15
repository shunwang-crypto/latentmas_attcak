import unittest

from evaluation.metrics import binary_metrics, defense_recovery_rate


class MetricTests(unittest.TestCase):
    def test_perfect_binary_ranking(self):
        metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)
        self.assertEqual(metrics["fpr_at_95_tpr"], 0.0)

    def test_drr_and_zero_denominator(self):
        self.assertAlmostEqual(defense_recovery_rate(0.8, 0.4, 0.7)["value"], 0.75)
        undefined = defense_recovery_rate(0.5, 0.5, 0.5)
        self.assertIsNone(undefined["value"])
        self.assertIsNotNone(undefined["reason"])


if __name__ == "__main__":
    unittest.main()
