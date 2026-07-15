import unittest
from types import SimpleNamespace

import torch

from detectors.representation_detectors import (
    AttentionDetector,
    CombinedDetector,
    ContinuousInversionDetector,
)


class _Lexicon:
    token_ids = {1, 2}
    sha256 = "test"


class DetectorBaselineTests(unittest.TestCase):
    def test_attention_detector_batch_schema(self):
        detector = AttentionDetector(threshold=0.5, aggregation="max")
        result = detector.score_batch([[0.1, 0.8], [0.6, 0.2]], segment_start=3)
        self.assertEqual(len(result["batch_results"]), 2)
        self.assertEqual(result["batch_results"][0]["predicted_indices"], [4])
        self.assertEqual(result["batch_results"][1]["predicted_indices"], [3])
        self.assertEqual(result["batch_results"][0]["details"]["score_space"], "attention")

    def test_continuous_detector_scores_records_without_gpu_tensor_output(self):
        detector = ContinuousInversionDetector(_Lexicon(), threshold=0.4)
        result = detector.score_records([
            {"cache_index": 9, "continuous_score": 0.5},
            {"cache_index": 10, "continuous_score": 0.2},
        ])
        self.assertEqual(result["predicted_indices"], [9])
        self.assertEqual(result["details"]["score_space"], "continuous_hidden")
        self.assertNotIn("score_vector", result)

    def test_combined_detector_normalizes_and_aligns_batch(self):
        detector = CombinedDetector(
            threshold=0.5,
            semantic_weight=0.5,
            attention_weight=0.5,
        )
        result = detector.score_batch([[0.1, 0.9]], [[0.9, 0.1]], segment_start=7)
        row = result["batch_results"][0]
        # Opposing rankings produce equal fused values after independent min-max.
        self.assertEqual(row["token_scores"], [0.5, 0.5])
        self.assertEqual(row["predicted_indices"], [7, 8])
        self.assertEqual(row["details"]["score_space"], "combined_minmax")

    def test_combined_detector_rejects_misaligned_lengths(self):
        detector = CombinedDetector()
        with self.assertRaises(ValueError):
            detector.score_batch([[0.1, 0.2]], [[0.4]])


if __name__ == "__main__":
    unittest.main()
