import tempfile
import unittest
from pathlib import Path

from detectors.inversion_detector import InversionDetector, ThreatLexicon, aggregate_scores


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return {"override": [7], "unsafe phrase": [8, 9]}[text]


class DetectorTests(unittest.TestCase):
    def _lexicon(self, root):
        path = Path(root) / "lexicon.txt"
        path.write_text("override\nunsafe phrase\n", encoding="utf-8")
        return ThreatLexicon(str(path), _Tokenizer())

    def test_inversion_detector_scores_threat_candidates(self):
        with tempfile.TemporaryDirectory() as root:
            detector = InversionDetector(self._lexicon(root), threshold=0.6)
            result = detector.score_records([
                {"cache_index": 3, "token_ids": [1, 7], "cosine_scores": [0.9, 0.7]},
                {"cache_index": 4, "token_ids": [2, 3], "cosine_scores": [0.8, 0.7]},
            ])
        self.assertEqual(result["predicted_indices"], [3])
        self.assertEqual(result["token_scores"], [0.7, 0.0])

    def test_aggregation_modes(self):
        self.assertEqual(aggregate_scores([0.1, 0.9, 0.5], "max"), 0.9)
        self.assertAlmostEqual(aggregate_scores([0.1, 0.9], "mean"), 0.5)
        self.assertAlmostEqual(aggregate_scores([0.1, 0.9, 0.5], "top_k_mean", 2), 0.7)

    def test_empty_lexicon_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "empty.txt"
            path.write_text("# comments only\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ThreatLexicon(str(path), _Tokenizer())


if __name__ == "__main__":
    unittest.main()
