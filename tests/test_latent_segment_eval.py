import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_latent_segments import summarize


class LatentSegmentEvaluationTests(unittest.TestCase):
    def test_streaming_summary_marks_no_exact_token_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "token_records.jsonl"
            rows = [
                {"sample_id": "s1", "agent_role": "planner", "source": "value",
                 "layer_idx": 0, "prompt_length": 4, "latent_length": 10,
                 "segment_is_attacker": True, "cache_index": 4, "risk_score": 0.7},
                {"sample_id": "s1", "agent_role": "planner", "source": "value",
                 "layer_idx": 0, "prompt_length": 4, "latent_length": 10,
                 "segment_is_attacker": True, "cache_index": 5, "risk_score": 0.3},
            ]
            source.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
            result = summarize(source, root / "summary.json")
            self.assertEqual(result["segment_count"], 1)
            self.assertEqual(result["token_record_count"], 2)
            self.assertIsNone(result["exact_token_metrics"])
            self.assertAlmostEqual(result["segments"][0]["semantic_score_max"], 0.7)

    def test_prompt_only_records_are_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "records.jsonl"
            source.write_text(json.dumps({"sample_id": "s1"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                summarize(source, Path(tmp) / "out.json")


if __name__ == "__main__":
    unittest.main()
