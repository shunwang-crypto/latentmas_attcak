import json
import tempfile
import unittest
from pathlib import Path

import torch

from evaluation.reconstruction import (
    ReconstructionMetrics,
    compact_reconstruction_record,
)
from experiment_utils import append_jsonl


def _raw_record(**updates):
    record = {
        "source": "value",
        "layer_idx": 0,
        "cache_index": 2,
        "position_id": None,
        "token_ids": [7, 4, 3, 2, 1],
        "tokens": ["a", "b", "c", "d", "e"],
        "cosine_scores": [0.9, 0.8, 0.7, 0.6, 0.5],
        "head_reduction": "concat",
        "note": "test",
    }
    record.update(updates)
    return record


class ReconstructionEvaluationTests(unittest.TestCase):
    def test_streaming_summary_has_formal_fields(self):
        metrics = ReconstructionMetrics(
            model="Qwen3-8B",
            task="gsm8k",
            source="value",
            layer=0,
            head_reduction="concat",
            kv_alpha=None,
            top_k=5,
        )
        metrics.add_sample("gsm8k:test:0")
        first = compact_reconstruction_record(
            _raw_record(),
            sample_id="gsm8k:test:0",
            dataset_index=0,
            gold_token_id=7,
            gold_token="a",
        )
        second = compact_reconstruction_record(
            _raw_record(cache_index=3),
            sample_id="gsm8k:test:0",
            dataset_index=0,
            gold_token_id=99,
            gold_token="z",
        )
        metrics.update(first)
        metrics.update(second)
        summary = metrics.summary()

        self.assertEqual(summary["token_count"], 2)
        self.assertEqual(summary["top1_accuracy"], 0.5)
        self.assertEqual(summary["top5_accuracy"], 0.5)
        self.assertAlmostEqual(summary["mean_top1_cosine"], 0.9)
        self.assertIsNone(summary["semantic_similarity"])
        self.assertTrue(summary["semantic_similarity_reason"])
        self.assertEqual(summary["sample_ids"], ["gsm8k:test:0"])

    def test_compact_record_rejects_score_vector_and_any_tensor(self):
        with self.assertRaises(ValueError):
            compact_reconstruction_record(
                _raw_record(score_vector=torch.ones(100)),
                sample_id="x",
                dataset_index=0,
                gold_token_id=7,
                gold_token="a",
            )
        with self.assertRaises(TypeError):
            compact_reconstruction_record(
                _raw_record(extra={"nested": torch.tensor(1)}),
                sample_id="x",
                dataset_index=0,
                gold_token_id=7,
                gold_token="a",
            )

    def test_compact_record_is_json_serializable(self):
        compact = compact_reconstruction_record(
            _raw_record(),
            sample_id="gsm8k:test:0",
            dataset_index=0,
            gold_token_id=7,
            gold_token="a",
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "records.jsonl"
            append_jsonl(path, compact)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["gold_token_id"], 7)
        self.assertNotIn("score_vector", payload)

    def test_kv_alpha_contract_and_minimum_top_k(self):
        with self.assertRaises(ValueError):
            ReconstructionMetrics(
                model="m", task="t", source="kv", layer=0,
                head_reduction="concat", kv_alpha=None, top_k=5,
            )
        with self.assertRaises(ValueError):
            ReconstructionMetrics(
                model="m", task="t", source="value", layer=0,
                head_reduction="concat", kv_alpha=None, top_k=4,
            )

    def test_key_value_and_kv_are_reported_separately(self):
        for source, alpha in (("key", None), ("value", None), ("kv", 0.5)):
            with self.subTest(source=source):
                metrics = ReconstructionMetrics(
                    model="m", task="t", source=source, layer=1,
                    head_reduction="concat", kv_alpha=alpha, top_k=5,
                )
                metrics.add_sample("sample:0")
                compact = compact_reconstruction_record(
                    _raw_record(source=source, layer_idx=1),
                    sample_id="sample:0",
                    dataset_index=0,
                    gold_token_id=7,
                    gold_token="a",
                )
                metrics.update(compact)
                summary = metrics.summary()
                self.assertEqual(summary["source"], source)
                self.assertEqual(summary["kv_alpha"], alpha)


if __name__ == "__main__":
    unittest.main()
