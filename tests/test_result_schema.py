import argparse
import tempfile
import unittest
from pathlib import Path

from experiment_utils import (
    RevisionRecorder,
    attach_stable_sample_ids,
    build_experiment_metadata,
    load_sample_manifest,
    select_manifest_samples,
)
from evaluation.thresholding import load_threshold_config, save_threshold_config


class ResultSchemaTests(unittest.TestCase):
    def test_stable_ids_retain_original_indices(self):
        rows = attach_stable_sample_ids([{"question": "a"}, {"question": "b"}], "gsm8k", "test")
        self.assertEqual(rows[1]["dataset_index"], 1)
        self.assertEqual(rows[1]["sample_id"], "gsm8k:test:1")

    def test_recorder_flags_are_independent_and_json_serializable(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = RevisionRecorder(root, token_enabled=False, sample_enabled=True)
            recorder.token({"ignored": True})
            recorder.sample({"sample_id": "x", "pruned_indices": [1, 2]})
            self.assertFalse((Path(root) / "token_records.jsonl").exists())
            self.assertTrue((Path(root) / "sample_records.jsonl").exists())

    def test_metadata_contains_required_fields(self):
        args = argparse.Namespace(**{
            key: None for key in [
                "model_name", "task", "split", "sample_manifest", "method", "prompt",
                "agents_count", "latent_steps", "planner_steps", "critic_steps", "refiner_steps",
                "attack_mode", "attack_strategy", "attacker", "experiment_condition",
                "defense_strategy", "detector_method", "inversion_source", "inversion_layer",
                "inversion_top_k", "inversion_head_reduction", "kv_alpha", "inversion_threshold",
                "semantic_prune_budget", "seed", "temperature", "top_p", "max_new_tokens",
                "generate_bs", "shuffle_samples",
            ]
        })
        metadata = build_experiment_metadata(args, ["sample:0"], start_time="now", total_time=1.0)
        for key in ["git_commit", "model", "task", "topology", "sample_ids", "start_time", "total_time"]:
            self.assertIn(key, metadata)

    def test_manifest_and_threshold_config_are_strict(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / "manifest.json"
            manifest.write_text(
                '{"task":"gsm8k","split":"test","seed":42,"sample_indices":[1,0]}',
                encoding="utf-8",
            )
            payload = load_sample_manifest(str(manifest), "gsm8k", "test")
            selected = select_manifest_samples(
                [{"question": "a"}, {"question": "b"}], payload
            )
            self.assertEqual([x["dataset_index"] for x in selected], [1, 0])

            threshold_path = Path(root) / "threshold.json"
            save_threshold_config(str(threshold_path), {
                "detector_method": "value_inversion",
                "inversion_source": "value",
                "model": "Qwen3-8B",
                "layer": 0,
                "aggregation": "max",
                "inversion_top_k": 5,
                "inversion_head_reduction": "concat",
                "kv_alpha": None,
                "score_space": "inversion_raw",
                "defense_strategy": "inversion_only",
                "semantic_weight": 0.5,
                "attention_weight": 0.5,
                "semantic_prune_budget": 1.0,
                "threshold": 0.5,
                "criterion": "max_f1",
                "validation_size": 4,
                "lexicon_hash": "abc",
            })
            with self.assertRaises(ValueError):
                load_threshold_config(str(threshold_path), detector_method="direct_v")


if __name__ == "__main__":
    unittest.main()
