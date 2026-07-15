import tempfile
import unittest
from pathlib import Path

from evaluation.thresholding import load_threshold_config, save_threshold_config


def _config(**updates):
    payload = {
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
        "semantic_prune_budget": 0.3,
        "threshold": 0.6,
        "criterion": "max_f1",
        "validation_size": 20,
        "lexicon_hash": "abc",
    }
    payload.update(updates)
    return payload


class ThresholdBindingTests(unittest.TestCase):
    def test_all_runtime_bindings_are_checked(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "threshold.json"
            save_threshold_config(str(path), _config())
            loaded = load_threshold_config(
                str(path),
                detector_method="value_inversion",
                inversion_source="value",
                model="Qwen3-8B",
                layer=0,
                aggregation="max",
                inversion_top_k=5,
                inversion_head_reduction="concat",
                score_space="inversion_raw",
                defense_strategy="inversion_only",
                semantic_weight=0.5,
                attention_weight=0.5,
                semantic_prune_budget=0.3,
                lexicon_hash="abc",
            )
            self.assertEqual(loaded["threshold"], 0.6)
            with self.assertRaisesRegex(ValueError, "inversion_top_k"):
                load_threshold_config(str(path), inversion_top_k=10)

    def test_combined_cannot_reuse_raw_inversion_score_space(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "threshold.json"
            with self.assertRaisesRegex(ValueError, "combined_minmax"):
                save_threshold_config(
                    str(path),
                    _config(defense_strategy="combined", score_space="inversion_raw"),
                )
            save_threshold_config(
                str(path),
                _config(defense_strategy="combined", score_space="combined_minmax"),
            )
            with self.assertRaisesRegex(ValueError, "score_space"):
                load_threshold_config(
                    str(path),
                    score_space="inversion_raw",
                    defense_strategy="inversion_only",
                )

    def test_segment_rollback_thresholds_keep_detector_score_space(self):
        with tempfile.TemporaryDirectory() as root:
            raw_path = Path(root) / "inversion_rollback.json"
            save_threshold_config(
                str(raw_path),
                _config(defense_strategy="inversion_rollback"),
            )
            self.assertEqual(
                load_threshold_config(
                    str(raw_path),
                    score_space="inversion_raw",
                    defense_strategy="inversion_rollback",
                )["threshold"],
                0.6,
            )
            fused_path = Path(root) / "combined_rollback.json"
            save_threshold_config(
                str(fused_path),
                _config(
                    defense_strategy="combined_rollback",
                    score_space="combined_minmax",
                ),
            )
            self.assertEqual(
                load_threshold_config(
                    str(fused_path),
                    score_space="combined_minmax",
                    defense_strategy="combined_rollback",
                )["threshold"],
                0.6,
            )

    def test_kv_alpha_is_bound_only_for_kv_source(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "threshold.json"
            with self.assertRaisesRegex(ValueError, "must set kv_alpha to null"):
                save_threshold_config(str(path), _config(kv_alpha=0.5))
            save_threshold_config(
                str(path),
                _config(
                    detector_method="kv_inversion",
                    inversion_source="kv",
                    kv_alpha=0.25,
                ),
            )
            with self.assertRaisesRegex(ValueError, "kv_alpha"):
                load_threshold_config(
                    str(path), inversion_source="kv", kv_alpha=0.5
                )


if __name__ == "__main__":
    unittest.main()
