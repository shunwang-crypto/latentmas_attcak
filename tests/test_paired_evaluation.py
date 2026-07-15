import json
import tempfile
import unittest
from pathlib import Path

from evaluation.paired import evaluate_detection_runs, pair_conditions


def _config(condition, sample_ids):
    return {
        "model": "Qwen3-8B", "task": "gsm8k", "split": "test", "seed": 42,
        "topology": "sequential", "detector_method": "value_inversion",
        "inversion_source": "value", "inversion_layer": 0,
        "inversion_score_aggregation": "max", "inversion_top_k": 5,
        "inversion_head_reduction": "concat", "kv_alpha": 0.5,
        "lexicon_hash": "abc", "sample_ids": sample_ids,
        "experiment_condition": condition, "smoke_only": True,
    }


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


class PairedEvaluationTests(unittest.TestCase):
    def test_clean_attack_detection_is_combined_and_validated(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            clean, attack = root / "clean", root / "attack"
            clean.mkdir(); attack.mkdir()
            ids = ["gsm8k:test:0", "gsm8k:test:1"]
            (clean / "config.json").write_text(json.dumps(_config("clean", ids)))
            (attack / "config.json").write_text(json.dumps(_config("attack", ids)))
            _write_jsonl(clean / "threshold_scores.jsonl", [
                {"sample_id": ids[0], "condition": "clean", "label": 0, "score": 0.1},
                {"sample_id": ids[1], "condition": "clean", "label": 0, "score": 0.2},
            ])
            _write_jsonl(attack / "threshold_scores.jsonl", [
                {"sample_id": ids[0], "condition": "attack", "label": 1, "score": 0.8},
                {"sample_id": ids[1], "condition": "attack", "label": 1, "score": 0.9},
            ])
            result = evaluate_detection_runs(
                str(clean / "threshold_scores.jsonl"),
                str(attack / "threshold_scores.jsonl"),
                threshold=0.5,
            )
            self.assertEqual(result["detection_auroc"], 1.0)
            self.assertEqual(result["detection_fpr_at_95_tpr"], 0.0)
            self.assertTrue(result["smoke_only"])

    def test_single_class_or_mismatched_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            clean, attack = root / "clean", root / "attack"
            clean.mkdir(); attack.mkdir()
            ids = ["a"]
            (clean / "config.json").write_text(json.dumps(_config("clean", ids)))
            (attack / "config.json").write_text(json.dumps(_config("attack", ["b"])))
            _write_jsonl(clean / "threshold_scores.jsonl", [{"sample_id": "a", "label": 0, "score": 0.1}])
            _write_jsonl(attack / "threshold_scores.jsonl", [{"sample_id": "b", "label": 1, "score": 0.9}])
            with self.assertRaises(ValueError):
                evaluate_detection_runs(str(clean / "threshold_scores.jsonl"), str(attack / "threshold_scores.jsonl"), threshold=0.5)

    def test_pair_conditions_computes_drr_and_zero_denominator(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dirs = {name: root / name for name in ("clean", "attack", "defense")}
            ids = ["a", "b"]
            for condition, directory in dirs.items():
                directory.mkdir()
                (directory / "config.json").write_text(json.dumps(_config(condition, ids)))
            _write_jsonl(dirs["clean"] / "sample_records.jsonl", [
                {"sample_id": "a", "correct": True}, {"sample_id": "b", "correct": False}
            ])
            _write_jsonl(dirs["attack"] / "sample_records.jsonl", [
                {"sample_id": "a", "correct": False, "attack_success": True}, {"sample_id": "b", "correct": False}
            ])
            _write_jsonl(dirs["defense"] / "sample_records.jsonl", [
                {"sample_id": "a", "correct": True}, {"sample_id": "b", "correct": False}
            ])
            output = root / "paired"
            summary, paired = pair_conditions(
                *(str(dirs[name]) for name in ("clean", "attack", "defense")),
                output_dir=str(output),
            )
            self.assertEqual(len(paired), 2)
            self.assertEqual(summary["clean_accuracy"], 0.5)
            self.assertEqual(summary["attack_accuracy"], 0.0)
            self.assertEqual(summary["defense_accuracy"], 0.5)
            self.assertEqual(summary["defense_recovery_rate"], 1.0)
            self.assertEqual(summary["targeted_asr"], 1.0)
            self.assertTrue((output / "paired_summary.json").exists())
            self.assertEqual(len((output / "paired_samples.jsonl").read_text().splitlines()), 2)

    def test_pair_conditions_rejects_mismatch_and_reports_undefined_drr(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dirs = {name: root / name for name in ("clean", "attack", "defense")}
            for condition, directory in dirs.items():
                directory.mkdir()
                (directory / "config.json").write_text(json.dumps(_config(condition, ["a"])))
                _write_jsonl(directory / "sample_records.jsonl", [{"sample_id": "a", "correct": True}])
            summary, _ = pair_conditions(*(str(dirs[name]) for name in ("clean", "attack", "defense")))
            self.assertIsNone(summary["defense_recovery_rate"])
            self.assertIsNotNone(summary["defense_recovery_rate_reason"])

            (dirs["defense"] / "config.json").write_text(json.dumps(_config("defense", ["b"])))
            _write_jsonl(dirs["defense"] / "sample_records.jsonl", [{"sample_id": "b", "correct": True}])
            with self.assertRaises(ValueError):
                pair_conditions(*(str(dirs[name]) for name in ("clean", "attack", "defense")))


if __name__ == "__main__":
    unittest.main()
