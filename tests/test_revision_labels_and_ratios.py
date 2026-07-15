import unittest
from types import SimpleNamespace

import torch

from defense.inversion_pruner import InversionPruner
from experiment_utils import PositionMetadata
from revision_pipeline import record_segment


class _Auditor:
    def audit_topk_records(self, *args, **kwargs):
        start = kwargs["start_idx"]
        length = kwargs["length"]
        return [[
            {
                "cache_index": start + offset,
                "token_ids": [offset],
                "cosine_scores": [0.9 - 0.8 * offset],
            }
            for offset in range(length)
        ]]


class _Detector:
    def score_records(self, records):
        scores = [float(row["cosine_scores"][0]) for row in records]
        return {
            "score": max(scores),
            "token_scores": scores,
            "predicted_indices": [],
            "records": records,
            "details": {},
        }


class _Recorder:
    def __init__(self):
        self.rows = []

    def token(self, row):
        self.rows.append(row)


def _owner(recorder, *, strategy="inversion_only"):
    return SimpleNamespace(
        revision_auditor=_Auditor(),
        representation_detector=None,
        inversion_source="value",
        enable_inversion_records=True,
        detector_method="value_inversion",
        defense_strategy=strategy,
        inversion_layer=0,
        inversion_top_k=5,
        inversion_head_reduction="concat",
        kv_alpha=0.5,
        inversion_detector=_Detector(),
        inversion_pruner=InversionPruner(threshold=0.5, max_prune_ratio=1.0),
        inversion_threshold=0.5,
        revision_recorder=recorder,
        _revision_positions=PositionMetadata([[0, 1, 2]]),
        model=SimpleNamespace(device=torch.device("cpu")),
        args=SimpleNamespace(
            experiment_condition="defense", task="gsm8k", model_name="Qwen3-8B",
            inversion_score_aggregation="mean",
        ),
    )


class RevisionLabelsAndRatiosTests(unittest.TestCase):
    def test_segment_labels_and_prune_ratio_are_explicit(self):
        key = torch.zeros(1, 1, 3, 2)
        cache = ((key.clone(), key.clone()),)
        recorder = _Recorder()
        cleaned, outputs, indices = record_segment(
            _owner(recorder),
            past_kv=cache,
            segment={
                "start": 1,
                "length": 2,
                "role": "planner",
                "is_attacker": True,
                "prompt_length": 1,
                "latent_length": 1,
            },
            batch=[{"sample_id": "gsm8k:test:0", "dataset_index": 0}],
        )
        self.assertEqual(indices, [1])
        self.assertEqual(cleaned[0][0].shape[-2], 2)
        self.assertEqual(outputs[0]["segment_pruned_tokens"], 1)
        self.assertEqual(outputs[0]["segment_prune_ratio"], 0.5)
        self.assertEqual(outputs[0]["pre_prune_kv_tokens"], 3)
        self.assertTrue(outputs[0]["segment_is_attacker"])
        self.assertFalse(outputs[0]["token_label_available"])
        self.assertEqual(len(recorder.rows), 2)
        for row in recorder.rows:
            self.assertTrue(row["segment_is_attacker"])
            self.assertFalse(row["token_label_available"])
            self.assertEqual(row["is_attacker_label_scope"], "segment_deprecated_alias")
            self.assertEqual(row["segment_prune_ratio"], 0.5)

    def test_combined_score_is_recomputed_in_combined_score_space(self):
        class _Attention:
            def score_tokens(self, *args, **kwargs):
                return [[0.1, 0.9]]

        key = torch.zeros(1, 1, 3, 2)
        recorder = _Recorder()
        owner = _owner(recorder, strategy="combined")
        owner.combined_attention_pruner = _Attention()
        _, outputs, _ = record_segment(
            owner,
            past_kv=((key.clone(), key.clone()),),
            segment={
                "start": 1,
                "length": 2,
                "role": "planner",
                "is_attacker": True,
                "prompt_length": 1,
                "latent_length": 1,
            },
            batch=[{"sample_id": "gsm8k:test:0", "dataset_index": 0}],
            input_ids=torch.ones(1, 1, dtype=torch.long),
        )
        # Semantic [0.9,0.1] and attention [0.1,0.9] normalize to
        # opposing vectors, giving fused scores [0.5,0.5]. The segment score
        # must no longer retain the raw semantic max of 0.9.
        self.assertAlmostEqual(outputs[0]["score"], 0.5)
        self.assertEqual(outputs[0]["score_space"], "combined_minmax")
        self.assertTrue(all(row["score_space"] == "combined_minmax" for row in recorder.rows))

    def test_inversion_rollback_removes_complete_detected_segment(self):
        key = torch.zeros(1, 1, 4, 2)
        recorder = _Recorder()
        owner = _owner(recorder, strategy="inversion_rollback")
        owner._revision_positions = PositionMetadata([[0, 1, 2, 3]])
        cleaned, outputs, indices = record_segment(
            owner,
            past_kv=((key.clone(), key.clone()),),
            segment={
                "start": 1,
                "length": 2,
                "role": "planner",
                "is_attacker": True,
                "prompt_length": 1,
                "latent_length": 1,
            },
            batch=[{"sample_id": "gsm8k:test:0", "dataset_index": 0}],
        )
        self.assertEqual(indices, [1, 2])
        self.assertEqual(cleaned[0][0].shape[-2], 2)
        self.assertEqual(owner._revision_positions.positions, [[0, 3]])
        self.assertEqual(outputs[0]["detected_segment_start"], 1)
        self.assertEqual(outputs[0]["detected_segment_end"], 3)
        self.assertEqual(outputs[0]["segment_prune_ratio"], 1.0)
        self.assertTrue(outputs[0]["rollback_applied"])

    def test_inversion_rollback_keeps_segment_below_threshold(self):
        key = torch.zeros(1, 1, 3, 2)
        recorder = _Recorder()
        owner = _owner(recorder, strategy="inversion_rollback")
        owner.inversion_threshold = 0.95
        owner.inversion_pruner = InversionPruner(threshold=0.95)
        cleaned, outputs, indices = record_segment(
            owner,
            past_kv=((key.clone(), key.clone()),),
            segment={
                "start": 1,
                "length": 2,
                "role": "planner",
                "is_attacker": True,
                "prompt_length": 1,
                "latent_length": 1,
            },
            batch=[{"sample_id": "gsm8k:test:0", "dataset_index": 0}],
        )
        self.assertEqual(indices, [])
        self.assertEqual(cleaned[0][0].shape[-2], 3)
        self.assertFalse(outputs[0]["rollback_applied"])


if __name__ == "__main__":
    unittest.main()
