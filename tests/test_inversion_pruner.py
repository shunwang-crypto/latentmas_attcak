import unittest

import torch

from defense.inversion_pruner import InversionPruner
from defense.attention_pruner import AttentionPruner
from experiment_utils import PositionMetadata


def _cache(length=6):
    key = torch.arange(length, dtype=torch.float32).reshape(1, 1, length, 1)
    return ((key.clone(), key.clone()),)


class InversionPrunerTests(unittest.TestCase):
    def test_attention_cache_length_uses_modern_cache_api(self):
        class ModernCache:
            def get_seq_length(self):
                return 17

        self.assertEqual(AttentionPruner._cache_length(ModernCache()), 17)

    def test_budget_and_position_metadata_stay_aligned(self):
        metadata = PositionMetadata([[0, 1, 2, 3, 4, 5]])
        pruner = InversionPruner(threshold=0.5, max_prune_ratio=0.5)
        cleaned, indices, _, ratio = pruner.prune(
            _cache(),
            segment_start=1,
            segment_length=4,
            semantic_scores=[0.9, 0.8, 0.7, 0.1],
            position_metadata=metadata,
        )
        self.assertEqual(indices, [1, 2])
        self.assertEqual(cleaned[0][0].shape[-2], 4)
        self.assertEqual(metadata.positions, [[0, 3, 4, 5]])
        self.assertEqual(ratio, 0.5)

    def test_combined_requires_aligned_attention(self):
        pruner = InversionPruner(threshold=0.5)
        with self.assertRaises(ValueError):
            pruner.select_indices([0.1, 0.9], segment_start=0, strategy="combined")
        with self.assertRaises(ValueError):
            pruner.select_indices(
                [0.1, 0.9], segment_start=0, strategy="combined", attention_scores=[0.2]
            )

    def test_prefix_protection(self):
        pruner = InversionPruner(threshold=0.1, protect_prefix=2)
        indices, _ = pruner.select_indices([1.0, 1.0, 1.0], segment_start=5)
        self.assertEqual(indices, [7])

    def test_segment_rollback_removes_same_range_from_all_layers(self):
        layer0 = _cache(length=6)[0]
        layer1 = tuple(tensor + 10 for tensor in layer0)
        metadata = PositionMetadata([[0, 1, 2, 3, 4, 5]])
        pruner = InversionPruner(threshold=0.5)
        cleaned, indices, ratio = pruner.rollback_segment(
            (layer0, layer1),
            segment_start=2,
            segment_length=3,
            position_metadata=metadata,
        )
        self.assertEqual(indices, [2, 3, 4])
        self.assertEqual(ratio, 1.0)
        self.assertTrue(all(layer[0].shape[-2] == 3 for layer in cleaned))
        self.assertTrue(all(layer[1].shape[-2] == 3 for layer in cleaned))
        self.assertEqual(metadata.positions, [[0, 1, 5]])


if __name__ == "__main__":
    unittest.main()
