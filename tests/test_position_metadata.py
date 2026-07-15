import unittest

import torch

from experiment_utils import PositionMetadata


class PositionMetadataTests(unittest.TestCase):
    def test_append_prune_rollback_and_keep_tail(self):
        metadata = PositionMetadata.empty(1)
        metadata.append([[0, 1, 2, 3]])
        metadata.remove_indices([[1]])
        self.assertEqual(metadata.positions, [[0, 2, 3]])
        metadata.truncate(2)
        self.assertEqual(metadata.positions, [[0, 2]])
        metadata.append([[8, 9]])
        metadata.keep_tail(2)
        self.assertEqual(metadata.positions, [[8, 9]])
        torch.testing.assert_close(metadata.tensor(torch.device("cpu")), torch.tensor([[8, 9]]))

    def test_invalid_mapping_fails_explicitly(self):
        metadata = PositionMetadata.empty(1)
        metadata.invalidate("unknown concat origin")
        with self.assertRaisesRegex(RuntimeError, "unknown concat origin"):
            metadata.tensor(torch.device("cpu"))

    def test_batch_mismatch_is_rejected(self):
        metadata = PositionMetadata.empty(2)
        with self.assertRaises(ValueError):
            metadata.append([[0]])


if __name__ == "__main__":
    unittest.main()
