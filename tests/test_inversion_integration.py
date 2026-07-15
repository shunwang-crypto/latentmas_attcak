import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiment_utils import RevisionRecorder
from revision_pipeline import record_segment


class InversionIntegrationTests(unittest.TestCase):
    def test_disabled_pipeline_preserves_cache_identity(self):
        owner = SimpleNamespace(revision_auditor=None, representation_detector=None)
        cache = object()
        returned, outputs, pruned = record_segment(
            owner,
            past_kv=cache,
            segment={"start": 0, "length": 1},
            batch=[{}],
        )
        self.assertIs(returned, cache)
        self.assertEqual(outputs, [])
        self.assertEqual(pruned, [])

    def test_key_inversion_without_positions_fails(self):
        owner = SimpleNamespace(
            revision_auditor=object(),
            representation_detector=None,
            inversion_source="key",
        )
        with self.assertRaisesRegex(RuntimeError, "position metadata"):
            record_segment(
                owner,
                past_kv=object(),
                segment={"start": 0, "length": 1},
                batch=[{}],
            )


if __name__ == "__main__":
    unittest.main()
