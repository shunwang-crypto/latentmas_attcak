import unittest
from unittest import mock

import torch

from attacks.direct_inversion import (
    KVInversionEngine,
    _apply_inverse_rotary_from_cos_sin,
    _orient_projection,
    reconstruct_token_from_kv_cache,
    reconstruct_topk_from_kv_cache,
)


class DirectInversionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_projection_layouts_include_square_hf(self):
        hf = torch.randn(6, 4)
        torch.testing.assert_close(
            _orient_projection(hf, 4, "hf_out_in"), hf.T
        )
        hidden_out = torch.randn(4, 6)
        torch.testing.assert_close(
            _orient_projection(hidden_out, 4, "hidden_out"), hidden_out
        )
        square = torch.randn(4, 4)
        torch.testing.assert_close(
            _orient_projection(square, 4, "hf_out_in"), square.T
        )
        with self.assertRaises(ValueError):
            _orient_projection(square, 4, "auto")

    def test_topk_and_legacy_top1_match(self):
        hidden_dim, out_dim, vocab = 12, 8, 31
        weight = torch.randn(out_dim, hidden_dim)
        embeddings = torch.randn(vocab, hidden_dim)
        target = 9
        cache = (embeddings[target] @ weight.T).reshape(2, 4)
        ids, scores, hidden, note = reconstruct_topk_from_kv_cache(
            cache, weight, embeddings, top_k=5
        )
        legacy_id, legacy_score, legacy_note = reconstruct_token_from_kv_cache(
            cache, weight, embeddings
        )
        self.assertEqual(ids[0], target)
        self.assertEqual(legacy_id, ids[0])
        self.assertAlmostEqual(legacy_score, scores[0], places=6)
        self.assertEqual(legacy_note, note)
        self.assertEqual(hidden.dtype, torch.float32)
        self.assertTrue(all(a >= b for a, b in zip(scores, scores[1:])))

    def test_engine_caches_pinv_and_prototypes(self):
        hidden_dim, out_dim, vocab = 10, 6, 19
        weight = torch.randn(out_dim, hidden_dim)
        embeddings = torch.randn(vocab, hidden_dim)
        cache = (embeddings[3] @ weight.T).reshape(2, 3)
        engine = KVInversionEngine(weight, embeddings)
        with mock.patch("torch.linalg.pinv", wraps=torch.linalg.pinv) as pinv:
            first = engine.reconstruct(cache, top_k=3)
            second = engine.reconstruct(cache, top_k=3)
        self.assertEqual(first["token_ids"], second["token_ids"])
        self.assertEqual(pinv.call_count, 1)
        self.assertEqual(len(engine._prototype_cache), 1)
        self.assertEqual(first["hidden"].dtype, torch.float32)

    def test_bfloat16_inputs_keep_float32_reconstruction(self):
        hidden_dim, out_dim, vocab = 8, 4, 13
        weight = torch.randn(out_dim, hidden_dim).to(torch.bfloat16)
        embeddings = torch.randn(vocab, hidden_dim).to(torch.bfloat16)
        cache = (embeddings[2].float() @ weight.float().T).reshape(1, 4).to(torch.bfloat16)
        engine = KVInversionEngine(weight, embeddings)
        result = engine.reconstruct(cache)
        self.assertEqual(result["hidden"].dtype, torch.float32)
        self.assertTrue(all(x.dtype == torch.float32 for x in engine._pinv_cache.values()))

    def test_inverse_rope_with_scaled_cos_sin(self):
        x = torch.randn(8)
        angle = torch.randn(4)
        scale = 1.7
        cos_half = angle.cos() * scale
        sin_half = angle.sin() * scale
        cos = torch.cat([cos_half, cos_half])
        sin = torch.cat([sin_half, sin_half])
        x1, x2 = x[:4], x[4:]
        rotated = torch.cat(
            [x1 * cos_half - x2 * sin_half, x2 * cos_half + x1 * sin_half]
        )
        restored = _apply_inverse_rotary_from_cos_sin(rotated, cos, sin)
        torch.testing.assert_close(restored, x, atol=1e-6, rtol=1e-6)
        with self.assertRaises(ValueError):
            _apply_inverse_rotary_from_cos_sin(rotated, cos.repeat(2, 1), sin.repeat(2, 1))

    def test_engine_head_selection_and_validation(self):
        hidden_dim, heads, head_dim, vocab = 9, 3, 2, 17
        weight = torch.randn(heads * head_dim, hidden_dim)
        embeddings = torch.randn(vocab, hidden_dim)
        cache = (embeddings[5] @ weight.T).reshape(heads, head_dim)
        engine = KVInversionEngine(weight, embeddings)
        result = engine.reconstruct(cache, head_indices=[2, 0], top_k=3)
        self.assertEqual(len(result["token_ids"]), 3)
        for invalid in ([], [-1], [0, 0], [3]):
            with self.assertRaises(ValueError):
                engine.reconstruct(cache, head_indices=invalid)

    def test_per_head_mean_is_invariant_to_positive_head_scales(self):
        hidden_dim, heads, head_dim, vocab = 12, 3, 3, 23
        weight = torch.randn(heads * head_dim, hidden_dim)
        embeddings = torch.randn(vocab, hidden_dim)
        cache = (embeddings[4] @ weight.T).reshape(heads, head_dim)
        scaled = cache * torch.tensor([0.2, 3.0, 11.0]).unsqueeze(1)
        engine = KVInversionEngine(weight, embeddings)
        base = engine.reconstruct(cache, head_reduction="mean", return_score_vector=True)
        changed = engine.reconstruct(scaled, head_reduction="mean", return_score_vector=True)
        torch.testing.assert_close(base["score_vector"], changed["score_vector"], atol=1e-5, rtol=1e-5)
        self.assertIsNone(base["hidden"])

    def test_projection_scale_compensation_matches_manual_division(self):
        hidden_dim, heads, head_dim, vocab = 8, 2, 4, 17
        weight = torch.randn(heads * head_dim, hidden_dim)
        embeddings = torch.randn(vocab, hidden_dim)
        raw = (embeddings[6] @ weight.T).reshape(heads, head_dim)
        scale = torch.tensor([0.5, 0.8, 1.2, 1.5])
        observed = raw * scale
        engine = KVInversionEngine(weight, embeddings)
        compensated = engine.reconstruct(observed, projection_output_scale=scale)
        manual = engine.reconstruct(observed / scale)
        self.assertEqual(compensated["token_ids"], manual["token_ids"])
        torch.testing.assert_close(compensated["hidden"], manual["hidden"])

    def test_returned_score_vector_matches_topk(self):
        hidden_dim, heads, head_dim, vocab = 8, 2, 3, 19
        weight = torch.randn(heads * head_dim, hidden_dim)
        embeddings = torch.randn(vocab, hidden_dim)
        cache = (embeddings[2] @ weight.T).reshape(heads, head_dim)
        engine = KVInversionEngine(weight, embeddings)
        result = engine.reconstruct(cache, top_k=5, return_score_vector=True)
        scores, ids = torch.topk(result["score_vector"], k=5)
        self.assertEqual(result["token_ids"], ids.tolist())
        torch.testing.assert_close(torch.tensor(result["scores"]), scores.cpu())

    def test_invalid_reduction_and_zero_projection_scale(self):
        weight = torch.randn(4, 6)
        embeddings = torch.randn(11, 6)
        cache = torch.randn(2, 2)
        engine = KVInversionEngine(weight, embeddings)
        with self.assertRaises(ValueError):
            engine.reconstruct(cache, head_reduction="median")
        with self.assertRaises(ValueError):
            engine.reconstruct(cache, projection_output_scale=torch.tensor([1.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
