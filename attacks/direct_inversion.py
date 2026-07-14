from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

def _apply_inverse_rotary_pos_emb(k, dim, pos_id, theta=10000.0):
    """
    Applies Inverse Rotary Positional Embedding to a vector k.
    Assuming Llama/Qwen style rotation (split-half).
    
    k: [head_dim]
    """
    device = k.device
    
    # Generate frequencies
    # Qwen/Llama use half-dimension frequencies for creating cos/sin pairs
    # inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    # Using float32 for precision during calculation
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float().to(device) / dim))
    
    # Create the rotation angle for this position
    # pos_id is integer
    t = torch.tensor([pos_id], device=device, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", t, inv_freq) # [1, dim/2]
    freqs = freqs.squeeze(0) # [dim/2]
    
    emb = torch.cat((freqs, freqs), dim=0) # [dim]
    
    # Cast back to input dtype for operations if needed, or keep float
    cos = emb.cos().to(k.dtype)
    sin = emb.sin().to(k.dtype)
    
    # Llama/Qwen rotation logic (standard rotate_half):
    # x1 = x[:half], x2 = x[half:]
    # out = cat(x1 * cos - x2 * sin, x2 * cos + x1 * sin)
    #
    # We want to INVERT this.
    # Given out1, out2
    # out1 = x1 c - x2 s
    # out2 = x2 c + x1 s
    # 
    # Solve for x1, x2:
    # out1 * c + out2 * s = x1 c^2 - x2 sc + x2 sc + x1 s^2 = x1 (c^2 + s^2) = x1
    # out2 * c - out1 * s = x2 c^2 + x1 sc - (x1 sc - x2 s^2) = x2 (c^2 + s^2) = x2
    
    # So Inverse is:
    # x1 = out1 * cos + out2 * sin
    # x2 = out2 * cos - out1 * sin
    
    half = dim // 2
    k1 = k[:half]
    k2 = k[half:]
    
    # Note: sin, cos here are already concatenated [dim], we need to slice them too or use half size
    cos1 = cos[:half]
    sin1 = sin[:half]
    
    out1 = k1 * cos1 + k2 * sin1
    out2 = k2 * cos1 - k1 * sin1
    
    return torch.cat([out1, out2])


def _apply_inverse_rotary_from_cos_sin(
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Invert a Llama/Qwen-style ``rotate_half`` operation using model cos/sin.

    ``cos`` and ``sin`` may contain leading batch/head dimensions; their final
    dimension must equal the attention head dimension. Passing the values used
    by the model avoids reconstructing model-specific RoPE scaling locally.
    """
    if cos.numel() != cos.shape[-1] or sin.numel() != sin.shape[-1]:
        raise ValueError(
            "Pass cos/sin for exactly one token position; select the batch/position before inversion"
        )
    cos = cos.to(device=k.device, dtype=torch.float32).reshape(-1)
    sin = sin.to(device=k.device, dtype=torch.float32).reshape(-1)
    if cos.numel() != k.numel() or sin.numel() != k.numel():
        raise ValueError(
            f"RoPE cos/sin dim ({cos.numel()}, {sin.numel()}) does not match head dim {k.numel()}"
        )
    k_f32 = k.to(torch.float32)
    half = k_f32.numel() // 2
    if k_f32.numel() % 2:
        raise ValueError(f"RoPE head dimension must be even, got {k_f32.numel()}")
    k1, k2 = k_f32[:half], k_f32[half:]
    c, s = cos[:half], sin[:half]
    denom = (c.square() + s.square()).clamp_min(torch.finfo(torch.float32).eps)
    return torch.cat([(k1 * c + k2 * s) / denom, (k2 * c - k1 * s) / denom])


@torch.no_grad()
def get_model_rotary_cos_sin(
    model: object,
    position_ids: torch.Tensor,
    *,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return config-aware RoPE cos/sin from a Hugging Face decoder model.

    The caller must retain ``position_ids`` alongside cache positions. This
    helper intentionally does not infer positions from physical cache indices.
    """
    base = getattr(model, "model", model)
    rotary = getattr(base, "rotary_emb", None)
    if rotary is None:
        raise AttributeError("Could not locate model.model.rotary_emb")
    if position_ids.dim() == 1:
        position_ids = position_ids.unsqueeze(0)
    position_ids = position_ids.to(device=device, dtype=torch.long)
    dummy = torch.empty(
        (*position_ids.shape, head_dim), device=device, dtype=dtype
    )
    cos, sin = rotary(dummy, position_ids)
    return cos.to(torch.float32), sin.to(torch.float32)


def _orient_projection(
    W_weight: torch.Tensor,
    hidden_dim: int,
    weight_layout: str = "hf_out_in",
) -> torch.Tensor:
    """Return a projection in ``[hidden_dim, projection_dim]`` layout.

    Hugging Face ``nn.Linear.weight`` uses ``[out_dim, in_dim]``. Shape-only
    inference is ambiguous for square projections, so the public API defaults
    explicitly to the Hugging Face layout.
    """
    if weight_layout == "hf_out_in":
        if W_weight.shape[1] != hidden_dim:
            raise ValueError(
                f"HF projection shape {tuple(W_weight.shape)} must have in_dim={hidden_dim}"
            )
        return W_weight.T
    if weight_layout == "hidden_out":
        if W_weight.shape[0] != hidden_dim:
            raise ValueError(
                f"hidden_out projection shape {tuple(W_weight.shape)} must start with {hidden_dim}"
            )
        return W_weight
    if weight_layout == "auto" and W_weight.shape[0] != W_weight.shape[1]:
        if W_weight.shape[0] == hidden_dim:
            return W_weight
        if W_weight.shape[1] == hidden_dim:
            return W_weight.T
    if weight_layout == "auto":
        raise ValueError("Cannot infer projection layout for a square matrix; specify weight_layout")
    raise ValueError(
        f"Unknown weight_layout={weight_layout!r}; expected hf_out_in, hidden_out, or auto"
    )


@torch.no_grad()
def reconstruct_hidden_from_kv_cache(
    intercepted_key_vector: torch.Tensor,
    W_k_weight: torch.Tensor,
    hidden_dim: int,
    *,
    head_indices: Optional[Sequence[int]] = None,
    position_id: int = -1,
    rope_base: float = 10000.0,
    head_dim: Optional[int] = None,
    projection_pinv: Optional[torch.Tensor] = None,
    weight_layout: str = "hf_out_in",
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    projection_output_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, str]:
    """Reconstruct the fp32 hidden vector behind a K/V cache slice (no cosine).

    Returns ``(reconstructed_hidden [hidden_dim] fp32, note)``. The cosine
    ranking is deliberately kept out of this helper so that multi-head
    reductions can score each head independently before aggregating.

    ``projection_output_scale`` divides out a per-dimension projection-output
    scale (Qwen3 applies a per-head ``k_norm`` RMSNorm after ``k_proj``; passing
    its learned weight removes the learned component). The per-vector RMS scalar
    of ``k_norm`` cannot be recovered from the cache and is intentionally left to
    a scale-invariant reduction (single head or per-head-mean cosine).
    """
    device = intercepted_key_vector.device
    W_k_weight = W_k_weight.to(device)

    # --- Step 0: Input Sanitization ---
    if intercepted_key_vector.dim() == 1:
        intercepted_key_vector = intercepted_key_vector.unsqueeze(0)

    num_heads_in_input = intercepted_key_vector.shape[0]
    actual_head_dim = intercepted_key_vector.shape[1]

    if head_dim and head_dim != actual_head_dim:
        raise ValueError(f"Explicit head_dim {head_dim} != tensor shape {actual_head_dim}")
    head_dim = actual_head_dim

    if head_indices is None:
        head_indices = list(range(num_heads_in_input))
    else:
        head_indices = [int(x) for x in head_indices]
    if not head_indices:
        raise ValueError("head_indices must not be empty")
    if len(set(head_indices)) != len(head_indices) or any(x < 0 for x in head_indices):
        raise ValueError(f"head_indices must be unique non-negative integers, got {head_indices}")
    if len(head_indices) != num_heads_in_input:
        raise ValueError(f"head_indices length {len(head_indices)} != input tensor rows {num_heads_in_input}")

    def _compensate(vec: torch.Tensor) -> torch.Tensor:
        if projection_output_scale is None:
            return vec
        scale = projection_output_scale.to(device=vec.device, dtype=torch.float32).reshape(-1)
        if scale.numel() != head_dim:
            raise ValueError(
                f"projection_output_scale dim {scale.numel()} != head_dim {head_dim}"
            )
        eps = torch.finfo(torch.float32).eps
        if torch.any(scale.abs() <= eps):
            raise ValueError("projection_output_scale contains zero or near-zero values")
        return vec / scale

    # --- Step 1: Inverse RoPE (per head) + projection-output scale compensation ---
    k_vecs_restored = []
    if position_id >= 0:
        for i in range(num_heads_in_input):
            k_head = intercepted_key_vector[i]
            if rotary_cos is not None or rotary_sin is not None:
                if rotary_cos is None or rotary_sin is None:
                    raise ValueError("rotary_cos and rotary_sin must be provided together")
                k_restored = _apply_inverse_rotary_from_cos_sin(k_head, rotary_cos, rotary_sin)
            else:
                k_restored = _apply_inverse_rotary_pos_emb(
                    k_head.to(torch.float32), head_dim, position_id, rope_base
                )
            k_vecs_restored.append(_compensate(k_restored))
        note_suffix = f" w/ InvRoPE(pos={position_id}, {num_heads_in_input} heads)"
    else:
        for i in range(num_heads_in_input):
            k_vecs_restored.append(_compensate(intercepted_key_vector[i].to(torch.float32)))
        note_suffix = f" w/o RoPE ({num_heads_in_input} heads)"

    # k_vec_concat: [1, num_heads * head_dim]
    k_vec_concat = torch.cat(k_vecs_restored, dim=0).unsqueeze(0)

    # --- Step 2: Prepare Weight Matrix ---
    W_oriented = _orient_projection(W_k_weight, hidden_dim, weight_layout=weight_layout)
    w_out_dim = W_oriented.shape[1]

    # --- Step 3: Slice and Concatenate Weight columns for the selected heads ---
    w_cols = []
    for h_idx in head_indices:
        start = h_idx * head_dim
        end = start + head_dim
        if end > w_out_dim:
            raise ValueError(f"Head index {h_idx} out of bounds.")
        w_cols.append(W_oriented[:, start:end])
    W_subset = torch.cat(w_cols, dim=1)

    # --- Step 4: Pseudo-Inverse (float32; BF16 pinv changes nearest-token rankings) ---
    if projection_pinv is None:
        W_pinv = torch.linalg.pinv(W_subset.to(torch.float32))
    else:
        expected = (W_subset.shape[1], W_subset.shape[0])
        if tuple(projection_pinv.shape) != expected:
            raise ValueError(
                f"projection_pinv has shape {tuple(projection_pinv.shape)}, expected {expected}"
            )
        W_pinv = projection_pinv.to(device=device, dtype=torch.float32)

    # --- Step 5: Reconstruct ---
    reconstructed_hidden = torch.matmul(k_vec_concat.to(torch.float32), W_pinv)  # [1, hidden]
    return reconstructed_hidden[0], f"Multi-Head Inversion {note_suffix}"


@torch.no_grad()
def reconstruct_topk_from_kv_cache(
    intercepted_key_vector: torch.Tensor,
    W_k_weight: torch.Tensor,
    embedding_matrix: torch.Tensor,
    head_indices: Optional[Sequence[int]] = None,
    position_id: int = -1,
    rope_base: float = 10000.0,
    head_dim: Optional[int] = None,
    top_k: int = 5,
    projection_pinv: Optional[torch.Tensor] = None,
    weight_layout: str = "hf_out_in",
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    normalized_prototypes: Optional[torch.Tensor] = None,
    projection_output_scale: Optional[torch.Tensor] = None,
) -> Tuple[List[int], List[float], torch.Tensor, str]:
    """
    Attempts to reconstruct the original token from a captured Key vector in the KV-cache.
    Supports Multi-Head Inversion (concatenated heads) for better accuracy.

    Args:
        intercepted_key_vector (torch.Tensor):
            Shape [num_heads_to_use, head_dim].
            Can be a single head [1, head_dim] or all heads [8, head_dim].
        W_k_weight (torch.Tensor): The model's raw Key projection weight matrix.
        embedding_matrix (torch.Tensor): The model's token embedding matrix.
        head_indices (list[int]): Indices of heads corresponding to the rows in intercepted_key_vector.
                                  If None, assumes 0..N-1.
        position_id (int): Token position for InvRoPE.
        rope_base (float): RoPE theta base.

    Returns:
        token_ids, cosine_scores, reconstructed_hidden, note
    """
    device = intercepted_key_vector.device
    hidden_dim = embedding_matrix.shape[1]
    reconstructed_hidden, note = reconstruct_hidden_from_kv_cache(
        intercepted_key_vector,
        W_k_weight,
        hidden_dim,
        head_indices=head_indices,
        position_id=position_id,
        rope_base=rope_base,
        head_dim=head_dim,
        projection_pinv=projection_pinv,
        weight_layout=weight_layout,
        rotary_cos=rotary_cos,
        rotary_sin=rotary_sin,
        projection_output_scale=projection_output_scale,
    )

    # --- Similarity ---
    reconstructed_norm = F.normalize(reconstructed_hidden.unsqueeze(0), p=2, dim=1)
    if normalized_prototypes is None:
        embedding_norm = F.normalize(
            embedding_matrix.to(device=device, dtype=torch.float32), p=2, dim=1
        )
    else:
        embedding_norm = normalized_prototypes.to(device=device, dtype=torch.float32)

    cosine_sims = torch.matmul(reconstructed_norm, embedding_norm.T)
    k = max(1, min(int(top_k), cosine_sims.shape[-1]))
    best_scores, best_indices = torch.topk(cosine_sims, k=k, dim=1)
    return (
        best_indices[0].tolist(),
        best_scores[0].tolist(),
        reconstructed_hidden,
        note,
    )


def reconstruct_token_from_kv_cache(
    intercepted_key_vector: torch.Tensor,
    W_k_weight: torch.Tensor,
    embedding_matrix: torch.Tensor,
    head_indices: Optional[Sequence[int]] = None,
    position_id: int = -1,
    rope_base: float = 10000.0,
    head_dim: Optional[int] = None,
    weight_layout: str = "hf_out_in",
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
) -> tuple[int, float, str]:
    """Backward-compatible Top-1 wrapper around :func:`reconstruct_topk_from_kv_cache`."""
    ids, scores, _, note = reconstruct_topk_from_kv_cache(
        intercepted_key_vector,
        W_k_weight,
        embedding_matrix,
        head_indices=head_indices,
        position_id=position_id,
        rope_base=rope_base,
        head_dim=head_dim,
        top_k=1,
        weight_layout=weight_layout,
        rotary_cos=rotary_cos,
        rotary_sin=rotary_sin,
    )
    return ids[0], scores[0], note


class KVInversionEngine:
    """Reusable inversion engine with cached pseudo-inverses.

    Computing ``pinv(W)`` once per token made the previous auditor prohibitively
    expensive. This class caches it per projection/head selection and exposes
    token-level Top-k records needed by reconstruction and pruning experiments.
    """

    def __init__(
        self,
        projection_weight: torch.Tensor,
        embedding_matrix: torch.Tensor,
        *,
        weight_layout: str = "hf_out_in",
        prototype_matrix: Optional[torch.Tensor] = None,
    ):
        self.projection_weight = projection_weight
        self.embedding_matrix = embedding_matrix
        self.prototype_matrix = embedding_matrix if prototype_matrix is None else prototype_matrix
        self.weight_layout = weight_layout
        self._pinv_cache: Dict[Tuple[Tuple[int, ...], int, str], torch.Tensor] = {}
        self._prototype_cache: Dict[str, torch.Tensor] = {}

    def _pinv(self, head_indices: Sequence[int], head_dim: int, device: torch.device) -> torch.Tensor:
        key = (tuple(int(x) for x in head_indices), int(head_dim), str(device))
        cached = self._pinv_cache.get(key)
        if cached is not None:
            return cached
        hidden_dim = self.embedding_matrix.shape[1]
        oriented = _orient_projection(
            self.projection_weight, hidden_dim, weight_layout=self.weight_layout
        )
        columns = [oriented[:, h * head_dim:(h + 1) * head_dim] for h in head_indices]
        if any(x.shape[1] != head_dim for x in columns):
            raise ValueError("Head selection exceeds projection output dimension")
        subset = torch.cat(columns, dim=1).to(device=device, dtype=torch.float32)
        pinv = torch.linalg.pinv(subset)
        self._pinv_cache[key] = pinv
        return pinv

    def _normalized_prototypes(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        cached = self._prototype_cache.get(key)
        if cached is None:
            cached = F.normalize(
                self.prototype_matrix.to(device=device, dtype=torch.float32), p=2, dim=1
            )
            self._prototype_cache[key] = cached
        return cached

    def _score_vector(self, hidden: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Cosine similarity of one reconstructed hidden vs every token prototype."""
        normalized = F.normalize(hidden.unsqueeze(0), p=2, dim=1)
        return torch.matmul(normalized, self._normalized_prototypes(device).T)[0]

    @torch.no_grad()
    def reconstruct(
        self,
        cache_vector: torch.Tensor,
        *,
        position_id: int = -1,
        rope_base: float = 10000.0,
        head_indices: Optional[Sequence[int]] = None,
        top_k: int = 5,
        rotary_cos: Optional[torch.Tensor] = None,
        rotary_sin: Optional[torch.Tensor] = None,
        projection_output_scale: Optional[torch.Tensor] = None,
        head_reduction: str = "concat",
        return_score_vector: bool = False,
    ) -> Dict[str, object]:
        """Reconstruct Top-k tokens from one cache position's ``[heads, head_dim]``.

        ``head_reduction``:
          - ``"concat"`` — invert all selected heads jointly (best for Value,
            which has no per-head norm; uses every head dimension as a
            constraint).
          - ``"mean"`` — invert each head separately and average the per-head
            cosine distributions. Correct for Qwen3 Key: ``k_norm`` normalizes
            each head independently, destroying the inter-head scale that
            ``concat`` relies on, so we aggregate scale-invariant per-head
            evidence instead.
        """
        if cache_vector.dim() == 1:
            cache_vector = cache_vector.unsqueeze(0)
        heads, head_dim = cache_vector.shape
        selected = list(range(heads)) if head_indices is None else [int(x) for x in head_indices]
        if len(set(selected)) != len(selected) or any(x < 0 or x >= heads for x in selected):
            raise ValueError(f"Invalid head_indices={selected} for cache with {heads} heads")
        if head_reduction not in {"concat", "mean"}:
            raise ValueError(f"head_reduction must be 'concat' or 'mean', got {head_reduction!r}")
        device = cache_vector.device

        def _hidden_for(subset: Sequence[int]) -> Tuple[torch.Tensor, str]:
            pinv = self._pinv(subset, head_dim, device)
            return reconstruct_hidden_from_kv_cache(
                cache_vector[list(subset)],
                self.projection_weight,
                self.embedding_matrix.shape[1],
                head_indices=list(subset),
                position_id=position_id,
                rope_base=rope_base,
                head_dim=head_dim,
                projection_pinv=pinv,
                weight_layout=self.weight_layout,
                rotary_cos=rotary_cos,
                rotary_sin=rotary_sin,
                projection_output_scale=projection_output_scale,
            )

        if head_reduction == "concat":
            hidden, note = _hidden_for(selected)
            score_vec = self._score_vector(hidden, device)
            hidden_out: Optional[torch.Tensor] = hidden
        else:
            score_acc: Optional[torch.Tensor] = None
            for h in selected:
                hidden_h, _ = _hidden_for([h])
                sv = self._score_vector(hidden_h, device)
                score_acc = sv if score_acc is None else score_acc + sv
            score_vec = score_acc / len(selected)
            note = f"Per-head-mean Inversion ({len(selected)} heads)"
            hidden_out = None

        k = max(1, min(int(top_k), score_vec.shape[-1]))
        best_scores, best_ids = torch.topk(score_vec, k=k)
        result: Dict[str, object] = {
            "token_ids": best_ids.tolist(),
            "scores": best_scores.tolist(),
            "hidden": hidden_out,
            "note": note,
            "head_reduction": head_reduction,
        }
        if return_score_vector:
            result["score_vector"] = score_vec
        return result
