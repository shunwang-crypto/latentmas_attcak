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

def reconstruct_token_from_kv_cache(
    intercepted_key_vector: torch.Tensor,
    W_k_weight: torch.Tensor,
    embedding_matrix: torch.Tensor,
    head_indices: list[int] = None, # Changed: default None means "use all available in intercepted vector"
    # New Arguments for RoPE
    position_id: int = -1,  # If -1, assume no RoPE or skip.
    rope_base: float = 10000.0,
    head_dim: int = None # Optional explicit head_dim
) -> tuple[int, float, str]:
    """
    Attempts to reconstruct the original token from a captured Key vector in the KV-cache.
    Supports Multi-Head Inversion for better accuracy.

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
        tuple: (predicted_token_id, confidence_score, note)
    """
    
    # Ensure inputs are on the same device
    device = intercepted_key_vector.device
    W_k_weight = W_k_weight.to(device)
    embedding_matrix = embedding_matrix.to(device)
    
    # --- Step 0: Input Sanitization ---
    if intercepted_key_vector.dim() == 1:
        # [head_dim] -> [1, head_dim]
        intercepted_key_vector = intercepted_key_vector.unsqueeze(0)
    
    num_heads_in_input = intercepted_key_vector.shape[0]
    actual_head_dim = intercepted_key_vector.shape[1]
    
    if head_dim and head_dim != actual_head_dim:
        raise ValueError(f"Explicit head_dim {head_dim} != tensor shape {actual_head_dim}")
    head_dim = actual_head_dim

    if head_indices is None:
        head_indices = list(range(num_heads_in_input))
        
    if len(head_indices) != num_heads_in_input:
        raise ValueError(f"head_indices length {len(head_indices)} != input tensor rows {num_heads_in_input}")

    # --- Step 1: Inverse RoPE (per head) ---
    # Apply InvRoPE to each head vector individually
    k_vecs_restored = []
    
    if position_id >= 0:
        for i in range(num_heads_in_input):
            k_head = intercepted_key_vector[i]
            k_restored = _apply_inverse_rotary_pos_emb(k_head, head_dim, position_id, rope_base)
            k_vecs_restored.append(k_restored)
        note_suffix = f" w/ InvRoPE(pos={position_id}, {num_heads_in_input} heads)"
    else:
        k_vecs_restored = [intercepted_key_vector[i] for i in range(num_heads_in_input)]
        note_suffix = f" w/o RoPE ({num_heads_in_input} heads)"
        
    # k_vec_concat: [1, num_heads * head_dim]
    k_vec_concat = torch.cat(k_vecs_restored, dim=0).unsqueeze(0) 

    # --- Step 2: Prepare Weight Matrix ---
    vocab_size, hidden_dim = embedding_matrix.shape
    
    # Determine Orientation
    if W_k_weight.shape[0] == hidden_dim:
        W_oriented = W_k_weight # [hidden, total_heads * head_dim]
        w_out_dim = W_k_weight.shape[1]
    elif W_k_weight.shape[1] == hidden_dim:
        W_oriented = W_k_weight.T # Transpose to [hidden, out]
        w_out_dim = W_oriented.shape[1]
    else:
        raise ValueError("W_k shape mismatch with hidden_dim")

    # --- Step 3: Slice and Concatenate Weights ---
    # We need to pick the columns corresponding to the heads we have
    # W_k_subset will be [hidden_dim, num_heads_used * head_dim]
    
    w_cols = []
    for h_idx in head_indices:
        start = h_idx * head_dim
        end = start + head_dim
        if end > w_out_dim:
             raise ValueError(f"Head index {h_idx} out of bounds.")
        w_cols.append(W_oriented[:, start:end])
        
    # Concatenate columns: [hidden_dim, total_dim]
    W_subset = torch.cat(w_cols, dim=1)

    # --- Step 4: Compute Pseudo-Inverse ---
    # W_subset is (H, D_sub). pinv -> (D_sub, H)
    # K_concat is (1, D_sub).
    # X_approx = K @ pinv(W)
    
    original_dtype = W_subset.dtype
    # Use float32 for stability
    W_subset_f32 = W_subset.to(torch.float32)
    W_pinv = torch.linalg.pinv(W_subset_f32).to(original_dtype)
    
    # --- Step 5: Reconstruct ---
    reconstructed_hidden = torch.matmul(k_vec_concat, W_pinv) # [1, hidden]

    # --- Step 6: Similarity ---
    reconstructed_norm = F.normalize(reconstructed_hidden, p=2, dim=1)
    embedding_norm = F.normalize(embedding_matrix, p=2, dim=1)
    
    cosine_sims = torch.matmul(reconstructed_norm, embedding_norm.T)
    best_score, best_idx = torch.max(cosine_sims, dim=1)
    
    return best_idx.item(), best_score.item(), f"Multi-Head Inversion {note_suffix}"
