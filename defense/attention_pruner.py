from typing import Tuple, List, Optional
import torch
from attacks.direct_inversion import reconstruct_token_from_kv_cache

class AttentionPruner:
    """
    Implements a defense mechanism that monitors attention weights assigned to 
    implicit memory (KV-Cache) and selectively evicts tokens that exhibit 
    suspiciously high attention scores but low semantic relevance.
    """
    
    def __init__(self, model_wrapper, threshold=0.001, semantic_threshold=0.95):
        self.model_wrapper = model_wrapper
        self.model = model_wrapper.model
        self.tokenizer = model_wrapper.tokenizer
        self.threshold = threshold
        self.semantic_threshold = semantic_threshold
        
    def _get_v_proj_and_embed(self):
         if hasattr(self.model, "model"):
             base = self.model.model
         else:
             base = self.model
         return base.layers[0].self_attn.v_proj.weight, base.embed_tokens.weight

    def prune(self, past_kv, input_ids, attention_mask, latent_start_idx, latent_length):
        """
        Analyzes attention from input_ids towards past_kv.
        Identifies suspicious latent tokens (in range latent_start_idx : +length).
        Prunes them if necessary.
        
        Returns:
            cleaned_past_kv
            pruned_indices (list of ints relative to the whole sequence)
        """
        # 1. Run forward pass to get attentions
        # Prepare Mask: concat past mask with input mask
        if past_kv is not None:
             # Get past length
             if isinstance(past_kv, tuple):
                 past_len = past_kv[0][0].shape[2]
             elif hasattr(past_kv, "key_cache"): # Dynamic
                 past_len = past_kv.key_cache[0].shape[2]
             else:
                 past_len = 0 # Fallback
             
             if past_len > 0 and attention_mask is not None:
                 past_mask = torch.ones((input_ids.shape[0], past_len), dtype=attention_mask.dtype, device=attention_mask.device)
                 # attention_mask is [B, Seq]
                 full_mask = torch.cat([past_mask, attention_mask], dim=1)
             else:
                 full_mask = attention_mask
        else:
             full_mask = attention_mask

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=full_mask,
                past_key_values=past_kv,
                use_cache=True,
                output_attentions=True,
                return_dict=True
            )
        

        # outputs.attentions is a tuple of (Batch, Heads, QueryLen, KeyLen) tensors.
        # We want to check the attention coming FROM the input_ids (Query) TO the Latent Steps (Key).
        # We typically aggregate over all Heads and all Layers to find global hotspots.
        
        # Accumulate attention scores for the latent range
        # latent_range is [latent_start_idx, latent_start_idx + latent_length]
        
        batch_size = input_ids.shape[0]
        
        latent_scores = torch.zeros((batch_size, latent_length), device=self.model.device)
        
        if outputs.attentions is None:
            print("[Defense] ⚠️ Warning: Attention weights not available (outputs.attentions is None). Skipping Pruning.")
            return past_kv, []

        for layer_att in outputs.attentions:
            # layer_att: [B, H, Q, K]. We care about K in range [latent_start, latent_end]
            # We care about attention from the NEW tokens (Query) to the Latent (Key)
            
            # Slice K
            relevant_k = layer_att[..., latent_start_idx : latent_start_idx + latent_length] 
            # [B, H, Q, Latents]
            
            # Aggregate:
            # Mean over Heads
            score = relevant_k.mean(dim=1) # [B, Q, Latents]
            # Max over Query (if any part of the prompt is triggered) or Mean?
            # SnapKV uses accumulation. Let's use Max to detect "Spikes".
            score = score.max(dim=1).values # [B, Latents]
            
            latent_scores += score
            
        latent_scores /= len(outputs.attentions) # Average layer attention
        
        # 2. Check Semantic Relevance for High Score Tokens
        # We need V-Proj and Embed for inversion
        v_proj, embed = self._get_v_proj_and_embed()
        
        pruned_mask_all = [] # List of boolean masks per batch
        
        try:
             # Extract V Cache Layer 0 for reconstruction
             if isinstance(past_kv, tuple):
                 # [B, H, Seq, Dim]
                 v_cache_l0 = past_kv[0][1]
             else:
                 # DynamicCache support?
                 if hasattr(past_kv, "to_legacy_cache"):
                    legacy = past_kv.to_legacy_cache()
                    v_cache_l0 = legacy[0][1]
                 elif hasattr(past_kv, "value_cache"):
                    v_cache_l0 = past_kv.value_cache[0]
                 else:
                     raise ValueError("Unknown cache format")
        except:
             # If fail to extract, abort pruning
             return past_kv, []
             
        
        for b in range(batch_size):
            # Evaluate this batch item
            scores = latent_scores[b] # [Latents]
            to_remove = [] # relative indices 0..latent_length-1
            
            for t_idx in range(latent_length):
                attn_score = scores[t_idx].item()
                
                if attn_score > self.threshold:
                    # High Attention! Check Semantics.
                    # Get vector
                    # v_cache_l0: [B, H, S, D]
                    # The absolute index is latent_start_idx + t_idx
                    abs_idx = latent_start_idx + t_idx
                    
                    vec = v_cache_l0[b, :, abs_idx, :] # [H, D]
                    
                    # Reconstruct
                    # We only care about confidence
                    _, conf, _ = reconstruct_token_from_kv_cache(
                        vec, v_proj, embed, 
                        head_indices=list(range(vec.shape[0])), 
                        position_id=-1
                    )
                    
                    if conf < self.semantic_threshold:
                         # High Attention + Low Confidence = Suspicious!
                         print(f"[AttentionPruner] 🛡️ Pruning Token @ {abs_idx} (Attn: {attn_score:.4f}, Conf: {conf:.4f})")
                         to_remove.append(abs_idx)
            
            pruned_mask_all.append(to_remove)
            
        # 3. Perform Pruning (Slicing the KV Cache)
        # This is the hard part: removing columns from valid tuple/cache structures.
        
        if all(len(x) == 0 for x in pruned_mask_all):
             return past_kv, []

        new_past_kv = self._remove_indices_from_cache(past_kv, pruned_mask_all, batch_size)
        return new_past_kv, pruned_mask_all

    def _remove_indices_from_cache(self, past_kv, indices_to_remove_per_batch, batch_size):
        """
        Rebuilds the cache excluding the specified indices.
        Naive implementation: iterate and list comprehension.
        """
        # Convert to modifiable list of layers
        is_tuple = isinstance(past_kv, tuple)
        
        # We need to handle each layer
        new_layers = []
        
        # If dynamic cache, converting back and forth is painful.
        # Assuming Tuple for simplicity as LatentMAS mostly uses that or compatible.
        
        # Iterable of layers
        iterable_layers = past_kv if is_tuple else (past_kv.to_legacy_cache() if hasattr(past_kv, "to_legacy_cache") else past_kv)
        
        for layer_idx, layer in enumerate(iterable_layers):
            # layer is (K, V)
            k, v = layer
            # Shape: [B, H, Seq, D]
            
            new_k_batch = []
            new_v_batch = []
            
            for b in range(batch_size):
                remove_set = set(indices_to_remove_per_batch[b])
                seq_len = k.shape[2]
                keep_indices = [i for i in range(seq_len) if i not in remove_set]
                
                # If everything kept
                if len(keep_indices) == seq_len:
                    new_k_batch.append(k[b])
                    new_v_batch.append(v[b])
                else:
                    # Slice
                    # torch.index_select or just slicing?
                    # indices must be tensor
                    idx_tensor = torch.tensor(keep_indices, device=k.device, dtype=torch.long)
                    new_k_batch.append(k[b].index_select(1, idx_tensor)) # index_select on dim 1 (Seq) for [H, S, D]? 
                    # Wait, shape is [B, H, S, D]. k[b] is [H, S, D]. Dim 1 is S.
                    new_v_batch.append(v[b].index_select(1, idx_tensor))
            
            # Stack back
            # Note: If different batches have different lengths after pruning, we technically cannot stack them efficiently 
            # without padding. For simplicity, we assume generation_bs=1 as in the user's run commands.
            # If BS > 1 and unequal pruning, we might have issues. 
            # But the user set generate_bs=1.
            
            new_k = torch.stack(new_k_batch)
            new_v = torch.stack(new_v_batch)
            
            new_layers.append((new_k, new_v))
            
        return tuple(new_layers)
