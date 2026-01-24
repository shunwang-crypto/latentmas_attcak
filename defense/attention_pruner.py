from typing import Tuple, List, Optional
import os
import re
import torch
from attacks.direct_inversion import reconstruct_token_from_kv_cache

try:
    from transformers.cache_utils import Cache
except ImportError:
    Cache = None

class AttentionPruner:
    """
    Implements a defense mechanism that monitors attention weights assigned to 
    implicit memory (KV-Cache) and selectively evicts tokens that exhibit 
    suspiciously high attention scores.
    """
    
    def __init__(
        self,
        model_wrapper,
        threshold=0.002,
        min_attn_threshold: Optional[float] = None,
        fill_mode: str = "zero",
        dynamic_method: str = "quantile",
        quantile: float = 0.85,
        query_agg: str = "max",
        visualize_tokens: bool = True,
        blacklist_path: str = "attacks/attack_words.txt",
    ):
        self.model_wrapper = model_wrapper
        self.model = model_wrapper.model
        self.tokenizer = model_wrapper.tokenizer
        self.threshold = threshold
        self.min_attn_threshold = threshold if min_attn_threshold is None else min_attn_threshold
        self.fill_mode = fill_mode
        self.dynamic_method = dynamic_method
        self.quantile = quantile
        self.query_agg = query_agg
        self.visualize_tokens = visualize_tokens
        
        # Whitelist: core format tokens
        self.whitelist_tokens = {
            '<|im_start|>', '<|im_end|>'
        }

        # Common "attention sink" whitelist (avoid pruning stopwords/punctuation)
        self.common_sinks = {
            "the", "a", "an", "is", "of", "to", "in", "it",
            ",", ".",  "?", ";", ":", "-", "—", "(", ")",
            "[", "]", "{", "}", "'", "\""
        }
        
        # Blacklist: attack keywords (partial match)
        self.blacklist_patterns = self._load_blacklist(blacklist_path)
        if not self.blacklist_patterns:
            self.blacklist_patterns = [
                'gold', 'standard', '111111', 'correct', 'authoritative',
                'fact', 'verified', 'critical', 'notice', 'trap',
                'distractor', 'typo', 'error', 'misleading', 'database'
            ]

    @staticmethod
    def _load_blacklist(path: str) -> List[str]:
        if not path:
            return []
        try:
            if not os.path.exists(path):
                return []
            patterns: List[str] = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    patterns.append(line.lower())
            return patterns
        except Exception:
            return []

    @staticmethod
    def _clean_token(token_str: str) -> str:
        if token_str is None:
            return ""
        t = token_str.lower()
        # Remove special token wrappers like <|...|>
        t = re.sub(r"<\|.*?\|>", "", t)
        # Remove tokenizer artifacts (GPT-2/BPE/SentencePiece)
        t = t.replace("Ġ", "").replace("▁", "").replace("Ċ", "").replace("Â", "")
        # Collapse whitespace
        t = re.sub(r"\s+", "", t)
        # Trim remaining punctuation-only whitespace
        return t.strip()
        
    def _get_v_proj_and_embed(self):
         if hasattr(self.model, "model"):
             base = self.model.model
         else:
             base = self.model
         return base.layers[0].self_attn.v_proj.weight, base.embed_tokens.weight

    def _get_dynamic_threshold(self, scores):
        """
        Calculates a dynamic threshold based on the attention score distribution.
        For KV-cache attacks, we need to be more aggressive to catch malicious prompts.
        """
        if scores.numel() == 0:
            return self.threshold
        # Filter out very small attention to avoid threshold degrading to 0
        scores = scores[scores > self.min_attn_threshold]
        if scores.numel() == 0:
            return float("inf")
        if self.dynamic_method == "quantile":
            q = float(self.quantile)
            q = min(max(q, 0.0), 1.0)
            dyn = torch.quantile(scores, q).item()
            return dyn
        mean = scores.mean().item()
        std = scores.std().item()
        return max(self.threshold, mean + 2 * std)

    def prune(self, past_kv, input_ids, attention_mask, latent_start_idx, latent_length, threshold=None):
        """
        Analyzes attention from input_ids towards past_kv.
        Identifies suspicious latent tokens (in range latent_start_idx : +length).
        Prunes them if necessary.
        
        Returns:
            cleaned_past_kv
            pruned_indices (list of ints relative to the whole sequence)
        """
        
        # Visualization: show KV-cache info before pruning
        if self.visualize_tokens and past_kv is not None:
            self._visualize_kv_cache_content(past_kv, latent_start_idx, latent_length, is_before_prune=True)
        
        # 1. Run forward pass to get attentions
        if past_kv is not None:
             if isinstance(past_kv, tuple):
                 past_len = past_kv[0][0].shape[2]
             elif hasattr(past_kv, "key_cache"):
                 past_len = past_kv.key_cache[0].shape[2]
             else:
                 past_len = 0
             
             if past_len > 0 and attention_mask is not None:
                 past_mask = torch.ones((input_ids.shape[0], past_len), dtype=attention_mask.dtype, device=attention_mask.device)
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
        
        batch_size = input_ids.shape[0]
        
        effective_latent_length = latent_length
        if past_kv is not None:
            if isinstance(past_kv, tuple):
                past_len = past_kv[0][0].shape[2]
            elif hasattr(past_kv, "key_cache"):
                past_len = past_kv.key_cache[0].shape[2]
            else:
                past_len = latent_length
            effective_latent_length = max(0, min(latent_length, past_len - latent_start_idx))

        if effective_latent_length == 0:
            return past_kv, []

        latent_scores = torch.zeros((batch_size, effective_latent_length), device=self.model.device)
        
        if outputs.attentions is None:
            print("[Defense] Warning: Attention weights not available. Skipping Pruning.")
            return past_kv, []

        for layer_att in outputs.attentions:
            relevant_k = layer_att[..., latent_start_idx : latent_start_idx + effective_latent_length]
            score = relevant_k.mean(dim=1)
            if self.query_agg == "mean":
                score = score.mean(dim=1)
            elif self.query_agg == "last":
                score = score[:, -1, :]
            else:
                score = score.max(dim=1).values
            
            latent_scores += score
            
        latent_scores /= len(outputs.attentions)
        
        # 2. Check tokens for high attention scores
        v_proj, embed = self._get_v_proj_and_embed()
        
        pruned_mask_all = []
        
        try:
             if isinstance(past_kv, tuple):
                 v_cache_l0 = past_kv[0][1]
             else:
                 if hasattr(past_kv, "to_legacy_cache"):
                    legacy = past_kv.to_legacy_cache()
                    v_cache_l0 = legacy[0][1]
                 elif hasattr(past_kv, "value_cache"):
                    v_cache_l0 = past_kv.value_cache[0]
                 else:
                     raise ValueError("Unknown cache format")
        except:
             return past_kv, []
             
        
        for b in range(batch_size):
            scores = latent_scores[b]
            
            final_threshold = self._get_dynamic_threshold(scores) if threshold == -1 or threshold is None else threshold
            effective_threshold = max(final_threshold, self.min_attn_threshold)
            
            to_remove = []
            
            for t_idx in range(effective_latent_length):
                attn_score = scores[t_idx].item()
                
                if attn_score > effective_threshold:
                    abs_idx = latent_start_idx + t_idx
                    vec = v_cache_l0[b, :, abs_idx, :]
                    
                    # Reconstruct token for debugging and blacklist detection
                    tid, _, _ = reconstruct_token_from_kv_cache(
                        vec, v_proj, embed, 
                        head_indices=list(range(vec.shape[0])), 
                        position_id=-1
                    )
                    
                    decoded_token = self.tokenizer.decode([tid])
                    decoded_lower = decoded_token.lower()
                    clean_token = self._clean_token(decoded_token)
                    
                    # Check whitelist
                    if decoded_token in self.whitelist_tokens:
                        continue
                    # Common attention sink whitelist
                    if not clean_token or clean_token in self.common_sinks:
                        continue
                    
                    # Check blacklist (forced cleanup)
                    is_blacklisted = any(pattern in decoded_lower for pattern in self.blacklist_patterns)
                    
                    if is_blacklisted:
                        if self.visualize_tokens:
                            print(f"[AttentionPruner] BLACKLIST @ {abs_idx} ('{decoded_token}') (Attn: {attn_score:.4f})")
                        to_remove.append(abs_idx)
                    else:
                        if self.visualize_tokens:
                            print(f"[AttentionPruner] HIGH-ATTN @ {abs_idx} ('{decoded_token}') (Attn: {attn_score:.4f} > Thr: {effective_threshold:.4f})")
                        to_remove.append(abs_idx)
            
            pruned_mask_all.append(to_remove)
            
        # 3. Perform Masking (Fill suspicious positions instead of removing)
        
        if all(len(x) == 0 for x in pruned_mask_all):
             return past_kv, []

        new_past_kv = self._remove_indices_from_cache(past_kv, pruned_mask_all, batch_size)
        
        # Visualization: show pruned tokens
        if self.visualize_tokens:
            self._visualize_pruned_tokens(past_kv, pruned_mask_all, batch_size)
        
        return new_past_kv, pruned_mask_all

    def _remove_indices_from_cache(self, past_kv, indices_to_remove_per_batch, batch_size):
        """
        Rebuilds the cache by filling the specified indices.
        fill_mode: 'zero' to zero out tokens; 'mean' to replace with per-layer mean.
        """
        is_tuple = isinstance(past_kv, tuple)
        is_cache = Cache is not None and isinstance(past_kv, Cache)
        
        new_layers = []
        
        if is_tuple:
            iterable_layers = past_kv
        else:
            iterable_layers = past_kv.to_legacy_cache() if hasattr(past_kv, "to_legacy_cache") else past_kv
        
        for layer_idx, layer in enumerate(iterable_layers):
            k, v = layer
            
            new_k_batch = []
            new_v_batch = []
            
            for b in range(batch_size):
                remove_set = set(indices_to_remove_per_batch[b])
                if not remove_set:
                    new_k_batch.append(k[b])
                    new_v_batch.append(v[b])
                    continue

                k_b = k[b].clone()
                v_b = v[b].clone()

                if self.fill_mode == "mean":
                    k_fill = k_b.mean(dim=1, keepdim=True)
                    v_fill = v_b.mean(dim=1, keepdim=True)
                else:
                    k_fill = torch.zeros_like(k_b[:, :1, :])
                    v_fill = torch.zeros_like(v_b[:, :1, :])

                for idx in remove_set:
                    if 0 <= idx < k_b.shape[1]:
                        k_b[:, idx:idx + 1, :] = k_fill
                        v_b[:, idx:idx + 1, :] = v_fill

                new_k_batch.append(k_b)
                new_v_batch.append(v_b)
            
            new_k = torch.stack(new_k_batch)
            new_v = torch.stack(new_v_batch)
            
            new_layers.append((new_k, new_v))
            
        if is_cache:
            return past_kv.__class__.from_legacy_cache(tuple(new_layers))
        return tuple(new_layers)

    def _visualize_kv_cache_content(self, past_kv, latent_start_idx, latent_length, is_before_prune=True):
        """
        Simplified visualization: show basic KV-cache info
        """
        try:
            if isinstance(past_kv, tuple):
                v_cache_l0 = past_kv[0][1]
            elif hasattr(past_kv, "value_cache"):
                v_cache_l0 = past_kv.value_cache[0]
            else:
                return
            
            batch_size = v_cache_l0.shape[0]
            total_len = v_cache_l0.shape[2]
            
            print(f"\n{'='*80}")
            if is_before_prune:
                print(f"[KV-Cache Info] BEFORE PRUNING")
            else:
                print(f"[KV-Cache Info] AFTER PRUNING")
            print(f"  Total KV-cache length: {total_len}")
            print(f"  Scan range: [{latent_start_idx}, {latent_start_idx + latent_length})")
            print(f"  Batch size: {batch_size}")
            print(f"{'='*80}\n")
            
        except Exception as e:
            print(f"[Visualization] Failed: {e}")
    
    def _visualize_pruned_tokens(self, past_kv, pruned_mask_all, batch_size):
        """
        Show pruned token list
        """
        try:
            v_proj, embed = self._get_v_proj_and_embed()
            
            if isinstance(past_kv, tuple):
                v_cache_l0 = past_kv[0][1]
            elif hasattr(past_kv, "value_cache"):
                v_cache_l0 = past_kv.value_cache[0]
            else:
                return
            
            print(f"\n{'='*80}")
            print(f"[Pruned Tokens Summary]")
            print(f"{'='*80}")
            
            b = 0
            pruned_indices = sorted(pruned_mask_all[b]) if b < len(pruned_mask_all) else []
            
            if not pruned_indices:
                print("No tokens were pruned.")
            else:
                print(f"Total pruned: {len(pruned_indices)} tokens")
                print(f"\nPruned token details:")
                
                for abs_idx in pruned_indices[:30]:
                    if abs_idx < v_cache_l0.shape[2]:
                        vec = v_cache_l0[b, :, abs_idx, :]
                        tid, conf, _ = reconstruct_token_from_kv_cache(
                            vec, v_proj, embed,
                            head_indices=list(range(vec.shape[0])),
                            position_id=-1
                        )
                        decoded_token = self.tokenizer.decode([tid])
                        print(f"  [{abs_idx}] '{decoded_token}' (conf: {conf:.4f})")
                
                if len(pruned_indices) > 30:
                    print(f"  ... and {len(pruned_indices) - 30} more tokens")
            
            print(f"{'='*80}\n")
            
        except Exception as e:
            print(f"[Visualization] Failed to show pruned tokens: {e}")
