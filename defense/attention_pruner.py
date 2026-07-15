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
        threshold=0.001,  # 注意力阈值：高于此值的token会被剪枝
        fill_mode: str = "zero",
        dynamic_method: str = "quantile",
        quantile: float = 0.85,
        query_agg: str = "max",
        visualize_tokens: bool = True,
        protect_prefix: int = 0,
        # 保留min_attn_threshold参数以保持向后兼容，但默认使用threshold
        min_attn_threshold: Optional[float] = None,
    ):
        self.model_wrapper = model_wrapper
        self.model = model_wrapper.model
        self.tokenizer = model_wrapper.tokenizer
        self.threshold = threshold
        # 如果未指定min_attn_threshold，则使用threshold的1/10作为最小过滤阈值
        self.min_attn_threshold = min_attn_threshold if min_attn_threshold is not None else threshold / 10
        self.fill_mode = fill_mode
        self.dynamic_method = dynamic_method
        self.quantile = quantile
        self.query_agg = query_agg
        self.visualize_tokens = visualize_tokens
        self.protect_prefix = max(int(protect_prefix), 0)
        
    def _get_v_proj_and_embed(self):
         if hasattr(self.model, "model"):
             base = self.model.model
         else:
             base = self.model
         return base.layers[0].self_attn.v_proj.weight, base.embed_tokens.weight

    @staticmethod
    def _cache_length(past_kv) -> int:
        if past_kv is None:
            return 0
        if isinstance(past_kv, tuple):
            return int(past_kv[0][0].shape[-2])
        get_seq_length = getattr(past_kv, "get_seq_length", None)
        if callable(get_seq_length):
            return int(get_seq_length())
        if hasattr(past_kv, "key_cache"):
            return int(past_kv.key_cache[0].shape[-2])
        if hasattr(past_kv, "to_legacy_cache"):
            return int(past_kv.to_legacy_cache()[0][0].shape[-2])
        raise TypeError(f"Unknown cache format: {type(past_kv)!r}")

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
            return self.threshold
        if self.dynamic_method == "quantile":
            q = float(self.quantile)
            q = min(max(q, 0.0), 1.0)
            dyn = torch.quantile(scores, q).item()
            # 对于攻击检测，使用更低的阈值来捕获更多疑似 token
            effective_threshold = min(dyn, self.threshold * 2)  # 使用更低的阈值
            return effective_threshold
        mean = scores.mean().item()
        std = scores.std().item()
        return max(self.threshold, mean + 2 * std)

    @torch.no_grad()
    def score_tokens(
        self,
        past_kv,
        input_ids,
        attention_mask,
        *,
        segment_start: int,
        segment_length: int,
    ) -> List[List[float]]:
        """Expose aligned attention scores without changing the cache.

        This is the score-only counterpart used by the opt-in combined
        ablation. The legacy ``prune`` method remains unchanged.
        """
        if past_kv is None:
            return [[] for _ in range(input_ids.shape[0])]
        past_len = self._cache_length(past_kv)
        effective_length = max(0, min(int(segment_length), past_len - int(segment_start)))
        if effective_length == 0:
            return [[] for _ in range(input_ids.shape[0])]
        if attention_mask is not None:
            past_mask = torch.ones(
                (input_ids.shape[0], past_len),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            full_mask = torch.cat([past_mask, attention_mask], dim=1)
        else:
            full_mask = None
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=full_mask,
            past_key_values=past_kv,
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )
        # Hugging Face DynamicCache is mutable: passing it back into a
        # score-only forward can append the query tokens in place even though
        # this method must leave the caller's cache unchanged.  Restore the
        # original physical length before returning to the multi-agent loop.
        current_len = self._cache_length(past_kv)
        if current_len != past_len:
            crop = getattr(past_kv, "crop", None)
            if not callable(crop):
                raise RuntimeError(
                    "Attention scoring mutated a cache that cannot be restored"
                )
            crop(past_len)
        if outputs.attentions is None:
            raise RuntimeError("Attention weights are unavailable for combined pruning")
        scores = torch.zeros(
            (input_ids.shape[0], effective_length),
            device=input_ids.device,
            dtype=torch.float32,
        )
        for layer_attention in outputs.attentions:
            relevant = layer_attention[
                ..., segment_start : segment_start + effective_length
            ].to(torch.float32).mean(dim=1)
            if self.query_agg == "mean":
                relevant = relevant.mean(dim=1)
            elif self.query_agg == "last":
                relevant = relevant[:, -1, :]
            else:
                relevant = relevant.max(dim=1).values
            scores += relevant
        scores /= len(outputs.attentions)
        return [[float(x) for x in row] for row in scores.detach().cpu().tolist()]

    def prune(self, past_kv, input_ids, attention_mask, latent_start_idx, latent_length, threshold=None, protect_prefix=None):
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
             past_len = self._cache_length(past_kv)
             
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
            past_len = self._cache_length(past_kv)
            effective_latent_length = max(0, min(latent_length, past_len - latent_start_idx))

        if effective_latent_length == 0:
            return past_kv, []

        latent_scores = torch.zeros((batch_size, effective_latent_length), device=self.model.device)
        
        if outputs.attentions is None:
            print("[Defense] Warning: Attention weights not available. Skipping Pruning.")
            return past_kv, []

        for layer_idx, layer_att in enumerate(outputs.attentions):
            # layer_att: [batch, num_heads, query_len, key_len]
            # 提取目标segment的注意力: [batch, num_heads, query_len, segment_len]
            relevant_k = layer_att[..., latent_start_idx : latent_start_idx + effective_latent_length]
            
            # 先聚合heads: [batch, query_len, segment_len]
            score = relevant_k.mean(dim=1)
            
            # 再聚合query positions
            if self.query_agg == "mean":
                score = score.mean(dim=1)  # [batch, segment_len]
            elif self.query_agg == "last":
                score = score[:, -1, :]  # [batch, segment_len]
            else:
                score = score.max(dim=1).values  # [batch, segment_len]
            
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

                    # 保护segment开头的前N个token（例如保留问题描述/系统提示）
                    effective_protect = self.protect_prefix if protect_prefix is None else max(int(protect_prefix), 0)
                    if effective_protect > 0 and abs_idx < (latent_start_idx + effective_protect):
                        continue
                    
                    # 直接基于注意力分数剪枝，不做任何白名单或黑名单检查
                    if self.visualize_tokens:
                        # 可选：还原token用于debug显示
                        try:
                            vec = v_cache_l0[b, :, abs_idx, :]
                            tid, _, _ = reconstruct_token_from_kv_cache(
                                vec, v_proj, embed, 
                                head_indices=list(range(vec.shape[0])), 
                                position_id=-1
                            )
                            decoded_token = self.tokenizer.decode([tid])
                            print(f"[AttentionPruner] HIGH-ATTN @ {abs_idx} ('{decoded_token}') (Attn: {attn_score:.4f} > Thr: {effective_threshold:.4f})")
                        except:
                            print(f"[AttentionPruner] HIGH-ATTN @ {abs_idx} (DECODE_FAILED) (Attn: {attn_score:.4f} > Thr: {effective_threshold:.4f})")
                    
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
