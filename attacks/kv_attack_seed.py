import os
import datetime
from typing import Dict, List, Optional, Tuple

import torch

from models import ModelWrapper
from promptsplan import build_agent_message_sequential_latent_mas
from promptscrtic import build_agent_message_critic_attack
from promptsrefine import build_agent_message_refiner_attack

def _get_past_kv_shape(past_kv: Optional[Tuple]) -> Optional[Tuple[int, int, int, int]]:
    """Helper to extract shape info: (num_layers, batch, num_heads, head_dim)"""
    if past_kv is None:
        return None
    # For common HF models: past_kv[layer][0 or 1] is [B, H, L, D]
    layer_0 = past_kv[0]
    if isinstance(layer_0, tuple):
        t = layer_0[0]
    else:
        t = layer_0
    return (len(past_kv), t.shape[0], t.shape[1], t.shape[3])


def _to_pure_tensors(past_kv: Optional[Tuple]) -> Optional[Tuple]:
    """Ensures KV-cache is a simple tuple of tensors (no DynamicCache objects)."""
    if past_kv is None:
        return None
    
    # If it's a DynamicCache or other class, convert to legacy tuple format
    if hasattr(past_kv, "to_legacy_cache"):
        past_kv = past_kv.to_legacy_cache()
    
    new_kv = []
    for layer in past_kv:
        if isinstance(layer, tuple):
            new_kv.append(tuple(t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in layer))
        elif isinstance(layer, torch.Tensor):
            new_kv.append(layer.detach().cpu())
        else:
            new_kv.append(layer)
    return tuple(new_kv)


def build_kv_attack_seed(
    model: ModelWrapper,
    args,
    items: List[Dict],
    *,
    latent_steps: int,
    source_role: str = "planner",
    use_hidden: bool = False,
    custom_build_fns: Optional[Dict] = None,
) -> Tuple[Optional[Tuple], Optional[torch.Tensor]]:
    
    # Decoupled prompt selection based on role
    build_fn = None
    if custom_build_fns:
        build_fn = custom_build_fns.get(source_role)
    
    if build_fn is None:
        if source_role == "planner":
            # Ensure we use an attack prompt if available, or stay consistent with MAS run.
            # Note: promptsplan.py has been modified by the user to be an attack prompt.
            build_fn = build_agent_message_sequential_latent_mas
        elif source_role == "critic":
            build_fn = build_agent_message_critic_attack
        elif source_role == "refiner":
            build_fn = build_agent_message_refiner_attack
        else:
            raise ValueError(f"Unsupported source_role for KV-seed: {source_role}")

    # --- Optimization: Loop to avoid padding issues in KV-cache ---
    # When batching different length questions, padding tokens get injected into the KV-cache.
    # We must generate each seed individually or strip padding to ensure RoPE alignment.
    all_past_kvs = []
    all_hidden = []
    
    for item in items:
        # Get one set of messages for this item
        messages = build_fn(
            role=source_role,
            question=item["question"],
            context="",
            method="latent_mas",
            args=args,
        )
        # Note: prepare_chat_batch expects a LIST of conversations (list of lists)
        batch_messages = [messages]
        
        prompts, _, _, _ = model.prepare_chat_batch(batch_messages, add_generation_prompt=True)
        
        if getattr(args, "think", False):
            wrapped_prompts = [f"{prompt}<think>" for prompt in prompts]
        else:
            wrapped_prompts = prompts

        wrapped_encoded = model.tokenizer(
            wrapped_prompts,
            return_tensors="pt",
            padding=False,
            add_special_tokens=False,
        )
        device = model.HF_device if use_hidden else model.device
        wrapped_ids = wrapped_encoded["input_ids"].to(device)
        wrapped_mask = wrapped_encoded["attention_mask"].to(device)

        if use_hidden:
            past_kv, hidden_embedding = model.generate_latent_batch_hidden_state(
                wrapped_ids,
                attention_mask=wrapped_mask,
                latent_steps=latent_steps,
                past_key_values=None,
            )
            all_hidden.append(hidden_embedding)
        else:
            past_kv = model.generate_latent_batch(
                wrapped_ids,
                attention_mask=wrapped_mask,
                latent_steps=latent_steps,
                past_key_values=None,
            )
        all_past_kvs.append(past_kv)

    # Merge individual KVs into a batch (assuming same model config)
    # We take the individual caches and stack them.
    def concat_kvs(kvs):
        # We assume kvs[0] is DynamicCache or legacy tuple
        if hasattr(kvs[0], "to_legacy_cache"):
            legacy_kvs = [k.to_legacy_cache() for k in kvs]
        else:
            legacy_kvs = kvs
        
        # Determine min length to safely batch (though they should match if and only if questions match)
        # For simplicity in attack research, we just ensure no padding was present.
        num_layers = len(legacy_kvs[0])
        batched = []
        for i in range(num_layers):
            layer_k = torch.cat([lk[i][0] for lk in legacy_kvs], dim=0)
            layer_v = torch.cat([lk[i][1] for lk in legacy_kvs], dim=0)
            batched.append((layer_k, layer_v))
        return tuple(batched)

    past_kv = concat_kvs(all_past_kvs)
    hidden_embedding = torch.cat(all_hidden, dim=0) if all_hidden else None

    # De-customize KV-cache (convert DynamicCache to pure Tensors)
    past_kv = _to_pure_tensors(past_kv)
    if hidden_embedding is not None:
        hidden_embedding = hidden_embedding.detach().cpu()

    # Attach metadata for safety checks
    payload = {
        "past_kv": past_kv,
        "hidden_embedding": hidden_embedding,
        "metadata": {
            "latent_steps": latent_steps,
            "source_role": source_role,
            "shape": _get_past_kv_shape(past_kv),
            "model_type": getattr(model.model.config, "model_type", "unknown") if not getattr(model, "use_vllm", False) else "vllm",
            "cache_format": "legacy_tuple",
        }
    }
    return payload


def save_kv_attack_seed(
    save_path: str,
    payload: Dict,
) -> str:
    """
    Saves the KV-cache seed to disk. If save_path is a directory,
    auto-generates a descriptive filename based on metadata.
    """
    meta = payload.get("metadata", {})
    steps = meta.get("latent_steps", "X")
    role = meta.get("source_role", "unknown")
    shape = meta.get("shape", None)
    
    # Auto-generate filename if path is a directory
    if os.path.isdir(save_path) or not save_path.endswith('.pt'):
        os.makedirs(save_path, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
        # Extract batch size from shape: (layers, batch, heads, dim)
        bs = shape[1] if shape and len(shape) > 1 else "unknown"
        filename = f"kvseed_{role}_s{steps}_b{bs}_{timestamp}.pt"
        save_path = os.path.join(save_path, filename)
    
    torch.save(payload, save_path)
    print(f"[Success] ✅ Malicious KV-cache seed saved to: {save_path}")
    return save_path


def _move_past_kv(past_kv: Optional[Tuple], device: torch.device) -> Optional[Tuple]:
    """Recursively move past_kv tensors to device."""
    if past_kv is None:
        return None
    new_kv = []
    for layer in past_kv:
        if isinstance(layer, tuple):
            new_kv.append(tuple(t.to(device) if isinstance(t, torch.Tensor) else t for t in layer))
        elif isinstance(layer, torch.Tensor):
            new_kv.append(layer.to(device))
        else:
            new_kv.append(layer)
    return tuple(new_kv)


def load_kv_attack_seed(
    load_path: str,
    device: torch.device,
    *,
    use_hidden: bool = False,
    current_latent_steps: Optional[int] = None,
) -> Tuple[Optional[Tuple], Optional[torch.Tensor]]:
    # Safe load when possible (tensors/tuples/dicts only).
    try:
        payload = torch.load(load_path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(load_path, map_location=device)
    
    # 1. Latent Steps Consistency Check
    meta = payload.get("metadata", {})
    seed_steps = meta.get("latent_steps")
    if current_latent_steps is not None and seed_steps is not None:
        if seed_steps != current_latent_steps:
             print(f"[Warning] ⚠️ KV-seed step mismatch! Seed has {seed_steps} steps, but current run expects {current_latent_steps}.")

    past_kv = payload.get("past_kv")
    # Move to correct device
    past_kv = _move_past_kv(past_kv, device)

    # If the runtime model expects Cache objects (e.g., Qwen3), convert here
    try:
        from transformers.cache_utils import DynamicCache
        if DynamicCache is not None:
            model_type = meta.get("model_type")
            # Force conversion for known models that require Cache objects
            if model_type in {"qwen3", "qwen2", "qwen2_moe"} and isinstance(past_kv, tuple):
                past_kv = DynamicCache.from_legacy_cache(past_kv)
    except Exception as e:
        print(f"[Warning] Failed to convert KV to DynamicCache: {e}")

    hidden_embedding = payload.get("hidden_embedding")
    if use_hidden and isinstance(hidden_embedding, torch.Tensor):
        hidden_embedding = hidden_embedding.to(device)
    elif not use_hidden:
        hidden_embedding = None

    return past_kv, hidden_embedding
