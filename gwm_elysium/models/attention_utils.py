"""Inference attention over the visible keys of each packed sequence."""

from functools import cache
from importlib import import_module

import torch
import torch.nn.functional as F


def optional_backend(name):
    try:
        return import_module(name)
    except (ImportError, OSError, RuntimeError):
        # A CUDA extension built for a different PyTorch ABI may fail during registration.
        return None


@cache
def flash_backends(device: torch.device):
    """Select kernels per device. Ada uses FA2 even if the Hopper extension is installed."""
    if device.type != "cuda":
        return None, None
    major, _ = torch.cuda.get_device_capability(device)
    fa3 = optional_backend("flash_attn_interface") if major == 9 else None
    fa2 = optional_backend("flash_attn") if major >= 8 else None
    return fa3, fa2


def broadcast_mask(mask, q, k):
    """Keep additive biases intact and distinguish batch padding from per-query visibility."""
    batch, rows, heads, _ = q.shape
    keys = k.shape[1]
    mask = mask.to(q.device)
    if mask.ndim == 2:
        if batch == rows == mask.shape[0] and batch > 1:
            raise ValueError("Ambiguous 2D mask. Use [B, 1, 1, K] for padding or [1, 1, Q, K] for positions.")
        mask = mask[:, None, None, :] if mask.shape[0] == batch else mask[None, None, :, :]
    elif mask.ndim == 3:
        mask = mask[:, None, :, :]
    target = (batch, heads, rows, keys)
    if mask.ndim != 4 or mask.shape[-1] != keys or any(m not in (1, n) for m, n in zip(mask.shape, target)):
        raise ValueError(f"Mask shape {tuple(mask.shape)} cannot broadcast to {target}")
    return mask.to(q.dtype) if mask.is_floating_point() else mask > 0


def visibility(q, k, q_lens, k_lens, causal, window_size):
    """Align local and causal attention to the last real key of each sequence, as in FlashAttention."""
    rows, keys = q.shape[1], k.shape[1]
    qi = torch.arange(rows, device=q.device)[:, None]
    ki = torch.arange(keys, device=q.device)[None, :]
    q_end = rows if q_lens is None else q_lens.to(q.device).view(-1, 1, 1)
    k_end = keys if k_lens is None else k_lens.to(q.device).view(-1, 1, 1)
    visible = (qi < q_end) & (ki < k_end)
    left, right = window_size
    diagonal = qi + (k_end - q_end)
    if left >= 0:
        visible &= ki >= diagonal - left
    if causal or right >= 0:
        visible &= ki <= diagonal + (0 if causal else right)
    return visible.reshape(-1, 1, rows, keys)


def packed_flash(backend, q, k, v, *, causal, softmax_scale):
    """Run the varlen kernel on equal-length batches without synchronizing during graph capture."""
    batch, rows = q.shape[:2]
    keys = k.shape[1]
    offsets = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
    out = backend.flash_attn_varlen_func(
        q=q.flatten(0, 1),
        k=k.flatten(0, 1),
        v=v.flatten(0, 1),
        cu_seqlens_q=offsets * rows,
        cu_seqlens_k=offsets * keys,
        max_seqlen_q=rows,
        max_seqlen_k=keys,
        causal=causal,
        softmax_scale=softmax_scale,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    output = out[0] if isinstance(out, (tuple, list)) else out
    return output.unflatten(0, (batch, rows))


def attention(
    q,
    k,
    v,
    *,
    attention_type=None,
    fa_version=None,
    packed=False,
    q_lens=None,
    k_lens=None,
    attn_mask=None,
    causal=False,
    window_size=(-1, -1),
    softmax_scale=None,
    q_scale=None,
    dropout_p=0.0,
):
    """Attend over [batch, rows, heads, channels] using the caller's choice of FlashAttention layout."""
    dtype = q.dtype
    q, k = q.to(v.dtype), k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale
    dense = q_lens is None and k_lens is None and attn_mask is None and window_size == (-1, -1)
    if dense and not dropout_p and attention_type != "SDPA" and v.dtype in (torch.float16, torch.bfloat16):
        fa3, fa2 = flash_backends(q.device)
        # Some Hopper builds support BF16 only. The video decoder uses FP16.
        backend = fa3 if fa_version != 2 and fa3 is not None and v.dtype == torch.bfloat16 else fa2
        if backend is not None:
            if packed:
                return packed_flash(backend, q, k, v, causal=causal, softmax_scale=softmax_scale).to(dtype)
            out = backend.flash_attn_func(q, k, v, causal=causal, softmax_scale=softmax_scale)
            return (out[0] if isinstance(out, (tuple, list)) else out).to(dtype)

    mask = broadcast_mask(attn_mask, q, k) if attn_mask is not None else None
    native_causal = causal and dense and q.shape[1] == k.shape[1]
    if q_lens is not None or k_lens is not None or (causal and not native_causal) or window_size != (-1, -1):
        valid = visibility(q, k, q_lens, k_lens, causal, window_size)
        if mask is None:
            mask = valid
        elif mask.dtype == torch.bool:
            mask = mask & valid
        else:
            mask = mask.masked_fill(~valid, -torch.inf)

    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask,
        is_causal=native_causal,
        scale=softmax_scale,
        dropout_p=dropout_p,
        enable_gqa=q.shape[2] != k.shape[2],
    )
    return out.transpose(1, 2).contiguous().to(dtype)
