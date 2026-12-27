"""Choose one compatible execution path for all sequence-parallel workers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from gwm_elysium.models import attention_utils, minimax_h3_fused_ops

from .dit_fp8 import make_fp8_mm, quant_weight_to_fp8
from .dit_worker import DT

KERNEL_ERRORS = (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError)


def probe_fp8_scaled_mm(device, k=5376, n=5376, m=17):
    """Test row scaling with an unaligned sequence length before releasing BF16 weights."""
    if torch.cuda.get_device_capability(device) < (8, 9):
        return False
    try:
        rows = torch.randn(m, k, dtype=DT, device=device)
        weights = torch.randn(n, k, dtype=DT, device=device)
        output = make_fp8_mm(use_compile=False)(rows, *quant_weight_to_fp8(weights, device))
        return output.shape == (m, n) and output.dtype == DT and bool(torch.isfinite(output).all() & output.any())
    except KERNEL_ERRORS:
        return False


def cache_attention(backend, version, query, keys, values, lengths):
    # FA2 does not accept FA3's pack_gqa argument.
    options = {"pack_gqa": False} if version == 3 else {}
    out = backend.flash_attn_with_kvcache(
        query, keys, values, cache_seqlens=lengths, causal=False, num_splits=1, **options
    )
    return out[0] if isinstance(out, tuple) else out


def attention_support(device):
    """Check the two attention APIs independently. Dense FA2 works without a KV kernel."""
    supported = {"sdpa_eager"}
    fa3, fa2 = attention_utils.flash_backends(device)
    if fa2 is None and not callable(getattr(fa3, "flash_attn_with_kvcache", None)):
        return supported
    query = torch.randn(1, 16, 2, 128, dtype=DT, device=device)
    key = torch.randn(1, 32, 2, 128, dtype=DT, device=device)
    value = torch.randn_like(key)
    length = torch.tensor([16], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 16], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 32], dtype=torch.int32, device=device)

    def valid(out, expected):
        tensor = out[0] if isinstance(out, tuple) else out
        return tensor.shape == expected.shape and bool(torch.isfinite(tensor).all() & tensor.any())

    for version, backend in ((3, fa3), (2, fa2)):
        if backend is None:
            continue
        try:
            dense = backend.flash_attn_func(query, key, value, causal=False)
            packed = backend.flash_attn_varlen_func(
                q=query[0],
                k=key[0],
                v=value[0],
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=16,
                max_seqlen_k=32,
                causal=False,
            )
            if not (valid(dense, query) and valid(packed, query[0])):
                continue
            if version == 2:
                supported.add("fa2_eager")
            cached = cache_attention(backend, version, query, key, value, length)
            if valid(cached, query):
                supported.add("fa3" if version == 3 else "fa2_kvcache")
        except KERNEL_ERRORS:
            continue
    return supported


def best_attention(options):
    return next(name for name in ("fa3", "fa2_kvcache", "fa2_eager", "sdpa_eager") if name in options)


def probe_attention(device):
    """Return the fastest verified single-device backend."""
    return best_attention(attention_support(device))


def validate_device(sm, memory, fp8, *, single_gpu):
    minimum = 90 if single_gpu else 40
    if sm < (8, 0) or memory < minimum:
        raise RuntimeError(f"Live inference for this topology needs SM80+ and at least {minimum} GiB per GPU.")
    if memory < 70 and not fp8:
        raise RuntimeError("GPUs below 70 GiB require --fp8 1 and working SM89+ row-wise FP8 kernels.")


@dataclass(frozen=True)
class Runtime:
    attention: str
    memory_gib: float
    fp8: bool
    fused: bool
    compile_ops: bool

    @property
    def low_vram(self):
        return self.memory_gib < 70

    @property
    def flash_version(self):
        return {"fa3": 3, "fa2_kvcache": 2, "fa2_eager": 2}.get(self.attention)

    @classmethod
    def negotiate(cls, args, device, group):
        compile_ops = getattr(args, "compile", "auto") != "off"
        props = torch.cuda.get_device_properties(device)
        local: dict = {
            "sm": (props.major, props.minor),
            "attention": attention_support(device),
            "memory": props.total_memory / 2**30,
            "fp8": bool(args.fp8) and probe_fp8_scaled_mm(device),
            "fused": bool(args.fused) and compile_ops and minimax_h3_fused_ops.available(device),
            "options": (
                args.fp8,
                args.fused,
                compile_ops,
                args.graph,
                args.attn_split,
                args.dist_vae_decode,
                args.video_shift,
                args.audio_shift,
                args.rope_mode,
                args.checkpoint,
            ),
        }
        workers = [local]
        if group is not None:
            workers *= dist.get_world_size(group)
            dist.all_gather_object(workers, local, group=group)
        if any(w["options"] != local["options"] for w in workers):
            raise RuntimeError("DiT workers need identical sampling and acceleration settings.")
        minimum = min(w["memory"] for w in workers)
        sm = min(w["sm"] for w in workers)
        fp8 = all(w["fp8"] for w in workers)
        validate_device(sm, minimum, fp8, single_gpu=len(workers) == 1)
        common = set.intersection(*(w["attention"] for w in workers))
        return cls(best_attention(common), minimum, fp8, all(w["fused"] for w in workers), compile_ops)
