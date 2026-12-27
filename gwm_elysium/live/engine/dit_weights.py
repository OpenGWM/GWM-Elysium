"""Resolve and merge live adapters once, then broadcast or reuse the merged weights."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from gwm_elysium.core.checkpoint import Checkpoint, InferenceConfig
from gwm_elysium.models.minimax_h3_conversion import assign_tensor, is_raw_minimax_h3_format

from .dit_fp8 import FP8, quantize_blocks
from .dit_worker import CHUNK_LAT, log


def resolve_contract(model_dir: str, checkpoint_path: str) -> tuple[Checkpoint, InferenceConfig]:
    """Add the live codec and layout requirements to the shared checkpoint checks."""
    from gwm_elysium.core import loader

    checkpoint = Checkpoint.read(checkpoint_path)
    saved = checkpoint.settings
    config = checkpoint.resolve(model_dir)
    loader.checkpoint_file(checkpoint.path)
    loader.student_base_file(checkpoint)
    if saved.get("vae_path") is not None:
        raise ValueError("Live inference requires the base video VAE")
    if checkpoint.chunk != CHUNK_LAT:
        raise ValueError(f"Live camera inference requires chunk_latent_frames={CHUNK_LAT}")
    return checkpoint, config


def model_tensors(model):
    return [(k, v.data) for k, v in model.named_parameters()] + list(model.named_buffers())


def model_config(model):
    """Cache only constructor arguments. Diffusers metadata can contain local paths."""
    return {key: value for key, value in model.config.items() if not key.startswith("_")}


def empty_model(cfg: dict):
    from accelerate import init_empty_weights

    from gwm_elysium.models.minimax_h3_ar_transformer3d import (
        MiniMaxH3OmniARTransformer3DModel,
    )

    with init_empty_weights(include_buffers=True):
        return MiniMaxH3OmniARTransformer3DModel.from_config(cfg)


def cache_paths(cache_dir, checkpoint: Checkpoint, config):
    if not cache_dir:
        return None
    saved = checkpoint.settings
    ck = checkpoint.path
    ck_dir = ck if ck.is_dir() else ck.parent
    # Rebuild the optional merged cache when the base, adapter or override changes in place.
    root = config.model_path
    base = root / ("transformer" if is_raw_minimax_h3_format(root) else "transformer_ref")
    sources = [
        p for folder in (base, ck_dir) for p in folder.iterdir() if p.suffix in (".safetensors", ".bin", ".json")
    ]
    if saved.get("transformer_path"):
        sources.append(Path(saved["transformer_path"]).resolve())
    sig_parts = [str(ck), str(root)]
    for path in sorted(sources):
        st = path.stat()
        sig_parts.append(f"{path}:{st.st_size}:{st.st_mtime_ns}")
    key = hashlib.sha1("|".join(sig_parts).encode("utf-8")).hexdigest()[:12]
    d = Path(cache_dir)
    return d / f"elysium_av_dit_{key}.safetensors", d / f"elysium_av_dit_{key}.meta.json"


def merge_adapters(model, network, device):
    """Fold base and delta weights in adapter order, using FP32 for each update."""
    nets = network if isinstance(network, torch.nn.ModuleList) else (network,)
    for net in nets:
        for adapter in net.values():
            layer = adapter.org_forward.__self__
            while not isinstance(layer, torch.nn.Linear):
                layer = layer.org_forward.__self__
            weight = layer.weight.data.to(device, dtype=torch.float32)
            up = adapter.lora_up.weight.data.to(device, dtype=torch.float32)
            down = adapter.lora_down.weight.data.to(device, dtype=torch.float32)
            scale = float(adapter.scale)
            layer.weight.data = (weight + (up @ down) * scale).to(layer.weight.dtype).cpu()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and "forward" in vars(module):
            del module.forward


def broadcast_weights(model, leader, group, device, *, fp8_mm=None):
    tensors = dict(model_tensors(model)) if model is not None else {}
    info: list = (
        [model_config(model), [(k, tuple(t.shape), t.dtype) for k, t in tensors.items()]]
        if model is not None
        else [None, None]
    )
    dist.broadcast_object_list(info, src=leader, group=group)
    config, specs = info
    if model is None:
        model = empty_model(config)
        if fp8_mm is not None:
            quantize_blocks(model.transformer_blocks, device, fp8_mm)
    for name, shape, dtype in specs:
        buf = tensors[name].contiguous() if tensors else torch.empty(shape, dtype=dtype, device=device)
        # Older NCCL builds can transport FP8 without conversion as bytes.
        dist.broadcast(buf.view(torch.uint8) if dtype == FP8 else buf, src=leader, group=group)
        if not tensors:
            assign_tensor(model, name, buf)
    return model


def save_cache(paths, model, rank):
    weights, meta = paths
    tmp_weights, tmp_meta = [p.with_name(f"{p.name}.tmp.{os.getpid()}") for p in paths]
    try:
        weights.parent.mkdir(parents=True, exist_ok=True)
        tensors = model_tensors(model)
        size = sum(t.numel() * t.element_size() for _, t in tensors)
        if shutil.disk_usage(weights.parent).free < size + 4 * 2**30:
            log(rank, "Skipping merged weight cache due to limited disk space")
            return
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors}, str(tmp_weights))
        tmp_meta.write_text(json.dumps(model_config(model)), encoding="utf-8")
        tmp_weights.replace(weights)
        tmp_meta.replace(meta)
    except (OSError, RuntimeError) as exc:
        log(rank, f"Skipping merged weight cache: {exc}")
    finally:
        tmp_weights.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)


def load_cache(paths, device):
    """Materialize the merged transformer directly on this worker."""
    weights, meta = paths
    model = empty_model(json.loads(meta.read_text(encoding="utf-8")))
    with safe_open(str(weights), framework="pt", device=str(device)) as handle:
        if set(handle.keys()) != set(dict(model_tensors(model))):
            raise ValueError(f"Incomplete cached weights in {weights}. Remove this file and rebuild.")
        for name in sorted(handle.keys()):
            assign_tensor(model, name, handle.get_tensor(name))
    return model


def load_merged(checkpoint: Checkpoint, config, dtype, device, *, cache, rank, leader, group, stream_fp8=None):
    """On smaller GPUs the leader sends compressed weights, then streams AdaLN separately."""
    from gwm_elysium.core import loader

    if stream_fp8 is not None:
        cache = None
    cached = cache is not None and all(path.is_file() for path in cache)
    if group is not None:
        signature = cache[0].name if cached else None
        signatures = [None] * dist.get_world_size(group)
        dist.all_gather_object(signatures, signature, group=group)
        cached = cached and all(item == signature for item in signatures)
    if cached and cache is not None:
        model = load_cache(cache, device)
        if rank == leader:
            log(rank, f"Loaded merged weights from {cache[0].name}")
    else:
        if group is not None and rank != leader:
            model = broadcast_weights(None, leader, group, device, fp8_mm=stream_fp8)
        else:
            model, network = loader.load_student(checkpoint, config, dtype)
            merge_adapters(model, network, device)
            del network
            projections = []
            if stream_fp8 is not None:
                for block in model.transformer_blocks:
                    projections.append(block.adaln_proj)
                    block.adaln_proj = None
                quantize_blocks(model.transformer_blocks, device, stream_fp8)
            model.to(device)
            torch.cuda.empty_cache()
            if group is not None:
                broadcast_weights(model, leader, group, device, fp8_mm=stream_fp8)
            if projections:
                for block, projection in zip(model.transformer_blocks, projections, strict=True):
                    block.adaln_proj = projection
        if cache and (rank == leader or os.environ.get("LOCAL_RANK") == "0"):
            save_cache(cache, model, rank)
    torch.cuda.synchronize(device)
    return model.requires_grad_(False).eval()
