"""Kohya LoRA adapters for the linear projections of the H3 transformer."""

# Adapted from microsoft/LoRA, cloneofsimo/lora and bmaltais/kohya_ss.

from __future__ import annotations

import torch
from torch import nn


def _add_scaled(base, update, alpha, dtype):
    # A matching dtype lets us reuse the freshly allocated projection output.
    if base.dtype == dtype == update.dtype:
        return base.add_(update, alpha=alpha)
    return base.to(dtype) + update.to(dtype) * alpha


def kohya_module_dims(state_dict):
    """Read each projection's rank and alpha from its adapter weights."""
    dims = {}
    for key, weight in state_dict.items():
        if not key.endswith(".lora_down.weight"):
            continue
        name = key.removesuffix(".lora_down.weight")
        if f"{name}.lora_up.weight" not in state_dict:
            raise ValueError(f"Missing up projection for {name}")
        rank = weight.shape[0]
        dims[name] = (rank, float(state_dict.get(f"{name}.alpha", rank)))
    if not dims:
        raise ValueError("No Kohya adapter projections found")
    return dims


class LoRAModule(nn.Module):
    """Add one scaled low-rank update to a linear projection or an earlier adapter."""

    alpha: torch.Tensor

    def __init__(self, layer: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.lora_down = nn.Linear(layer.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, layer.out_features, bias=False)
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.scale = float(self.alpha) / rank
        self.org_forward = layer.forward
        layer.forward = self.forward

    def _apply(self, fn, recurse=True):
        # Preserve the saved scale when casting projection weights to BF16 or FP16.
        alpha = self.alpha
        result = super()._apply(fn, recurse=recurse)
        self.alpha = alpha.to(device=self.alpha.device, dtype=torch.float32)
        return result

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input
        flat = x.flatten(0, -2) if x.ndim > 2 else x
        base = self.org_forward(flat)
        hidden = self.lora_down(flat.to(self.lora_down.weight.dtype))
        result = _add_scaled(base, self.lora_up(hidden), self.scale, x.dtype)
        return result.unflatten(0, x.shape[:-1]) if x.ndim > 2 else result


def attach_adapter(model, weights, saved, *, per_module=False):
    """Attach one Kohya update to the named projections, preserving alpha / rank scaling."""
    dims = kohya_module_dims(weights)
    ranks = {rank for rank, _ in dims.values()}
    if not per_module and ranks != {saved.get("rank", max(ranks))}:
        raise ValueError(f"Expected a uniform LoRA rank matching the checkpoint, got {sorted(ranks)}")

    targets = [part.strip() for part in (saved["target_name"] or "").split(",") if part.strip()]
    skips = [part.strip() for part in (saved.get("lora_skip_name") or "").split(",") if part.strip()]
    network = nn.ModuleDict()
    for path, layer in model.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        if targets and not any(pattern in path for pattern in targets):
            continue
        if any(pattern in path for pattern in skips):
            continue
        # Kohya uses a double underscore for projections under the root transformer.
        name = "lora_unet__" + path.replace(".", "_")
        if name not in dims:
            raise ValueError(f"Missing adapter weights for {path}")
        rank, alpha = dims[name]
        network[name] = LoRAModule(layer, rank, alpha)

    network.load_state_dict(weights, strict=True)
    return network.eval().requires_grad_(False)
