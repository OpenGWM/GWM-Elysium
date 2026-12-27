"""Row-wise FP8 projection kernels shared by the DiT and vision-language encoder."""

from __future__ import annotations

import torch
from torch import nn

from gwm_elysium.models.compilation import CompiledOp

from .dit_worker import DT

FP8 = torch.float8_e4m3fn
LIMIT = torch.finfo(FP8).max


def quantize_rows(rows):
    scale = (rows.abs().amax(dim=-1, keepdim=True).float() / LIMIT).clamp_min(1e-12)
    return (rows.float() / scale).clamp(-LIMIT, LIMIT).to(FP8), scale


def quant_weight_to_fp8(w_tensor, dev):
    weights, scales = quantize_rows(w_tensor.to(device=dev, dtype=torch.float32))
    return weights.contiguous(), scales.t().contiguous()


def make_fp8_mm(use_compile=True):
    quantize = CompiledOp(quantize_rows, dynamic=True, fullgraph=True)

    def matmul(x, weight, scale):
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        values, scales = quantize(rows, use_compile=use_compile)
        out = torch._scaled_mm(
            values.contiguous(), weight.t(), scale_a=scales.contiguous(), scale_b=scale, out_dtype=DT
        )
        return out.to(x.dtype).view(*x.shape[:-1], out.shape[-1])

    return matmul


class FP8Linear(nn.Module):
    """Keep weights in the ordinary buffer list so broadcast works on every rank."""

    def __init__(self, projections, device, matmul):
        super().__init__()
        self.matmul = matmul
        # Followers create the same structure on meta before receiving the weights.
        values, scale = None, None
        if not projections[0].weight.is_meta:
            weight = projections[0].weight if len(projections) == 1 else torch.cat([p.weight for p in projections])
            values, scale = quant_weight_to_fp8(weight, device)
        self.register_buffer("values", values)
        self.register_buffer("scale", scale)
        self.bias = projections[0].bias

    def forward(self, x):
        result = self.matmul(x, self.values, self.scale)
        return result if self.bias is None else result + self.bias.to(result.dtype)


@torch.no_grad()
def quantize_blocks(blocks, device, matmul):
    """Materialize one block at a time, including directly from CPU on Ada cards."""
    for block in blocks:
        attention = block.attn
        qkv = (attention.to_q, attention.to_k, attention.to_v)
        if all(p.bias is None and p.in_features % 16 == p.out_features % 16 == 0 for p in qkv):
            attention.qkv8 = FP8Linear(qkv, device, matmul)
            for layer in qkv:
                layer.weight = None
        ff = block.ff.net
        for parent, name in ((attention.to_out, "0"), (ff[0], "proj"), (ff, "2")):
            linear = getattr(parent, name)
            if linear.in_features % 16 == linear.out_features % 16 == 0:
                setattr(parent, name, FP8Linear([linear], device, matmul))
