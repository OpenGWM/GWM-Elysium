"""Optional Inductor kernels for H3 transformer blocks.

Fused operations retain float32 intermediates up to the final cast. Their
outputs can differ from eager execution by the intermediate rounding error.
"""

import torch

from .compilation import CompiledOp

ENABLED: bool = False


def _rms_norm(x, weight, eps):
    # Same arithmetic as F.rms_norm's composite: float32 statistics, result cast back to the input dtype.
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return (y if weight is None else y * weight).to(x.dtype)


def _rope(x, cos, sin):
    rotary = cos.shape[-1]
    cos = cos.to(x.dtype)[None, :, None, :]
    sin = sin.to(x.dtype)[None, :, None, :]
    head, tail = x[..., :rotary], x[..., rotary:]
    x1, x2 = head.chunk(2, dim=-1)
    return torch.cat((head * cos + torch.cat((-x2, x1), dim=-1) * sin, tail), dim=-1)


def _modulate(x, scale, shift):
    return x * (1.0 + scale) + shift


def _gated_residual(residual, gate, x):
    return residual + gate * x


def _swiglu(x):
    x, gate = x.chunk(2, dim=-1)
    return x * torch.nn.functional.silu(gate)


_compiled = {}
# Grad mode, rank, dtype, layout, requires_grad and feature-size combinations each need their own graph;
# dynamo's default limit of 8 per function aborts the H3 AR forward.
RECOMPILE_LIMIT = 64


def _get(fn):
    if fn not in _compiled:
        if getattr(torch._dynamo.config, "recompile_limit", RECOMPILE_LIMIT) < RECOMPILE_LIMIT:
            torch._dynamo.config.load_config({"recompile_limit": RECOMPILE_LIMIT})
        _compiled[fn] = CompiledOp(fn, fullgraph=True)  # Dynamic only where marked.
    return _compiled[fn]


def available(device):
    """Confirm the compiler and a representative kernel work on this device."""
    if not hasattr(torch._dynamo.config, "recompile_limit"):
        return False
    op = _get(_rms_norm)
    x = torch.randn(1, 8, 64, device=device, dtype=torch.bfloat16)
    y = op(rows(x), x.new_ones(64), 1e-6)
    return op.enabled and bool(torch.isfinite(y).all())


def rows(tensor, dim=None):
    """Mark the row dimension (1 of [batch, rows, ...], else 0) dynamic; return the tensor."""
    if torch.is_tensor(tensor) and tensor.dim():
        torch._dynamo.maybe_mark_dynamic(tensor, (1 if tensor.dim() >= 3 else 0) if dim is None else dim)
    return tensor


# Callers keep their own eager path for these two and call them only when ENABLED.
def rms_norm(x, weight, eps):
    return _get(_rms_norm)(rows(x), weight, eps)


def rope(x, cos, sin):
    return _get(_rope)(rows(x), rows(cos, 0), rows(sin, 0))


def modulate(x, scale, shift):
    if not (ENABLED and x.is_cuda):
        return _modulate(x, scale, shift)
    return _get(_modulate)(rows(x), rows(scale), rows(shift))


def gated_residual(residual, gate, x):
    if not (ENABLED and x.is_cuda):
        return _gated_residual(residual, gate, x)
    return _get(_gated_residual)(rows(residual), rows(gate), rows(x))


def feed_forward(ff, x):
    """diffusers `FeedForward(activation_fn="swiglu")` (zero dropout) with its gate fused into one kernel."""
    if not (ENABLED and x.is_cuda):
        return ff(x)
    return ff.net[2](_get(_swiglu)(rows(ff.net[0].proj(x))))
