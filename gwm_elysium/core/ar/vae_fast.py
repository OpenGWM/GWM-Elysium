"""Live video codec optimizations for FP16 convolutions, fused layers and CUDA graph replay."""

import types

import torch
import torch.nn.functional as F
from torch import nn

from gwm_elysium.models import attention_utils
from gwm_elysium.models.compilation import CompiledOp


def cast_vae(vae, dtype=torch.float16):
    from gwm_elysium.models.video_encoder import MiniMaxH3VideoCausalConv3d

    for module in vae.modules():
        if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.Linear)):
            module.to(dtype)
        if isinstance(module, MiniMaxH3VideoCausalConv3d):
            # The first encoder block exceeds 32-bit indexing at 17 frames of 768p.
            module.max_conv_elements = 2**31 - 1
    return vae


def _rope(x, cos, sin):
    d = cos.shape[-1]
    rot, keep = x[..., :d], x[..., d:]
    first, second = rot.chunk(2, dim=-1)
    return torch.cat([rot * cos + torch.cat([-second, first], dim=-1) * sin, keep], dim=-1)


@CompiledOp
def rms_norm(h, weight, eps: float):
    return F.rms_norm(h.float(), (h.shape[-1],), weight, eps).to(h.dtype)


@CompiledOp
def rotate_qk(q, k, eps_q: float, eps_k: float, cos, sin):
    dtype = q.dtype
    q = F.rms_norm(q.float(), (q.shape[-1],), None, eps_q).to(dtype)
    k = F.rms_norm(k.float(), (k.shape[-1],), None, eps_k).to(dtype)
    cos, sin = cos.to(dtype), sin.to(dtype)
    return _rope(q, cos, sin), _rope(k, cos, sin)


@CompiledOp
def residual_norm(h, y, scale, weight, eps: float):
    h = h + y * scale
    return h, F.rms_norm(h.float(), (h.shape[-1],), weight, eps).to(h.dtype)


@CompiledOp
def swiglu(y):
    hidden, gate = y.chunk(2, dim=-1)
    return hidden * F.silu(gate)


@CompiledOp
def residual(h, y, scale):
    return h + y * scale


def _block_forward(self, hidden_states, rotary_emb):
    """MiniMaxH3VideoTransformerBlock.forward + MiniMaxH3VideoAttnProcessor (fp16 path, RoPE given)."""
    attn = self.attn
    compile_ops = self.compile_ops
    x = rms_norm(hidden_states, self.norm1.weight, self.norm1.eps, use_compile=compile_ops)
    q, k, v = F.linear(x, *self.qkv).unflatten(2, (3, attn.heads, -1)).unbind(2)
    q, k = rotate_qk(q, k, attn.norm_q.eps, attn.norm_k.eps, *rotary_emb, use_compile=compile_ops)
    context = attention_utils.attention(q, k, v, attention_type=self.attention_type, packed=True)
    out = attn.to_out[0](context.flatten(2, 3).type_as(q))
    h, x = residual_norm(hidden_states, out, self.scale1, self.norm2.weight, self.norm2.eps, use_compile=compile_ops)
    y = self.ff.net[2](swiglu(self.ff.net[0].proj(x), use_compile=compile_ops))
    return residual(h, y, self.scale2, use_compile=compile_ops)


def fuse_decoder(vae, compile_ops: bool | None = None, *, attention_type=None):
    for block in vae.decoder.transformer_blocks:
        block.attention_type = attention_type
        block.compile_ops = compile_ops is not False
        linears = block.attn.to_q, block.attn.to_k, block.attn.to_v
        block.qkv = weight, bias = (torch.cat([m.weight for m in linears]), torch.cat([m.bias for m in linears]))
        for m, w, b in zip(linears, weight.chunk(3), bias.chunk(3), strict=True):
            m.weight, m.bias = nn.Parameter(w, requires_grad=False), nn.Parameter(b, requires_grad=False)
        block.forward = types.MethodType(_block_forward, block)
    return vae


@CompiledOp
def frame_group_norm_silu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, num_groups: int, eps: float):
    b, c, t, h, w = x.shape
    y = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h, w).float()
    y = F.group_norm(y, num_groups, weight.float(), bias.float(), eps)
    y = F.silu(y).to(x.dtype)
    return y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def group_norm_silu(norm, x: torch.Tensor, compile_ops: bool) -> torch.Tensor:
    # Keep T==1 arbitrary reference-image shapes eager to avoid per-aspect Inductor recompiles.
    if x.shape[2] <= 1:
        return F.silu(norm(x))
    return frame_group_norm_silu(x, norm.weight, norm.bias, norm.num_groups, norm.eps, use_compile=compile_ops)


def _resnet_enc_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    residual = hidden_states
    hidden_states = group_norm_silu(self.norm1, hidden_states, self.compile_ops)
    hidden_states = self.conv1(hidden_states)
    hidden_states = group_norm_silu(self.norm2, hidden_states, self.compile_ops)
    hidden_states = self.conv2(hidden_states)
    if self.conv_shortcut is not None:
        residual = self.conv_shortcut(residual)
    return residual + hidden_states


def _encoder_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.conv_in(hidden_states)
    for down_block in self.down_blocks:
        hidden_states = down_block(hidden_states)
    hidden_states = group_norm_silu(self.norm_out, hidden_states, self.compile_ops)
    return self.conv_out(hidden_states)


def fuse_encoder(vae, compile_ops: bool | None = None):
    """Fuse MiniMaxH3VideoGroupNorm + SiLU across 3D encoder resnets & tail norm (exact FP32 group stats)."""
    enc = getattr(vae, "encoder", None)
    if enc is None:
        return vae
    enc.compile_ops = compile_ops is not False
    for down_block in enc.down_blocks:
        for resnet in down_block.resnets:
            resnet.compile_ops = enc.compile_ops
            resnet.forward = types.MethodType(_resnet_enc_forward, resnet)
    enc.forward = types.MethodType(_encoder_forward, enc)
    return vae


class GraphDecode:
    """Replay fixed-size codec windows on one worker, sharing a bounded CUDA graph pool."""

    def __init__(self, decode, max_entries: int = 3):
        self.decode = decode
        self.max_entries = max(1, max_entries)
        self.graphs = {}
        self.pool = self.stream = None

    def clear(self):
        # The capture and replay streams can differ, especially after warmup.
        if self.stream is not None:
            torch.cuda.synchronize(self.stream.device)
        for graph, _, _ in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.pool = self.stream = None

    def warm(self, shape, device):
        """Compile and capture one window shape on this thread, so the decode worker only replays."""
        with (
            torch.no_grad(),
            torch.cuda.device(device),
            torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
        ):
            self(torch.zeros(shape, device=device))

    def capture(self, window):
        static, device = window.clone(), window.device
        stream = self.stream = self.stream or torch.cuda.Stream(device, priority=-1)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            self.decode(static)  # Compile before capture.
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=stream, capture_error_mode="thread_local"):
            out = self.decode(static)
        self.pool = self.pool or graph.pool()
        return graph, static, out

    def __call__(self, window):
        key = tuple(window.shape)
        if key not in self.graphs:
            if len(self.graphs) >= self.max_entries:
                self.clear()
            self.graphs[key] = self.capture(window)
        graph, static, out = self.graphs[key]
        static.copy_(window)
        graph.replay()
        return out.clone(memory_format=torch.contiguous_format)


__all__ = ["GraphDecode", "cast_vae", "fuse_decoder", "fuse_encoder"]
