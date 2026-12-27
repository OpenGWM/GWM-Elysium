"""Tiny AutoEncoder for H3. The flattened layer order is part of the TAEH3 checkpoint."""

from __future__ import annotations

import threading

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class MemBlock(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(
            conv(n_in * 2, n_out), nn.ReLU(inplace=True), conv(n_out, n_out), nn.ReLU(inplace=True), conv(n_out, n_out)
        )
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, past):
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))


class TPool(nn.Module):
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f * stride, n_f, 1, bias=False)

    def forward(self, x):
        _NT, C, H, W = x.shape
        return self.conv(x.reshape(-1, self.stride * C, H, W))


class TGrow(nn.Module):
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x):
        _NT, C, H, W = x.shape
        x = self.conv(x)
        return x.reshape(-1, C, H, W)


def _apply(layers, frames, state):
    """Carry the preceding input of each temporal block across chunk boundaries."""
    batch = frames.shape[0]
    h = frames.flatten(0, 1)
    for i, block in enumerate(layers):
        if not isinstance(block, MemBlock):
            h = block(h)
            continue
        seq = h.unflatten(0, (batch, -1))
        if state[i] is None:
            state[i] = torch.zeros_like(seq[:, :1])
        prev = torch.cat((state[i], seq[:, :-1]), dim=1).flatten(0, 1)
        state[i].copy_(seq[:, -1:])
        h = block(h, prev)
    return h.unflatten(0, (batch, -1))


def _encoder():
    layers = [conv(12, 64), nn.ReLU(inplace=True)]
    for stride in (2, 2, 1):
        layers.extend([TPool(64, stride), conv(64, 64, stride=2, bias=False)])
        layers.extend(MemBlock(64, 64) for _ in range(3))
    return nn.Sequential(*layers, conv(64, 24))


def _decoder():
    layers = [Clamp(), conv(24, 256), nn.ReLU(inplace=True)]
    for dim, out_dim, stride in ((256, 128, 1), (128, 64, 2), (64, 64, 2)):
        layers.extend(MemBlock(dim, dim) for _ in range(3))
        layers.extend([nn.Upsample(scale_factor=2), TGrow(dim, stride), conv(dim, out_dim, bias=False)])
    return nn.Sequential(*layers, nn.ReLU(inplace=True), conv(64, 12))


class TAEHV(nn.Module):
    def __init__(self, checkpoint_path):
        super().__init__()
        self.encoder = _encoder()
        self.decoder = _decoder()
        self._stream_cg_lock = threading.Lock()
        self._stream_cg_cache = {}
        self._stream_cg_pool = None
        self._stream_cg_stream = None
        if checkpoint_path is not None:
            if str(checkpoint_path).endswith(".safetensors"):
                sd = load_file(str(checkpoint_path))
            else:
                sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            # Some checkpoints include a longer temporal upsampler. Keep its last output.
            for index, layer in enumerate(self.decoder):
                if isinstance(layer, TGrow):
                    key = f"decoder.{index}.conv.weight"
                    sd[key] = sd[key][-layer.conv.out_channels :]
            self.load_state_dict(sd)

    def clear_graphs(self):
        with self._stream_cg_lock:
            if self._stream_cg_stream is not None:
                torch.cuda.synchronize(self._stream_cg_stream.device)
            for entry in self._stream_cg_cache.values():
                entry["graph"].reset()
            self._stream_cg_cache.clear()
            self._stream_cg_stream = self._stream_cg_pool = None

    def encode_chunk(self, frames):
        """Encode 17 RGB frames with their three-frame left padding, in NTCHW order."""
        return _apply(self.encoder, F.pixel_unshuffle(frames, 2), [None] * len(self.encoder))

    def decode_chunk(self, latents, state):
        pixels = _apply(self.decoder, latents, state)
        return F.pixel_shuffle(pixels, 2).clamp_(0, 1)


class StreamingTAEH3Decoder:
    """Return the causal H3 frame groups (1,4,4,4,4) with no future lookahead."""

    is_taeh3 = True

    def __init__(self, taehv_model: TAEHV, use_cuda_graph: bool = True, allow_capture: bool = True):
        self.tae = taehv_model
        self.decoder = taehv_model.decoder
        self.use_cuda_graph = bool(use_cuda_graph)
        self.allow_capture = bool(allow_capture)
        self.reset()

    def reset(self):
        self.state = [None] * len(self.decoder)
        self.lat_cursor = 0

    def _ensure_graph_entry(self, shape_ntchw: tuple[int, int, int, int, int], dev: torch.device):
        N, T, C, H, W = shape_ntchw
        if T != 5:
            return None
        key = (N, T, C, H, W, str(dev))
        with self.tae._stream_cg_lock:
            cache = self.tae._stream_cg_cache
            entry = cache.get(key)
            if entry is not None:
                return entry
            if not self.allow_capture:
                return None

            static_z = torch.zeros((N, T, C, H, W), dtype=torch.float16, device=dev)
            state_bufs = [None] * len(self.decoder)

            def _body():
                pixels = self.tae.decode_chunk(static_z, state_bufs)
                return pixels[:, 3:].permute(0, 2, 1, 3, 4).contiguous()

            # Warmup allocates fixed-address MemBlock buffers. The graph reuses them in place.
            cap_stream = self.tae._stream_cg_stream
            if cap_stream is None:
                cap_stream = torch.cuda.Stream(dev, priority=-1)
                self.tae._stream_cg_stream = cap_stream
            caller_stream = torch.cuda.current_stream(dev)
            cap_stream.wait_stream(caller_stream)
            with torch.cuda.stream(cap_stream):
                _body()
                _body()
            caller_stream.wait_stream(cap_stream)
            for buf in state_bufs:
                if buf is not None:
                    buf.zero_()
            cap_stream.wait_stream(caller_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, pool=self.tae._stream_cg_pool, stream=cap_stream, capture_error_mode="thread_local"
            ):
                static_out = _body()
            if self.tae._stream_cg_pool is None:
                self.tae._stream_cg_pool = graph.pool()
            caller_stream.wait_stream(cap_stream)
            for buf in state_bufs:
                if buf is not None:
                    buf.zero_()
            if len(cache) >= 6:
                old = cache.pop(next(iter(cache)))
                if old["last_stream"] is not None:
                    old["last_stream"].synchronize()
                old["graph"].reset()
            entry = {
                "graph": graph,
                "static_z": static_z,
                "static_out": static_out,
                "state_bufs": state_bufs,
                "last_stream": None,
            }
            cache[key] = entry
            return entry

    @torch.no_grad()
    def warm(self, shape_ncthw: tuple[int, int, int, int, int], dev: torch.device) -> None:
        N, C, T, H, W = shape_ncthw
        if not self.use_cuda_graph or T != 5:
            return
        prev = self.allow_capture
        self.allow_capture = True
        try:
            with torch.cuda.device(dev):
                self._ensure_graph_entry((N, T, C, H, W), dev)
        finally:
            self.allow_capture = prev

    def _run_graph_chunk5(self, z_ncthw: torch.Tensor) -> torch.Tensor | None:
        z = z_ncthw.permute(0, 2, 1, 3, 4).to(dtype=torch.float16).contiguous()
        N, T, C, H, W = z.shape
        dev = z.device
        entry = self._ensure_graph_entry((N, T, C, H, W), dev)
        if entry is None:
            return None
        caller_stream = torch.cuda.current_stream(dev)
        with self.tae._stream_cg_lock:
            last_st = entry.get("last_stream")
            if last_st is not None and last_st is not caller_stream:
                caller_stream.wait_stream(last_st)
            state_bufs = entry["state_bufs"]
            for idx, buf in enumerate(state_bufs):
                if buf is None:
                    continue
                cur_s = self.state[idx]
                if cur_s is None:
                    buf.zero_()
                else:
                    buf.copy_(cur_s)
            entry["static_z"].copy_(z)
            entry["graph"].replay()
            for idx, buf in enumerate(state_bufs):
                if buf is None:
                    continue
                state = self.state[idx]
                if state is None:
                    self.state[idx] = buf.clone()
                else:
                    state.copy_(buf)
            entry["last_stream"] = caller_stream
            self.lat_cursor += T
            return entry["static_out"].clone()

    @torch.no_grad()
    def push(self, z_ncthw: torch.Tensor) -> torch.Tensor:
        if self.use_cuda_graph and z_ncthw.is_cuda and z_ncthw.shape[2] == 5 and self.lat_cursor % 5 == 0:
            out = self._run_graph_chunk5(z_ncthw)
            if out is not None:
                return out
        z = z_ncthw.permute(0, 2, 1, 3, 4).to(dtype=torch.float16).contiguous()
        raw = self.tae.decode_chunk(z, self.state)
        keep = []
        for j in range(z.shape[1]):
            # Drop only the three padding frames at the start of each five-latent group.
            skip = 3 if (self.lat_cursor + j) % 5 == 0 else 0
            keep.append(raw[:, 4 * j + skip : 4 * (j + 1)])
        self.lat_cursor += z.shape[1]
        return torch.cat(keep, dim=1).permute(0, 2, 1, 3, 4).contiguous()
