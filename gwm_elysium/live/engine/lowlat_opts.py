"""Reusable KV storage for denoising and pinned frame buffers for playback."""

from __future__ import annotations

import gc
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch


class TargetGraphCache:
    """Cache CUDA graphs by video rows, audio rows and attention window."""

    def __init__(
        self,
        num_blocks: int,
        heads_per_rank: int,
        head_dim: int,
        dtype: torch.dtype,
        dev: torch.device,
        max_entries: int = 8,
    ):
        self.nb = int(num_blocks)
        self.h = int(heads_per_rank)
        self.d = int(head_dim)
        self.hd = self.h * self.d
        self.dtype = dtype
        self.dev = dev
        self.max_entries = max(4, int(max_entries))

        self.cap = 0
        self.kbuf: list[torch.Tensor] | None = None
        self.vbuf: list[torch.Tensor] | None = None
        self.pool = None
        self.capture_stream: torch.cuda.Stream | None = None
        self.entries: OrderedDict[tuple[int, int, int], SimpleNamespace] = OrderedDict()

        # Eager execution reuses a single pair of KV buffers across all blocks.
        self.eager_entries: OrderedDict[tuple[int, int, int], SimpleNamespace] = OrderedDict()
        self.eager_scratch: tuple[torch.Tensor, torch.Tensor] | None = None

    def release_entries(self, entries) -> None:
        # Replays can include NCCL collectives on the current worker stream.
        if self.capture_stream is not None:
            torch.cuda.synchronize(self.dev)
        for entry in entries:
            if entry.graph is not None:
                entry.graph.reset()
            entry.graph = entry.out_v = entry.out_a = None
            entry.kbuf = entry.vbuf = None

    def clear_graph(self) -> None:
        self.release_entries(self.entries.values())
        self.entries.clear()
        self.kbuf = self.vbuf = None
        self.pool = self.capture_stream = None
        self.cap = 0
        gc.collect()
        torch.cuda.empty_cache()

    def clear(self) -> None:
        self.eager_entries.clear()
        self.eager_scratch = None
        self.clear_graph()

    def ensure_eager_scratch(self, need_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a reusable single-layer (cap, hd) K/V scratch pair for eager dynamic attention."""
        need = int(need_rows)
        if self.eager_scratch is None or need > self.eager_scratch[0].shape[0]:
            new_cap = -(-max(need, 2048) // 2048) * 2048
            keys = torch.empty((new_cap, self.hd), dtype=self.dtype, device=self.dev)
            self.eager_scratch = keys, torch.empty_like(keys)
        return self.eager_scratch

    def ensure(
        self,
        nV: int,
        nA: int,
        cap: int,
        cos_dim: int,
        *,
        use_graph: bool,
        local_fn,
        pair_temb_fn,
        split_fn,
        window_chunks: int,
    ) -> SimpleNamespace:
        R = int(nV) + int(nA)
        key = (int(nV), int(nA), window_chunks)
        bcap = -(-int(cap) // 2048) * 2048

        if use_graph:
            if self.kbuf is None or bcap > self.cap:
                self.clear_graph()
                self.cap = bcap
                self.kbuf = [torch.zeros(bcap, self.hd, dtype=self.dtype, device=self.dev) for _ in range(self.nb)]
                self.vbuf = [torch.zeros(bcap, self.hd, dtype=self.dtype, device=self.dev) for _ in range(self.nb)]
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                return entry
            if len(self.entries) >= self.max_entries:
                _, evicted = self.entries.popitem(last=False)
                self.release_entries((evicted,))
                del evicted
            if self.pool is not None and not any(e.graph is not None for e in self.entries.values()):
                self.pool = None
                gc.collect()
                torch.cuda.empty_cache()
        else:
            if self.kbuf is not None or self.entries:
                self.clear_graph()
            entry = self.eager_entries.get(key)
            if entry is not None:
                entry.cap = max(entry.cap, bcap)
                self.eager_entries.move_to_end(key)
                return entry
            while len(self.eager_entries) >= self.max_entries:
                self.eager_entries.popitem(last=False)

        sl, L = local_fn(R)
        v_start = min(sl.start, int(nV))
        v_stop = min(sl.stop, int(nV))
        a_start = max(sl.start, int(nV)) - int(nV)
        a_stop = max(sl.stop, int(nV)) - int(nV)
        nV_loc = v_stop - v_start
        nA_loc = a_stop - a_start
        n_loc = sl.stop - sl.start

        # Coupled 2-timestep buffer: slot 0 = video (tag 0 -> adaln row 0), slot 1 = audio (tag 2 -> adaln row 5)
        temb_pair, mods_pair = pair_temb_fn(1.0, 1.0)
        mods_buf = mods_pair.clone() if use_graph else mods_pair
        adaln_idx = torch.zeros(n_loc, dtype=torch.long, device=self.dev)
        t_idx = torch.zeros(n_loc, dtype=torch.long, device=self.dev)
        if nA_loc > 0:
            adaln_idx[nV_loc:] = 5  # 1 * 3 + AUDIO_TAG(2)
            t_idx[nV_loc:] = 1

        entry = SimpleNamespace(
            nV=int(nV),
            nA=int(nA),
            R=R,
            cap=self.cap if use_graph else bcap,
            L=L,
            sl=sl,
            v_sl=slice(v_start, v_stop),
            a_sl=slice(a_start, a_stop),
            nV_loc=nV_loc,
            nA_loc=nA_loc,
            graph=None,
            out_v=None,
            out_a=None,
            last_k=None,
            last_v=None,
            kbuf=self.kbuf if use_graph else None,
            vbuf=self.vbuf if use_graph else None,
            x_v=torch.zeros(max(1, nV_loc), 96, dtype=torch.float32, device=self.dev) if use_graph else None,
            x_a=torch.zeros(max(1, nA_loc), 32, dtype=torch.float32, device=self.dev) if use_graph else None,
            cos=torch.zeros(R, cos_dim, dtype=torch.float32, device=self.dev) if use_graph else None,
            sin=torch.zeros(R, cos_dim, dtype=torch.float32, device=self.dev) if use_graph else None,
            adaln_idx=adaln_idx,
            t_idx=t_idx,
            slots=torch.arange(R, device=self.dev) if use_graph else None,
            seqlens=torch.zeros(1, dtype=torch.int32, device=self.dev) if use_graph else None,
            temb=temb_pair.clone() if use_graph else None,
            mods=mods_buf if use_graph else None,
            views_v0=[tuple(mods_buf[li][:, 0:1].unbind(0)) for li in range(self.nb)] if use_graph else None,
            views_full=[tuple(mods_buf[li].unbind(0)) for li in range(self.nb)] if use_graph else None,
            split=split_fn(R, min(self.cap, 3000 + window_chunks * R), self.cap) if use_graph else None,
        )
        if use_graph:
            self.entries[key] = entry
        else:
            self.eager_entries[key] = entry
        return entry


class PinnedFrameRing:
    """Pre-allocated pinned host uint8 ring for fast non-blocking GPU->CPU frame DMA."""

    def __init__(self, num_slots: int = 2):
        self.num_slots = max(2, int(num_slots))
        self._slots: list[torch.Tensor] = []
        self._idx = 0
        self._shape: tuple[int, int, int] | None = None

    def _ensure(self, t: int, h: int, w: int) -> None:
        if self._shape is not None:
            mt, ch, cw = self._shape
            if mt >= t and ch == h and cw == w:
                return
        max_t = max(t, 17)
        self._slots = [torch.empty((max_t, h, w, 3), dtype=torch.uint8, pin_memory=True) for _ in range(self.num_slots)]
        self._shape = (max_t, h, w)
        self._idx = 0

    def copy_from_gpu(self, gpu_u8: torch.Tensor, stream: torch.cuda.Stream) -> np.ndarray:
        """Copy GPU uint8 [T, H, W, 3] via pinned host DMA and return an independent numpy array."""
        t, h, w, c = gpu_u8.shape
        if c != 3:
            raise ValueError(f"Expected [T, H, W, 3] uint8 tensor, got {tuple(gpu_u8.shape)}")
        self._ensure(t, h, w)
        slot = self._slots[self._idx]
        self._idx = (self._idx + 1) % self.num_slots
        dst = slot[:t]
        dst.copy_(gpu_u8, non_blocking=True)
        stream.synchronize()
        return np.array(dst.numpy(), copy=True)
