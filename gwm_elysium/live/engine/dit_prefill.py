"""Condition the next live chunk with a sliding, optionally offloaded source history."""

from __future__ import annotations

import torch

from .dit_worker import DT, DT_CHUNK


class _PinnedV2VSlotPool:
    """Reuse pinned host memory across the sliding window on a single GPU."""

    def __init__(self, nb: int, max_slots: int, dtype: torch.dtype):
        self.nb = int(nb)
        self.max_slots = max(2, int(max_slots))
        self.dtype = dtype
        self._free: list[dict] = []

    def acquire(self, rows: int, hd: int, need_q_kraw: bool, nT: int) -> dict:
        while self._free:
            slot = self._free.pop()
            if slot["cap_rows"] >= rows and slot["hd"] == hd and (not need_q_kraw or slot["cap_nT"] >= nT):
                slot["rows"] = rows
                slot["nT"] = nT
                return slot
        cap_rows = max(rows, 512)
        cap_nT = max(nT, 256) if need_q_kraw else 0
        return {
            "cap_rows": cap_rows,
            "cap_nT": cap_nT,
            "hd": hd,
            "rows": rows,
            "nT": nT,
            "k_rot": [torch.empty((cap_rows, hd), dtype=self.dtype, pin_memory=True) for _ in range(self.nb)],
            "v": [torch.empty((cap_rows, hd), dtype=self.dtype, pin_memory=True) for _ in range(self.nb)],
            "q_k_raw": (
                [torch.empty((cap_nT, hd), dtype=self.dtype, pin_memory=True) for _ in range(self.nb)]
                if need_q_kraw
                else None
            ),
        }

    def release(self, slot: dict) -> None:
        if len(self._free) < self.max_slots:
            self._free.append(slot)


class _Prefetch:
    """Overlap attention with uploading the next layer of offloaded history."""

    def __init__(self, history, device, compute, transfer, blocks):
        self.history, self.device = history, device
        self.compute, self.transfer = compute, transfer
        self.blocks = blocks
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.reusable = [torch.cuda.Event(), torch.cuda.Event()]
        self.slots = [([], []), ([], [])]
        for event in self.reusable:
            event.record(compute)
        self._stage(0)

    def _stage(self, layer):
        if layer >= self.blocks:
            return
        slot = layer % 2
        self.transfer.wait_event(self.reusable[slot])
        with torch.cuda.stream(self.transfer):
            self.slots[slot] = (
                [e["k_rot"][layer].to(self.device, non_blocking=True) for e in self.history],
                [e["v"][layer].to(self.device, non_blocking=True) for e in self.history],
            )
            self.ready[slot].record(self.transfer)

    def join(self, layer, global_k, global_v, k, v):
        slot = layer % 2
        self.compute.wait_event(self.ready[slot])
        keys, values = self.slots[slot]
        for tensor in (*keys, *values):
            tensor.record_stream(self.compute)
        self._stage(layer + 1)
        result = torch.cat([global_k, *keys, k]), torch.cat([global_v, *values, v])
        self.reusable[slot].record(self.compute)
        return result


class VideoHistory:
    def __init__(self, layers, tables, rope_mode):
        self.layers, self.tables, self.rope_mode = layers, tables, rope_mode
        self.dev, self.model, self.blocks = layers.dev, layers.model, layers.blocks
        self.h, self.d, self.sp = layers.h, layers.d, layers.sp
        self._h2d_stream = torch.cuda.Stream(self.dev) if self.sp == 1 else None
        self._v2v_pin_pool = None

    def start(self, window):
        if self.sp == 1:
            self._v2v_pin_pool = _PinnedV2VSlotPool(len(self.blocks), window + 2, DT)

    def release(self, entries: list[dict]) -> None:
        if self._v2v_pin_pool is not None:
            for e in entries:
                ps = e.get("pin_slot")
                if ps is not None:
                    self._v2v_pin_pool.release(ps)
                    e["pin_slot"] = None

    @torch.no_grad()
    def prefill(self, session, chunk_idx: int, t_embeds: torch.Tensor, t_tags: torch.Tensor, src_rows: torch.Tensor):
        """Incremental COND prefill for one live-camera source chunk (temporal Qwen + source video latents)."""
        S, m, dev = session, self.model, self.dev
        nb = len(self.blocks)
        # Never let a source embedding spill into the next chunk's rotary slots.
        t_embeds = t_embeds[: S.v2v_qwen_slot]
        nT = t_embeds.shape[0]
        kv_win = max(2, int(S.kv_window))

        hist = S.v2v_hist[-(kv_win - 1) :]
        x_q = m.context_embedder(t_embeds.to(dev)[None].to(m.context_embedder.weight.dtype))
        past_ref = [[S.ref_g[li]] + [e["ref"][li] for e in hist] for li in range(len(S.ref_g))]
        x_q, own_ref = self.layers.refine(x_q, past_ref)
        with torch.autocast("cuda", enabled=False):
            x_v = m.proj_in(src_rows.to(dev)[None].to(m.proj_in.weight.dtype))
        X = torch.cat([x_q.to(DT), x_v.to(DT)], dim=1)
        n_own = X.shape[1]

        pos = torch.zeros((n_own, 3), dtype=torch.float64, device=dev)
        first_win = 0 if self.rope_mode == "native_absolute" else max(0, chunk_idx - kv_win + 1)
        shift_dt = first_win * DT_CHUNK
        q_slot = len(hist) if shift_dt > 0.0 else chunk_idx
        qwen_cursor = S.g_text_slot + q_slot * S.v2v_qwen_slot + shift_dt
        pos[:nT, 0] = qwen_cursor + torch.arange(nT, dtype=torch.float64, device=dev)
        pos[nT:, 0] = S.src_video_t0 + chunk_idx * DT_CHUNK + S.chunk_t0
        pos[nT:, 1:] = S.chunk_grid
        cos_own, sin_own = m.rope(pos)

        tags = torch.zeros(n_own, dtype=torch.long, device=dev)
        tags[:nT] = t_tags[:nT].to(dev).clamp_min(0)

        tabs, index_full = self.tables.conditioning(tags, nT)
        sl, L = self.layers.local(n_own)
        h = X[:, sl]
        index = index_full[sl]

        g_k_cur = self.layers.global_keys(S, shift_dt)

        need_q_kraw = self.rope_mode != "native_absolute"
        hist_q_rot = None
        if shift_dt > 0.0 and hist:
            hq_pos_parts = []
            for j_h, e in enumerate(hist):
                enT = int(e["nT"])
                if enT > 0:
                    pq = torch.zeros((enT, 3), dtype=torch.float64, device=dev)
                    pq[:, 0] = (
                        S.g_text_slot
                        + j_h * S.v2v_qwen_slot
                        + shift_dt
                        + torch.arange(enT, dtype=torch.float64, device=dev)
                    )
                    hq_pos_parts.append(pq)
            if hq_pos_parts:
                hist_q_rot = m.rope(torch.cat(hq_pos_parts, dim=0))

        compute_stream = torch.cuda.current_stream(dev)
        prefetch = None
        if self._h2d_stream is not None and hist and hist_q_rot is None:
            prefetch = _Prefetch(hist, dev, compute_stream, self._h2d_stream, nb)
        own_k_rot, own_v = [], []
        own_q_kraw = []
        pin_slot = None
        if self._v2v_pin_pool is not None:
            pin_slot = self._v2v_pin_pool.acquire(n_own, self.h * self.d, need_q_kraw, nT)

        def keys(li, kr, v, kraw):
            own_k_rot.append(kr)
            own_v.append(v)
            if need_q_kraw:
                own_q_kraw.append(kraw[:nT].clone())

            if prefetch is not None:
                return prefetch.join(li, g_k_cur[li], S.g_v[li], kr, v)

            ks = [g_k_cur[li]]
            if hist_q_rot is not None:
                cq_h, sq_h = hist_q_rot
                hq_cat = torch.cat([e["q_k_raw"][li].to(dev, non_blocking=True) for e in hist if e["nT"] > 0], dim=0)
                hq_all = self.layers.rope(hq_cat.view(1, -1, self.h, self.d), cq_h, sq_h)[0].flatten(1)
                qo = 0
                for e in hist:
                    enT = int(e["nT"])
                    if enT > 0:
                        ks.append(hq_all[qo : qo + enT])
                        qo += enT
                    ek = e["k_rot"][li].to(dev, non_blocking=True)
                    if ek.shape[0] > enT:
                        ks.append(ek[enT:])
            else:
                for e in hist:
                    ks.append(e["k_rot"][li].to(dev, non_blocking=True))
            ks.append(kr)
            vs = [S.g_v[li]] + [e["v"][li].to(dev, non_blocking=True) for e in hist] + [v]
            return torch.cat(ks, dim=0), torch.cat(vs, dim=0)

        for li in range(nb):
            h = self.layers.block(li, h, tabs[li], index, cos_own, sin_own, L, keys)

        cached = {"k_rot": own_k_rot, "v": own_v}
        if need_q_kraw:
            cached["q_k_raw"] = own_q_kraw
        if pin_slot is not None:
            for name, tensors in cached.items():
                cached[name] = [
                    dest[: len(t)].copy_(t, non_blocking=True) for dest, t in zip(pin_slot[name], tensors, strict=True)
                ]
            compute_stream.synchronize()
        entry = {"nT": nT, "ref": own_ref, "pin_slot": pin_slot, **cached}
        S.v2v_hist.append(entry)
        while len(S.v2v_hist) > kv_win:
            evicted = S.v2v_hist.pop(0)
            self.release([evicted])
        return own_k_rot, own_v
