"""Chunk denoising and clean-history commits using one graph per packed shape."""

from __future__ import annotations

import time

import torch

from .audio_stream import audio_chunk_span
from .dit_backends import cache_attention
from .dit_split import AttentionSplit
from .dit_worker import CHUNK_LAT, DT, DT_CHUNK, all_ranks, log
from .lowlat_opts import TargetGraphCache


def _copy_prefix(prefix, layer, keys, values):
    offset = 0
    for key, value in prefix:
        end = offset + key[layer].shape[0]
        keys[offset:end].copy_(key[layer])
        values[offset:end].copy_(value[layer])
        offset = end


def chunk_noise(session, chunk, seed, layout, device, steps):
    """Yield the same video-then-audio SGF draws on every rank, slicing only after sampling."""
    from gwm_elysium.pipeline.latents import patchify_video_latents

    shape = (1, 24, CHUNK_LAT, session.lat_h, session.lat_w)
    state = getattr(session, "noise_state", None)
    if state is None:
        # A camera stream has no known duration and can restart at any chunk.
        generator = torch.Generator(device=device).manual_seed(seed)
    else:
        # A finite TI2VA clip continues the offline CPU generator after the keyframe draw.
        if chunk == 0:
            session.generator = torch.Generator().set_state(state)
            frames = CHUNK_LAT * session.max_chunks
            ticks = audio_chunk_span(session.max_chunks - 1)[1] if session.audio_enabled else 0
            session.noise_video = torch.randn(
                (1, 24, frames, *shape[-2:]), generator=session.generator, dtype=torch.float32
            )
            session.noise_audio = torch.randn((2 * ticks, 32), generator=session.generator, dtype=torch.float32)
        generator = session.generator

    for step in range(steps):
        if state is not None and step == 0:
            start = chunk * CHUNK_LAT
            offset = 2 * audio_chunk_span(chunk)[0]
            video = session.noise_video[:, :, start : start + CHUNK_LAT]
            audio = session.noise_audio[offset : offset + layout.nA]
        else:
            video = torch.randn(shape, generator=generator, device=generator.device, dtype=torch.float32)
            audio = torch.randn((layout.nA, 32), generator=generator, device=generator.device, dtype=torch.float32)
        rows = patchify_video_latents(video, (1, 2, 2))
        yield rows[layout.v_sl].to(device, non_blocking=True), audio[layout.a_sl].to(device, non_blocking=True)


class ChunkSampler:
    def __init__(self, layers, tables, rope_mode):
        self.layers = layers
        self.tables = tables
        self.dev, self.model, self.blocks = layers.dev, layers.model, layers.blocks
        self.h, self.d = layers.h, layers.d
        self.rank, self.r, self.sp = layers.rank, layers.r, layers.sp
        self.rope_mode = rope_mode
        self.split = AttentionSplit(layers)
        self.graphs_enabled = layers.args.graph and layers.kv_backend is not None
        self.cache = TargetGraphCache(len(self.blocks), self.h, self.d, DT, self.dev, max_entries=8)

    def graph_fits(self, session, cap):
        """Reserve space for future history. All ranks must enter the same CUDA graph."""
        runtime = self.layers.runtime
        if not self.graphs_enabled or (self.sp > 1 and not runtime.low_vram):
            return self.graphs_enabled
        free, _ = torch.cuda.mem_get_info(self.dev)
        gib = 2**30
        row_size = 2 * len(self.blocks) * self.h * self.d * DT.itemsize
        capacity = -(-cap // 2048) * 2048
        growth = max(0, capacity - self.cache.cap)
        chunk = session.chunk_rows + 58
        clean = max(1, session.kv_window - 1)
        pending = max(0, clean - len(session.clean_hist))
        if self.sp == 1:
            # Source history is offloaded, and the VAE runs on this same GPU.
            return (growth + pending * chunk) * row_size <= free - 12 * gib

        source = session.kv_window + 1
        pending += max(0, source - len(session.v2v_hist))
        remaining = (growth + pending * chunk) * row_size
        peak_kv = (max(capacity, self.cache.cap) + (clean + source) * chunk) * row_size
        # Ada needs room for compressed weights, optional tile decoding and graph workspace.
        resident = 20.5 + (2.2 if self.layers.args.dist_vae_decode else 0)
        fits = remaining <= free - 5 * gib and peak_kv <= (runtime.memory_gib - resident - 5) * gib
        return all_ranks(fits, self.dev, self.layers.group)

    def prepare(self, session, audio_rows, min_rows=0):
        n_video = session.chunk_rows
        window = session.kv_window
        prompt = len(session.g_k[0])
        prompt_budget = max(prompt, session.g_text_slot + 3072) if self.sp > 1 else prompt + 128
        source = n_video + session.v2v_qwen_slot
        cap = max(min_rows, prompt_budget + source + max(2, window) * (n_video + 58))
        return self.cache.ensure(
            n_video,
            audio_rows,
            cap,
            session.cos_dim,
            use_graph=self.graph_fits(session, cap),
            local_fn=self.layers.local,
            pair_temb_fn=self.tables.pair_time,
            split_fn=self.split.plan,
            window_chunks=window,
        )

    def _graph_body(self, g):
        def attn_fn(li, q, kr, v, _k=None):
            kc = g.kbuf[li].view(1, -1, self.h, self.d)
            vc = g.vbuf[li].view(1, -1, self.h, self.d)
            kc.index_copy_(1, g.slots, kr.to(kc.dtype))
            vc.index_copy_(1, g.slots, v.to(vc.dtype))
            if g.split is not None:
                return self.split.attend(q[0].to(DT), kc[0], vc[0], g.split)[None]
            return cache_attention(
                self.layers.kv_backend, self.layers.runtime.flash_version, q.to(DT), kc, vc, g.seqlens
            )

        views = g.views_full if g.nA_loc else g.views_v0
        return self.layers.target(g, g.x_v, g.x_a, g.temb, views, g.cos, g.sin, attn_fn)

    def _capture_graph(self, g):
        t0 = time.time()
        with torch.autocast("cuda", dtype=DT, cache_enabled=False):
            stream = self.cache.capture_stream
            if stream is None:
                stream = torch.cuda.Stream(self.dev, priority=-1)
                self.cache.capture_stream = stream
            stream.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(stream):
                self._graph_body(g)
            torch.cuda.current_stream(self.dev).wait_stream(stream)
            torch.cuda.synchronize(self.dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.cache.pool, stream=stream, capture_error_mode="thread_local"):
                out_v, out_a = self._graph_body(g)
            if self.cache.pool is None:
                self.cache.pool = graph.pool()
            g.graph, g.out_v, g.out_a = graph, out_v, out_a
        torch.cuda.synchronize(self.dev)
        if self.r == 0:
            log(self.rank, f"captured AV CUDA graph (nV={g.nV}, nA={g.nA}, cap={g.cap}) in {time.time() - t0:.1f}s")

    @torch.no_grad()
    def target_chunk(
        self,
        session,
        chunk_idx: int,
        seed: int,
        video_shift: float,
        audio_shift: float,
        v2v_kv,
        *,
        steps: int,
        defer_commit: bool = False,
    ):
        """Denoise a source chunk and commit its clean prediction to the session."""
        S, m, dev = session, self.model, self.dev
        nb = len(self.blocks)
        nV = S.chunk_rows

        a0, a1 = audio_chunk_span(chunk_idx) if S.audio_enabled else (0, 0)
        nA_ch = a1 - a0
        nA = 2 * nA_ch
        R = nV + nA

        # Global prompt, source conditions and committed target chunks share one row order.
        first = 0 if self.rope_mode == "native_absolute" else max(0, chunk_idx - max(2, S.kv_window) + 1)
        prefix = [(self.layers.global_keys(S, first * DT_CHUNK), S.g_v)]
        if v2v_kv is not None:
            prefix.append(v2v_kv)
        prefix.extend((k, v) for _, k, v in S.clean_hist)
        slot = sum(keys[0].shape[0] for keys, _ in prefix)
        stop = slot + R
        g = self.prepare(S, nA, stop + 256)
        if g.kbuf is not None:
            for layer in range(nb):
                _copy_prefix(prefix, layer, g.kbuf[layer], g.vbuf[layer])
            torch.arange(slot, stop, device=dev, out=g.slots)
            g.seqlens.fill_(stop)
            if g.split is not None:
                self.split.set_bounds(g.split, stop)
        else:
            eager_k_buf, eager_v_buf = self.cache.ensure_eager_scratch(stop)

        # Video rows are followed by the left and right audio channels.
        pos = torch.zeros((R, 3), dtype=torch.float64, device=dev)
        pos[:nV, 0] = S.target_t0 + chunk_idx * DT_CHUNK + S.chunk_t0
        pos[:nV, 1:] = S.chunk_grid
        if nA > 0:
            t_audio = S.target_t0 + torch.arange(a0, a1, dtype=torch.float64, device=dev)
            pos[nV:, 0] = t_audio.repeat(2)
            pos[nV : nV + nA_ch, 2] = S.w_left
            pos[nV + nA_ch :, 2] = S.w_right
        cos_n, sin_n = m.rope(pos)
        if g.kbuf is not None:
            g.cos.copy_(cos_n)
            g.sin.copy_(sin_n)

        def run_fwd(xv_loc: torch.Tensor, xa_loc: torch.Tensor, tv: float, ta: float, save_kv: bool = False):
            temb, mods = self.tables.pair_time(tv, ta)
            if g.kbuf is not None:
                if g.nV_loc > 0:
                    g.x_v.copy_(xv_loc)
                if g.nA_loc > 0:
                    g.x_a.copy_(xa_loc)
                g.temb.copy_(temb)
                g.mods.copy_(mods)
                if g.graph is None:
                    self._capture_graph(g)
                # Capture records kernels without executing them.
                g.graph.replay()
                return g.out_v.clone(), g.out_a.clone()

            # Eager attention reuses one pair of buffers for all layers.
            if save_kv:
                g.last_k = [None] * nb
                g.last_v = [None] * nb

            def attn_fn(li, q, kr, v, _k=None):
                ck = kr[0].flatten(1)
                cv = v.contiguous()[0].flatten(1)
                if save_kv:
                    g.last_k[li] = ck
                    g.last_v[li] = cv
                _copy_prefix(prefix, li, eager_k_buf, eager_v_buf)
                eager_k_buf[slot:stop].copy_(ck)
                eager_v_buf[slot:stop].copy_(cv)
                return self.layers.attend(q, eager_k_buf[:stop], eager_v_buf[:stop])

            views = (
                [tuple(mods[li].unbind(0)) for li in range(nb)]
                if g.nA_loc > 0
                else [tuple(mods[li][:, 0:1].unbind(0)) for li in range(nb)]
            )
            return self.layers.target(g, xv_loc, xa_loc, temb, views, cos_n, sin_n, attn_fn)

        ts_v, ts_a = self.tables.schedule(video_shift, audio_shift, nA > 0, steps=steps)
        # A single denoising step captures the graph shared by both schedules.
        n_eff = 1 if S.warmup else len(ts_v)

        draws = chunk_noise(S, chunk_idx, seed, g, dev, n_eff)
        cur_v, cur_a = next(draws)
        for k in range(n_eff):
            tv0, ta0 = ts_v[k], ts_a[k]
            tv1 = ts_v[k + 1] if k < n_eff - 1 else 1.0
            ta1 = ts_a[k + 1] if k < n_eff - 1 else 1.0
            vel_v, vel_a = run_fwd(cur_v, cur_a, tv0, ta0)
            x0_v = cur_v.float() + (1.0 - tv0) * vel_v
            x0_a = (cur_a.float() + (1.0 - ta0) * vel_a) if g.nA_loc > 0 else cur_a
            if k < n_eff - 1:
                eps_v, eps_a = next(draws)
                cur_v = tv1 * x0_v + (1.0 - tv1) * eps_v
                if nA > 0:
                    cur_a = ta1 * x0_a + (1.0 - ta1) * eps_a
            else:
                cur_v = x0_v
                cur_a = x0_a

        if self.r == 0 and not getattr(g, "reported", False):
            log(
                self.rank,
                f"DiT runtime: fp8={self.layers.runtime.fp8} attention={self.layers.runtime.attention} "
                f"graph={g.graph is not None} split={g.split.s if g.split else 1} (nV={nV}, nA={nA})",
            )
            g.reported = True

        if v2v_kv is None and chunk_idx + 1 == S.max_chunks:
            return cur_v, cur_a, g, None
        commit_ctx = (session, chunk_idx, cur_v, cur_a, run_fwd, slot, stop, g)
        if defer_commit:
            return cur_v, cur_a, g, commit_ctx
        self.commit_chunk(commit_ctx)
        return cur_v, cur_a, g, None

    @torch.no_grad()
    def commit_chunk(self, commit_ctx):
        """Commit clean joint [video, audio] chunk at (t_v=1.0, t_a=1.0) into S.clean_hist."""
        S, chunk_idx, cur_v, cur_a, run_fwd, slot, stop, g = commit_ctx
        nb = len(self.blocks)
        run_fwd(cur_v, cur_a, 1.0, 1.0, save_kv=True)
        if g.kbuf is not None:
            new_k = [g.kbuf[li][slot:stop].clone() for li in range(nb)]
            new_v = [g.vbuf[li][slot:stop].clone() for li in range(nb)]
        else:
            new_k = [t.contiguous() for t in g.last_k]
            new_v = [t.contiguous() for t in g.last_v]
            g.last_k = None
            g.last_v = None
        S.clean_hist.append((chunk_idx, new_k, new_v))
        clean_keep = max(1, int(S.kv_window) - 1)
        while len(S.clean_hist) > clean_keep:
            S.clean_hist.pop(0)
