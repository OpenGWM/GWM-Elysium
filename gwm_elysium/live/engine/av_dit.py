"""Stream coupled audio and video, sharing one model and graph cache across sessions."""

from __future__ import annotations

import gc
import time
from contextlib import ExitStack
from types import SimpleNamespace

import torch
import torch.distributed as dist

from gwm_elysium.core.checkpoint import SGF_STEPS

from .dit_backends import Runtime
from .dit_denoise import ChunkSampler
from .dit_fp8 import make_fp8_mm, quantize_blocks
from .dit_layers import DiTLayers
from .dit_prefill import VideoHistory
from .dit_schedule import ScheduleTables
from .dit_weights import (
    cache_paths,
    load_merged,
    resolve_contract,
)
from .dit_worker import CHUNK_LAT, DT, check_edit, log
from .positions import prompt_positions


class AVOmniDiT:
    def __init__(self, args, sp_group=None, sp_ranks=None):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch._dynamo.config.cache_size_limit = 128
        self.args = args
        self.group = sp_group
        self.rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        self.ranks = list(sp_ranks) if sp_ranks is not None else [self.rank]
        self.sp = len(self.ranks)
        self.r = self.ranks.index(self.rank)
        self.dev = torch.device("cuda", torch.cuda.current_device())

        self.runtime = Runtime.negotiate(args, self.dev, self.group)
        fp8_mm = make_fp8_mm(self.runtime.compile_ops) if self.runtime.fp8 else None
        self.model = self._load(stream_fp8=fp8_mm if self.runtime.low_vram else None)
        self.session = None
        self.rope_mode = self.config.rope_mode if args.rope_mode == "auto" else args.rope_mode
        self.tables = ScheduleTables(
            self.model,
            self.dev,
            self.checkpoint.settings,
            args,
            low_vram=self.runtime.low_vram,
            group=self.group,
            leader=self.ranks[0],
        )
        if self.runtime.fp8 and not self.runtime.low_vram:
            quantize_blocks(self.model.transformer_blocks, self.dev, fp8_mm)
        self.layers = DiTLayers(self.model, args, self.dev, self.rank, self.ranks, self.group, self.runtime)
        self.history = VideoHistory(self.layers, self.tables, self.rope_mode)
        self.sampler = ChunkSampler(self.layers, self.tables, self.rope_mode)
        self.tile_graph = None
        if self.sp >= 2 and args.dist_vae_decode:
            self._init_dist_vae_decoder()

        torch.cuda.empty_cache()

        if self.r == 0:
            log(self.rank, f"Loaded transformer with {self.sp} ranks and {self.rope_mode} RoPE")

    @property
    def info(self):
        props = torch.cuda.get_device_properties(self.dev)
        return {
            "rank": self.rank,
            "attn_backend": self.runtime.attention,
            "fp8_enabled": self.runtime.fp8,
            "low_vram_mode": self.runtime.low_vram,
            "audio_capable": True,
            "valid_video_shifts": self.tables.valid_video_shifts,
            "valid_audio_shifts": self.tables.valid_audio_shifts,
            "total_vram_gib": props.total_memory / 2**30,
            "device_name": props.name,
        }

    def _load(self, stream_fp8):
        self.checkpoint, self.config = resolve_contract(self.args.model_dir, self.args.checkpoint)
        return load_merged(
            self.checkpoint,
            self.config,
            DT,
            self.dev,
            cache=cache_paths(self.args.weights_cache, self.checkpoint, self.config),
            rank=self.rank,
            leader=self.ranks[0],
            group=self.group,
            stream_fp8=stream_fp8,
        )

    def _init_dist_vae_decoder(self) -> None:
        from gwm_elysium.core.ar.vae_fast import GraphDecode, cast_vae, fuse_decoder
        from gwm_elysium.core.loader import load_vae

        t0 = time.time()
        vae = load_vae(self.config.model_path)
        vae.encoder = None
        vae = cast_vae(vae.to(self.dev)).eval().requires_grad_(False)
        if self.runtime.fused:
            vae = fuse_decoder(vae, compile_ops=self.runtime.compile_ops)
        self.dist_vae_dec = vae
        decode = torch.nn.Sequential(vae.post_quant_conv, vae.decoder)
        if self.args.graph and not self.runtime.low_vram:
            self.tile_graph = GraphDecode(decode)
        self.decode_tiles = self.tile_graph or decode
        if self.r == 0:
            log(self.rank, f"VAE tile decoder ready in {time.time() - t0:.1f}s")

    @torch.no_grad()
    def decode_vae_tiles_shard(self, clip: torch.Tensor) -> torch.Tensor:
        """Return a padded tile batch so all workers can participate in the gather."""
        vae = self.dist_vae_dec
        tiles, _, _ = vae.tiles(clip, vae.spatial_compression_ratio)
        shard, counts = self.layers.local(len(tiles))
        local = tiles[shard]
        # When ranks outnumber tiles, use the first tile to infer the output shape.
        with torch.cuda.device(self.dev), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            batch = torch.cat(local) if local else tiles[0].contiguous()
            decoded = self.decode_tiles(batch).to(torch.float16)
        padded = decoded.new_zeros((max(counts), *decoded.shape[1:]))
        if local:
            padded[: len(local)].copy_(decoded)
        return padded

    def _set_global(self, S, g_embeds, img_rows, *, with_media):
        """Use the same prefill and rotary positions for initial and edited conditions."""
        m, dev = self.model, self.dev
        g_qwen = m.context_embedder(g_embeds.to(dev)[None].to(m.context_embedder.weight.dtype))
        g_qwen, g_ref_kv = self.layers.refine(g_qwen, None)
        S.ref_g = g_ref_kv
        parts = [g_qwen.to(DT)]
        if img_rows is not None and img_rows.shape[0] > 0:
            with torch.autocast("cuda", enabled=False):
                img = m.proj_in(img_rows.to(dev)[None].to(m.proj_in.weight.dtype))
            parts.append(img.to(DT))
        X = torch.cat(parts, dim=1)
        nG = X.shape[1]
        n_text = g_embeds.shape[0]

        tabs, index_full = self.tables.conditioning(S.g_tags, n_text, with_media=with_media)
        cos, sin = m.rope(S.g_pos)
        sl, L = self.layers.local(nG)
        h = X[:, sl]
        index = index_full[sl]
        S.g_k, S.g_v = [], []

        def keys(li, kr, v, kraw):
            S.g_k.append(kraw)
            S.g_v.append(v)
            return kr, v

        for li in range(len(self.layers.blocks)):
            h = self.layers.block(li, h, tabs[li], index, cos, sin, L, keys)
        S.g_k_native = [
            self.layers.rope(k.view(1, -1, self.layers.h, self.layers.d), cos, sin)[0].flatten(1) for k in S.g_k
        ]
        S._g_rot_dt = None
        S._g_rot_k = None
        S.cos_dim = cos.shape[1]

    @torch.no_grad()
    def end_session(self, epoch=0):
        if epoch and epoch != getattr(self.session, "epoch", 0):
            return
        if self.session is not None:
            self.reset_history()
            self.session = None

    def close(self):
        """Drop captures only at worker shutdown, keeping them reusable between sessions."""
        with ExitStack() as cleanup:
            if self.tile_graph is not None:
                cleanup.callback(self.tile_graph.clear)
            cleanup.callback(self.sampler.cache.clear)
            self.end_session()

    @torch.no_grad()
    def start_session(self, meta: dict, g_embeds: torch.Tensor, img_rows: torch.Tensor | None = None):
        """Prefill global Qwen + optional 0-4 static reference images (once per session)."""
        if self.session is not None:
            self.end_session()
            gc.collect()
            torch.cuda.empty_cache()
        dev = self.dev
        S = SimpleNamespace(**meta)
        S.g_pos = S.g_pos.to(dev)
        S.g_tags = S.g_tags.to(dev).clamp_min(0)
        # Source and target share one spatial grid and the same within-chunk clock.
        S.chunk_t0 = S.chunk_t0.to(dev).repeat_interleave(len(S.frame_grid))
        S.chunk_grid = S.frame_grid.to(dev).repeat(CHUNK_LAT, 1)

        self._set_global(S, g_embeds, img_rows, with_media=True)
        S.v2v_hist = []
        S.clean_hist = []
        self.session = S
        self.history.start(S.kv_window)
        # The stereo soundtrack alternates between 56 and 58 rows.
        for rows in (58, 56) if S.audio_enabled else (0,):
            self.sampler.prepare(S, rows)
        torch.cuda.synchronize(dev)

    @torch.no_grad()
    def reset_history(self):
        """Clear temporal KV history cleanly (used for horizon rollover under native_absolute RoPE)."""
        if self.session is None:
            return
        self.history.release(self.session.v2v_hist)
        self.session.clean_hist.clear()
        self.session.v2v_hist.clear()
        self.session._g_rot_dt = None
        self.session._g_rot_k = None
        torch.cuda.synchronize(self.dev)

    @torch.no_grad()
    def update_global(
        self,
        g_embeds: torch.Tensor,
        g_tags: torch.Tensor,
        img_rows: torch.Tensor | None = None,
        img_pos: torch.Tensor | None = None,
        clear_hist: bool = False,
    ):
        """Hot-swap global prompt + 0-4 reference image K/V in-place (zero CUDA Graph recapture)."""
        S, dev = self.session, self.dev
        if S is None:
            raise RuntimeError("Start a session before editing its prompt")
        t0 = time.perf_counter()
        check_edit(None, len(g_embeds), S.g_text_slot)
        S = SimpleNamespace(**vars(S))
        S.g_pos, S.g_tags = prompt_positions(g_tags.to(dev).clamp_min(0), img_pos)
        self._set_global(S, g_embeds, img_rows, with_media=img_rows is not None)
        torch.cuda.synchronize(dev)
        self.session = S
        if clear_hist:
            self.reset_history()
        if self.r == 0:
            log(self.rank, f"Updated prompt in {(time.perf_counter() - t0) * 1000:.1f} ms")

    def process_chunk(
        self, chunk, seed, video_shift, audio_shift, text, tags, source, *, steps=SGF_STEPS, defer_commit=False
    ):
        """Condition and sample one chunk, optionally overlapping the commit with host decoding."""
        kv = self.history.prefill(self.session, chunk, text, tags, source) if source is not None else None
        return self.sampler.target_chunk(
            self.session, chunk, seed, video_shift, audio_shift, v2v_kv=kv, steps=steps, defer_commit=defer_commit
        )
