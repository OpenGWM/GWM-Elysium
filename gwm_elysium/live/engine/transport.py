"""Local execution and ordered distributed collectives for live inference."""

import threading
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist

from gwm_elysium.core.checkpoint import SGF_STEPS

from .audio_stream import audio_chunk_span
from .dit_worker import (
    CMD_END_SESSION,
    CMD_PEAK_VRAM,
    CMD_PING,
    CMD_RESET_HIST,
    CMD_SHUTDOWN,
    CMD_START,
    CMD_STEP,
    CMD_UPDATE_GLOBAL,
    CMD_VAE_DECODE_TILES,
    DT,
    RecoverableEditError,
    check_edit,
    shard_lengths,
    sp_slice_counts,
)


class DiTTransport:
    """Send each request to a local transformer or its group of workers."""

    def __init__(self, host, cmd_group, io_group):
        self.dev, self.ddev = host.dev, host.ddev
        self.sp = host.sp
        self.video_shifts = host.valid_video_shifts
        self.audio_shifts = host.valid_audio_shifts
        self.local_dit = host.local_dit
        self.gpu_lock = host.gpu_lock
        self.vae_dec, self.vae_dec_lock = host.vae_dec, host.vae_dec_lock
        self.cmd_group, self.io_group = cmd_group, io_group
        self.dit_ranks = host.dit_ranks
        self.ready = torch.empty(1, dtype=torch.uint8)
        self.dit_lock = threading.Lock()
        self.last_cmd_t = time.time()
        self._finished = threading.Event()
        self.keepalive = None
        self.healthy = True

    def start_keepalive(self, shutdown_group=None) -> None:
        if self.local_dit is not None or self.cmd_group is None:
            return

        def ping_workers():
            while not self._finished.wait(20.0):
                if shutdown_group is not None:
                    dist.broadcast(torch.zeros(1, dtype=torch.int64), src=0, group=shutdown_group)
                if self.healthy and time.time() - self.last_cmd_t > 25.0 and self.dit_lock.acquire(blocking=False):
                    try:
                        self._bcast_cmd(CMD_PING)
                    finally:
                        self.dit_lock.release()

        self.keepalive = threading.Thread(target=ping_workers, daemon=True)
        self.keepalive.start()

    def _bcast_cmd(self, *vals: int) -> None:
        if not self.healthy:
            raise RuntimeError("A previous GPU collective failed. Restart the live server.")
        self.last_cmd_t = time.time()
        cmd = torch.zeros(12, dtype=torch.int64)
        for i, v in enumerate(vals):
            cmd[i] = int(v)
        dist.broadcast(cmd, src=0, group=self.cmd_group)

    @contextmanager
    def command(self, *values):
        """A partially transmitted request leaves workers waiting for the remaining tensors."""
        with self.dit_lock:
            try:
                self._bcast_cmd(*values)
                yield
            except RecoverableEditError:
                # All ranks rejected the edit before entering the payload transfer.
                raise
            except Exception:
                self.healthy = False
                raise

    def shutdown_workers(self):
        self._finished.set()
        if self.keepalive is not None:
            self.keepalive.join()
        if self.cmd_group is not None:
            with self.dit_lock:
                self._bcast_cmd(CMD_SHUTDOWN)

    def _gather_rows(self, counts, channels):
        rows = [torch.empty((max(counts), channels), device=self.dev, dtype=torch.float32) for _ in range(1 + self.sp)]
        dist.gather(rows[0], gather_list=rows, dst=0, group=self.io_group)
        return torch.cat([part[:n] for part, n in zip(rows[1:], counts, strict=True) if n])

    @torch.no_grad()
    def start(self, meta: dict, g_emb: torch.Tensor, img_rows: torch.Tensor | None) -> None:
        self.chunk_rows = meta["chunk_rows"]
        if self.local_dit is not None:
            with self.gpu_lock:
                self.local_dit.start_session(meta, g_emb, img_rows)
            return
        n_images = len(img_rows) if img_rows is not None else 0
        with self.command(CMD_START, len(g_emb), n_images):
            dist.broadcast_object_list([meta], src=0, group=self.cmd_group)
            dist.broadcast(g_emb.to(self.dev, dtype=DT).contiguous(), src=0, group=self.io_group)
            if img_rows is not None and n_images:
                dist.broadcast(img_rows.to(self.dev, dtype=torch.float32).contiguous(), src=0, group=self.io_group)
            dist.barrier(group=self.cmd_group)

    @torch.no_grad()
    def end_session(self, epoch=0) -> None:
        if self.local_dit is not None:
            with self.gpu_lock:
                self.local_dit.end_session(epoch=epoch)
            return
        if self.healthy:
            with self.command(CMD_END_SESSION, epoch):
                dist.barrier(group=self.cmd_group)

    @torch.no_grad()
    def collect_peak_vram(self, reset: bool = False) -> tuple[list[float], list[float]]:
        # The host owns both the source and decode GPUs on two nodes.
        devices = list(dict.fromkeys((self.dev, self.ddev)))
        allocs = [round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) for dev in devices]
        resvs = [round(torch.cuda.max_memory_reserved(dev) / 2**30, 2) for dev in devices]
        if reset:
            for dev in devices:
                torch.cuda.reset_peak_memory_stats(dev)
        if self.local_dit is not None:
            return allocs, resvs
        with self.command(CMD_PEAK_VRAM, int(reset)):
            glist = [torch.zeros(2, dtype=torch.float32, device=self.dev) for _ in range(1 + self.sp)]
            dist.gather(glist[0], gather_list=glist, dst=0, group=self.io_group)
            torch.cuda.current_stream(self.dev).synchronize()
        for alloc, reserved in torch.stack(glist[1:]).tolist():
            allocs.append(round(alloc, 2))
            resvs.append(round(reserved, 2))
        return allocs, resvs

    @torch.no_grad()
    def update_global(
        self,
        g_emb: torch.Tensor,
        g_tags: torch.Tensor,
        img_rows: torch.Tensor | None,
        img_pos: torch.Tensor | None,
        clear_hist: bool = False,
    ) -> None:
        if self.local_dit is not None:
            with self.gpu_lock:
                self.local_dit.update_global(g_emb, g_tags, img_rows=img_rows, img_pos=img_pos, clear_hist=clear_hist)
            return
        n_images = len(img_rows) if img_rows is not None and img_pos is not None else 0
        with self.command(CMD_UPDATE_GLOBAL, len(g_emb), n_images, int(clear_hist)):
            check_edit(self.cmd_group, len(g_emb))
            dist.broadcast(g_emb.to(self.dev, dtype=DT).contiguous(), src=0, group=self.io_group)
            dist.broadcast(g_tags.to(self.dev, dtype=torch.long).contiguous(), src=0, group=self.io_group)
            if img_rows is not None and img_pos is not None and n_images:
                dist.broadcast(img_rows.to(self.dev, dtype=torch.float32).contiguous(), src=0, group=self.io_group)
                dist.broadcast(img_pos.to(self.dev, dtype=torch.float64).contiguous(), src=0, group=self.io_group)
            dist.barrier(group=self.cmd_group)

    @torch.no_grad()
    def reset_hist(self) -> None:
        if self.local_dit is not None:
            with self.gpu_lock:
                self.local_dit.reset_history()
            return
        with self.dit_lock:
            self._bcast_cmd(CMD_RESET_HIST)

    @torch.no_grad()
    def step(
        self,
        chunk_idx: int,
        seed: int,
        video_shift: float,
        audio_shift: float,
        t_emb: torch.Tensor | None = None,
        t_tags: torch.Tensor | None = None,
        src_rows: torch.Tensor | None = None,
        *,
        audio_enabled: bool,
        steps: int = SGF_STEPS,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.local_dit is not None:
            with self.gpu_lock:
                cur_v, cur_a, _, _ = self.local_dit.process_chunk(
                    chunk_idx, seed, video_shift, audio_shift, t_emb, t_tags, src_rows, steps=steps
                )
                torch.cuda.current_stream(self.dev).synchronize()
            return cur_v.contiguous(), cur_a.contiguous() if audio_enabled else None

        with self.command(
            CMD_STEP,
            chunk_idx,
            seed,
            self.video_shifts.index(video_shift),
            self.audio_shifts.index(audio_shift),
            len(t_emb) if t_emb is not None else 0,
            len(src_rows) if src_rows is not None else 0,
            steps,
        ):
            if src_rows is not None and t_emb is not None and t_tags is not None:
                dist.broadcast(t_emb.to(self.dev, dtype=DT).contiguous(), src=0, group=self.io_group)
                dist.broadcast(t_tags.to(self.dev, dtype=torch.long).contiguous(), src=0, group=self.io_group)
                dist.broadcast(src_rows.to(self.dev, dtype=torch.float32).contiguous(), src=0, group=self.io_group)

            nV = self.chunk_rows
            start, stop = audio_chunk_span(chunk_idx)
            nA = 2 * (stop - start) if audio_enabled else 0
            v_counts, a_counts = sp_slice_counts(nV + nA, nV, self.sp)

            # Wait on Gloo so an early NCCL gather cannot starve the next source encode.
            dist.recv(self.ready, src=self.dit_ranks[0], group=self.cmd_group)
            vid_rows = self._gather_rows(v_counts, 96)
            aud_rows = self._gather_rows(a_counts, 32) if nA else None
            torch.cuda.current_stream(self.dev).synchronize()
        return vid_rows, aud_rows

    @torch.no_grad()
    def vae_decode_clip(self, z_clip: torch.Tensor) -> torch.Tensor:
        """Decode spatial tiles across workers in the same order as the DiT commands."""
        vae = self.vae_dec
        t_lat, lh, lw = z_clip.shape[2:]
        ratio = vae.spatial_compression_ratio
        tiles, yo, xo = vae.tiles(z_clip, ratio)
        tile_h, tile_w = (size * ratio for size in tiles[0].shape[-2:])
        counts = shard_lengths(len(tiles), self.sp)
        max_t = max(counts)
        # Before temporal overlap blending the ViT expands every token by its patch size.
        t_px = t_lat * vae.temporal_compression_ratio

        z_fp16 = z_clip.to(device=self.dev, dtype=torch.float16).contiguous()
        with self.command(CMD_VAE_DECODE_TILES, t_lat, lh, lw):
            dist.broadcast(z_fp16, src=0, group=self.io_group)
            glist = [
                torch.empty((max_t, 3, t_px, tile_h, tile_w), dtype=torch.float16, device=self.dev)
                for _ in range(1 + self.sp)
            ]
            dist.gather(glist[0], gather_list=glist, dst=0, group=self.io_group)
            torch.cuda.current_stream(self.dev).synchronize()

        parts = [batch[i : i + 1] for batch, count in zip(glist[1:], counts, strict=True) for i in range(count)]
        # Stitch FP16 tiles before temporal blending and conversion to uint8.
        with torch.cuda.device(self.dev), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            return vae.stitch_tiles(parts, yo, xo)

    @torch.no_grad()
    def vae_decode_window(self, z_win: torch.Tensor) -> torch.Tensor:
        """Dispatch one decode window to the tile workers."""
        with (
            self.vae_dec_lock,
            torch.cuda.device(self.dev),
            torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
        ):
            return self.vae_dec.decode(z_win.to(self.dev), decode_clip=self.vae_decode_clip)
