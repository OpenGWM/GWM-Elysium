"""Ordered Gloo control messages and NCCL payloads between the host and DiT workers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from gwm_elysium.core.ar.temporal_geometry import H3_LATENT_FRAMES_PER_CODEC_CHUNK

from .audio_stream import AUDIO_LATENTS_PER_SECOND, CHUNK_PIXEL_FRAMES, VIDEO_FPS

if TYPE_CHECKING:
    from .av_dit import AVOmniDiT

DT = torch.bfloat16
CHUNK_LAT = H3_LATENT_FRAMES_PER_CODEC_CHUNK
DT_CHUNK = CHUNK_PIXEL_FRAMES / VIDEO_FPS * AUDIO_LATENTS_PER_SECOND

# Multi-GPU Gloo command opcodes (single-threaded ordered producer from Host)
CMD_START = 1
CMD_STEP = 2
CMD_UPDATE_GLOBAL = 3
CMD_RESET_HIST = 4
CMD_END_SESSION = 5
CMD_VAE_DECODE_TILES = 6
CMD_PEAK_VRAM = 7
CMD_PING = 98
CMD_SHUTDOWN = 99


def log(rank: int, *args) -> None:
    print(f"[av-dit r{rank} " + time.strftime("%H:%M:%S") + "]", *args, flush=True)


def all_ranks(enabled, device, group):
    """A feature is usable only if every member of the group supports it."""
    if group is None:
        return bool(enabled)
    flag = torch.tensor([int(enabled)], dtype=torch.int64, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


class RecoverableEditError(ValueError):
    """A rejected edit leaves the current prompt and history untouched."""


def check_edit(group, n_text, slot=None):
    """Agree on capacity before any rank enters a tensor collective."""
    if group is not None:
        # The host contributes None. A worker without an active session contributes zero.
        slots = [None] * dist.get_world_size(group)
        dist.all_gather_object(slots, slot, group=group)
        limits = set(slots) - {None}
        if len(limits) != 1 or 0 in limits:
            raise RuntimeError(f"Inconsistent active prompt capacity across workers: {slots}")
        slot = limits.pop()
    if n_text > slot:
        raise RecoverableEditError(
            f"Prompt has {n_text} tokens, exceeding this session's {slot} slots. Shorten it or restart the session."
        )


def shard_lengths(rows: int, ranks: int) -> list[int]:
    """Tile batches may leave some ranks empty."""
    count, extra = divmod(rows, ranks)
    return [count + (idx < extra) for idx in range(ranks)]


def sp_slice_counts(total_rows: int, nV: int, sp: int) -> tuple[list[int], list[int]]:
    L = shard_lengths(total_rows, sp)
    v_counts, a_counts = [], []
    off = 0
    for ln in L:
        s0, s1 = off, off + ln
        v_counts.append(max(0, min(s1, nV) - min(s0, nV)))
        a_counts.append(max(0, max(s1, nV) - max(s0, nV)))
        off = s1
    return v_counts, a_counts


@torch.no_grad()
def dit_worker_loop(dit: AVOmniDiT, host_rank: int, cmd_group, io_group=None):
    """Receive tensors and return shards in exactly the order issued by the host."""
    dev = dit.dev

    def receive(shape, dtype):
        buf = torch.empty(shape, dtype=dtype, device=dev)
        dist.broadcast(buf, src=host_rank, group=io_group)
        return buf

    def gather(rows, counts):
        # A rank may contain only video rows or only audio rows.
        buf = rows.new_zeros(max(counts), rows.shape[1])
        buf[: len(rows)].copy_(rows)
        dist.gather(buf, dst=host_rank, group=io_group)

    dist.gather_object(dit.info, dst=host_rank, group=cmd_group)
    cmd = torch.zeros(12, dtype=torch.int64)
    ready = torch.ones(1, dtype=torch.uint8)
    while True:
        dist.broadcast(cmd, src=host_rank, group=cmd_group)
        op = int(cmd[0].item())
        if op == CMD_SHUTDOWN:
            break
        if op == CMD_PING:
            continue
        if op == CMD_RESET_HIST:
            dit.reset_history()
            continue
        if op == CMD_END_SESSION:
            dit.end_session(epoch=int(cmd[1]))
            dist.barrier(group=cmd_group)
            continue
        if op == CMD_PEAK_VRAM:
            stats = torch.tensor(
                [
                    float(torch.cuda.max_memory_allocated(dev)) / 2**30,
                    float(torch.cuda.max_memory_reserved(dev)) / 2**30,
                ],
                dtype=torch.float32,
                device=dev,
            )
            dist.gather(stats, dst=host_rank, group=io_group)
            if int(cmd[1].item()) == 1:
                torch.cuda.reset_peak_memory_stats(dev)
            continue

        if op == CMD_VAE_DECODE_TILES:
            z = receive((1, 24, *cmd[1:4].tolist()), torch.float16)
            dist.gather(dit.decode_vae_tiles_shard(z), dst=host_rank, group=io_group)
            continue
        if op == CMD_START:
            n_text, n_images = cmd[1:3].tolist()
            meta: list = [None]
            dist.broadcast_object_list(meta, src=host_rank, group=cmd_group)
            text = receive((n_text, 5120), DT)
            images = receive((n_images, 96), torch.float32) if n_images else None
            dit.start_session(meta[0], text, images)
            dist.barrier(group=cmd_group)
            continue
        if op == CMD_UPDATE_GLOBAL:
            n_text, n_images, clear = cmd[1:4].tolist()
            try:
                check_edit(cmd_group, n_text, getattr(dit.session, "g_text_slot", 0))
            except RecoverableEditError:
                continue
            text = receive((n_text, 5120), DT)
            tags = receive((n_text,), torch.long)
            images = receive((n_images, 96), torch.float32) if n_images else None
            positions = receive((n_images, 3), torch.float64) if n_images else None
            dit.update_global(text, tags, img_rows=images, img_pos=positions, clear_hist=bool(clear))
            dist.barrier(group=cmd_group)
            continue
        if op == CMD_STEP:
            chunk, seed, video_index, audio_index, n_text, n_source, steps = cmd[1:8].tolist()
            text = receive((n_text, 5120), DT) if n_source else None
            tags = receive((n_text,), torch.long) if n_source else None
            source = receive((n_source, 96), torch.float32) if n_source else None
            video, audio, layout, commit = dit.process_chunk(
                chunk,
                seed,
                dit.tables.valid_video_shifts[video_index],
                dit.tables.valid_audio_shifts[audio_index],
                text,
                tags,
                source,
                steps=steps,
                defer_commit=True,
            )
            video_counts, audio_counts = sp_slice_counts(layout.R, layout.nV, dit.sp)
            if dit.r == 0:
                # Signal completed GPU work, not just the launch of the final denoising step.
                torch.cuda.current_stream(dev).synchronize()
                dist.send(ready, dst=host_rank, group=cmd_group)
            gather(video, video_counts)
            if layout.nA:
                gather(audio, audio_counts)
            # Overlap the clean KV commit with decoding on the host.
            if commit is not None:
                dit.sampler.commit_chunk(commit)
