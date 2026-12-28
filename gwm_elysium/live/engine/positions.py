"""Rotary positions shared by live sessions, graph warmup and prompt edits."""

import torch

from .dit_worker import CHUNK_LAT, DT_CHUNK


def image_positions(grids, target_t0):
    """Each reference sits one slot before its successor on the target clock."""
    if not grids:
        return None
    positions = []
    for index, grid in enumerate(grids):
        time_col = torch.full((len(grid), 1), target_t0 - len(grids) + index, dtype=torch.float64)
        positions.append(torch.cat((time_col, grid), dim=1))
    return torch.cat(positions)


def prompt_positions(tags, images):
    positions = torch.zeros((len(tags), 3), dtype=torch.float64, device=tags.device)
    positions[:, 0] = torch.arange(len(tags), dtype=torch.float64, device=tags.device)
    if images is not None:
        positions = torch.cat((positions, images.to(positions)))
        tags = torch.cat((tags, tags.new_zeros(len(images))))
    return positions, tags


def session_metadata(session, spatial_ratio, tags, ref_grids=(), *, warmup=False, sliding=False):
    """Reserve non-overlapping slots for text, per-chunk Qwen, source, references and target."""
    from gwm_elysium.pipeline.minimax_h3_packing import frame_position_grid, temporal_position_grid

    height, width = session.height, session.width
    lat_h, lat_w = height // spatial_ratio, width // spatial_ratio
    frame_grid, width_grid = frame_position_grid(lat_h, lat_w, 2, 2)
    patches = (width // 32) * (height // 32)
    # Sliding positions reuse the original nine-slot layout regardless of reset cadence.
    horizon = 9 if sliding else session.refresh_chunks
    if warmup:
        # Reserve room for longer prompts and refreshes before capturing graphs.
        text_slot = 4096
        qwen_slot = max(512, ((patches + 96 + 63) // 64) * 64)
        slots = max(session.kv_window, horizon + 2, 16)
    else:
        text_slot = max(4096, ((len(tags) + 255) // 256) * 256)
        qwen_slot = max(256, ((patches + 48 + 63) // 64) * 64)
        slots = max(session.kv_window, horizon)
    source_t0 = float(text_slot + slots * qwen_slot)
    target_t0 = source_t0 + slots * DT_CHUNK + 4.0
    if getattr(session, "first_frame", None) is not None:
        # An image-only prefix has no temporal Qwen or source slots.
        target_t0 = float(len(tags) + len(ref_grids))
    positions, tags = prompt_positions(tags.cpu(), image_positions(ref_grids, target_t0))
    return {
        "epoch": getattr(session, "epoch", 0),
        "warmup": warmup,
        "lat_h": lat_h,
        "lat_w": lat_w,
        "chunk_rows": CHUNK_LAT * len(frame_grid),
        "frame_grid": frame_grid.cpu(),
        "w_left": float(width_grid[0]),
        "w_right": float(width_grid[-1]),
        "chunk_t0": temporal_position_grid(CHUNK_LAT, 0.0).cpu(),
        "g_pos": positions,
        "g_tags": tags,
        "g_text_slot": text_slot,
        "v2v_qwen_slot": qwen_slot,
        "src_video_t0": source_t0,
        "target_t0": target_t0,
        "audio_enabled": warmup or session.audio_enabled,
        "kv_window": session.kv_window,
    }
