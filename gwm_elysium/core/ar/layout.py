"""Pack one conditioning prefix and one copy of each target for four-step SGF."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import accumulate, groupby, pairwise

import torch

from gwm_elysium.pipeline.constants import MINIMAX_H3_AUDIO_CHANNELS
from gwm_elysium.pipeline.minimax_h3_packing import (
    MiniMaxH3PackedSequence,
    temporal_position_grid,
)

from ..tasks import TASKS, TaskSpec
from .layout_types import OmniARLayout, ReferenceBlock
from .visibility import qwen_groups

AUDIO_AR_LAYOUT_VERSION = 1


def audio_chunk_bounds(num_chunks: int, chunk_latent_frames: int) -> tuple[int, ...]:
    """Native audio latents whose rotary times fall within each video chunk."""
    times = temporal_position_grid(num_chunks * chunk_latent_frames + 1, 0.0)
    return tuple(math.ceil(float(t) - 1e-6) for t in times[::chunk_latent_frames])


def _geometry(shape, patch, name):
    shape, patch = tuple(shape), tuple(patch)
    if len(shape) != 3 or len(patch) != 3:
        raise ValueError(f"{name}: latent_shape and patch_size must have three axes")
    if any(not isinstance(x, int) or x <= 0 for x in shape + patch):
        raise ValueError(f"{name}: geometry must contain positive integers")
    if patch[0] != 1:
        raise ValueError("The AR transformer requires temporal patch_size=1")
    if any(s % p for s, p in zip(shape, patch, strict=True)):
        raise ValueError(f"{name}: latent geometry {shape} is not divisible by patch {patch}")
    return shape, patch, (shape[1] // patch[1]) * (shape[2] // patch[2])


def _validate_reference_kinds(task: TaskSpec, blocks):
    """Check reference order against the same task definition used for media binding."""
    kinds = [block.kind for block in blocks]
    expected = []
    if task.source_video:
        expected.append("source_video")
    if task.motion_control:
        expected.extend(role for role in ("control_video", "source_image") if role in kinds)
    elif task.first_frame:
        expected.append("source_image")
    if task.multi_reference:
        expected.extend(["reference_image"] * max(1, kinds.count("reference_image")))
    if kinds != expected:
        raise ValueError(f"{task.task_id}: expected reference order {expected}, got {kinds}")


def build_omni_ar_layout(
    base_layout: MiniMaxH3PackedSequence,
    num_latent_frames: int,
    chunk_latent_frames: int,
    window_chunks: int,
    task_id: str,
    *,
    target_latent_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int] = (1, 2, 2),
    reference_blocks: tuple[ReferenceBlock, ...] = (),
    qwen_chunk_ids: tuple[int, ...] = (),
    qwen_event_ids: tuple[int, ...] = (),
    event_of_chunk: tuple[int, ...] = (),
) -> OmniARLayout:
    """Use the same target coordinates for denoising and cached history.

    Text events (``qwen_event_ids`` / ``event_of_chunk``) take interleaved time positions: the media clock
    starts after the G non-event Qwen rows and event k's rows sit just before its first chunk,
    ``t(start_k) - len_k + arange(len_k)``, so nothing a chunk reads depends on a later event.
    """
    task = TASKS.get(task_id)
    if task is None:
        raise ValueError(f"Unknown task_id: {task_id}")
    if any(type(n) is not int or n < 1 for n in (window_chunks, chunk_latent_frames)):
        raise ValueError("Chunk and window sizes must be positive integers")
    shape, patch, rows_per_frame = _geometry(target_latent_shape, patch_size, "target")
    if shape[0] != num_latent_frames or num_latent_frames % chunk_latent_frames:
        raise ValueError("Target geometry must span complete chunks")
    num_chunks = num_latent_frames // chunk_latent_frames
    num_audio_rows = base_layout.audio_indices.numel()
    if num_audio_rows % MINIMAX_H3_AUDIO_CHANNELS or bool(num_audio_rows) != task.audio:
        raise ValueError(f"{task_id}: native AR audio rows must hold only the task's stereo target")
    blocks = tuple(reference_blocks)
    _validate_reference_kinds(task, blocks)
    text_rows, ref_rows = base_layout.text_indices.numel(), base_layout.num_condition_video_rows
    target_rows = num_latent_frames * rows_per_frame
    prefix_rows = text_rows + ref_rows
    device = base_layout.position_ids.device
    expected_text = torch.arange(text_rows, device=device)
    target_start = prefix_rows + num_audio_rows
    native_length = target_start + target_rows
    expected_video = torch.cat(
        (torch.arange(text_rows, prefix_rows, device=device), torch.arange(target_start, native_length, device=device))
    )
    if (
        base_layout.sequence_length != native_length
        or base_layout.position_ids.shape != (native_length, 3)
        or base_layout.token_tags.shape != (native_length,)
        or not torch.equal(base_layout.text_indices.to(device), expected_text)
        or not torch.equal(base_layout.video_indices.to(device), expected_video)
        or not torch.equal(base_layout.audio_indices.to(device), torch.arange(prefix_rows, target_start, device=device))
    ):
        raise ValueError("Native Omni layout requires contiguous Qwen, references, target audio and target video")
    enriched = []
    packed_cursor = text_rows
    qwen_chunks = tuple(qwen_chunk_ids) if qwen_chunk_ids else (-1,) * text_rows
    if len(qwen_chunks) != text_rows or any(type(i) is not int or i < -1 or i >= num_chunks for i in qwen_chunks):
        raise ValueError("qwen_chunk_ids must contain one valid global (-1) or temporal chunk id per Qwen row")
    if any(i >= 0 for i in qwen_chunks) and not any(b.kind.endswith("video") for b in blocks):
        raise ValueError("Temporal Qwen rows require source/control video references")
    qwen_events, chunk_events = _validate_text_events(
        qwen_event_ids, event_of_chunk, qwen_chunks, num_chunks, task.text_events
    )
    groups = qwen_groups(qwen_chunks, qwen_events)
    for block in blocks:
        ref_shape, ref_patch, ref_rpf = _geometry(block.latent_shape, block.patch_size, block.kind)
        is_video = block.kind.endswith("video")
        if ref_patch != patch:
            raise ValueError("All references use the same model patch size as the target")
        if is_video and ref_shape != shape:
            raise ValueError(f"Expected aligned {block.kind} geometry {shape}, got {ref_shape}")
        if not is_video and ref_shape[0] != 1:
            raise ValueError("An image reference must have one latent frame")
        count = ref_shape[0] * ref_rpf
        packed = slice(packed_cursor, packed_cursor + count)
        chunks = (
            tuple(
                slice(
                    packed.start + i * chunk_latent_frames * ref_rpf,
                    packed.start + (i + 1) * chunk_latent_frames * ref_rpf,
                )
                for i in range(num_chunks)
            )
            if is_video
            else ()
        )
        enriched.append(replace(block, packed_slice=packed, chunk_slices=chunks))
        packed_cursor = packed.stop
    if packed_cursor != prefix_rows:
        raise ValueError("Reference geometry differs from the packed prefix")
    chunk_rows = chunk_latent_frames * rows_per_frame
    bounds = audio_chunk_bounds(num_chunks, chunk_latent_frames) if num_audio_rows else (0,) * (num_chunks + 1)
    audio_latents = num_audio_rows // MINIMAX_H3_AUDIO_CHANNELS
    if bounds[-1] > audio_latents:
        raise ValueError(f"The AR chunks span {bounds[-1]} audio latents, only {audio_latents} are available")
    audio_chunks = []
    for start, stop in pairwise(bounds):
        if num_audio_rows and start == stop:
            raise ValueError("Every AR chunk must span at least one audio latent")
        channel = torch.arange(start, stop, device=device)
        audio_chunks.append(torch.cat(tuple(channel + c * audio_latents for c in range(MINIMAX_H3_AUDIO_CHANNELS))))
    offsets = tuple(accumulate((chunk_rows + a.numel() for a in audio_chunks), initial=0))
    # The backbone computes K/V for a finished chunk at the same positions used
    # during denoising. Its history therefore needs no second copy of the rows.
    native_indices = [torch.arange(prefix_rows, device=device)]
    for index, audio in enumerate(audio_chunks):
        start = target_start + index * chunk_rows
        native_indices.append(torch.arange(start, start + chunk_rows, device=device))
        if num_audio_rows:
            native_indices.append(audio + prefix_rows)
    native = torch.cat(native_indices)
    positions = base_layout.position_ids[native]
    if any(event >= 0 for event in qwen_events):
        _interleave_event_positions(positions, groups, chunk_events, text_rows, prefix_rows, offsets)
    return OmniARLayout(
        position_ids=positions,
        token_tags=base_layout.token_tags[native],
        prefix_rows=prefix_rows,
        num_condition_video_rows=ref_rows,
        num_latent_frames=num_latent_frames,
        chunk_latent_frames=chunk_latent_frames,
        num_chunks=num_chunks,
        window_chunks=window_chunks,
        video_chunk_rows=chunk_rows,
        reference_blocks=tuple(enriched),
        qwen_chunk_ids=qwen_chunks,
        qwen_event_ids=qwen_events,
        event_of_chunk=chunk_events,
        qwen_query_groups=groups,
        audio_chunk_bounds=bounds,
        audio_rows=torch.cat(audio_chunks),
        audio_latents=audio_latents,
        chunk_row_offsets=offsets,
    )


def _validate_text_events(qwen_event_ids, event_of_chunk, qwen_chunks, num_chunks, task_has_events):
    """Normalize event provenance; events are the Qwen tail in id order, chunk segments start with -1."""
    text_rows = len(qwen_chunks)
    events = tuple(qwen_event_ids) if qwen_event_ids else (-1,) * text_rows
    chunks = tuple(event_of_chunk) if event_of_chunk else (-1,) * num_chunks
    if len(events) != text_rows or any(type(e) is not int or e < -1 for e in events):
        raise ValueError("qwen_event_ids must contain one -1 or event id per Qwen row")
    if len(chunks) != num_chunks or any(type(e) is not int or e < -1 for e in chunks):
        raise ValueError("event_of_chunk must contain one -1 or event id per chunk")
    count = max(events, default=-1) + 1
    if not count:
        if any(e >= 0 for e in chunks):
            raise ValueError("event_of_chunk names events without Qwen rows")
        return events, chunks
    if not task_has_events:
        raise ValueError("Text events require a *_events video task")
    first = next(i for i, event in enumerate(events) if event >= 0)
    if [event for event, _ in groupby(events[first:])] != list(range(count)):
        raise ValueError("Event rows must form the Qwen tail, ordered by event id, with every id present")
    if any(qwen_chunks[i] != -1 for i in range(first, text_rows)):
        raise ValueError("Event rows cannot carry a temporal chunk id")
    expected = [-1] + list(range(count))
    runs = [event for event, _ in groupby(chunks)]
    if runs != expected:
        raise ValueError(f"event_of_chunk must run -1, 0, 1, ... with every event once; got runs {runs}")
    return events, chunks


def _interleave_event_positions(positions, qwen_groups, event_of_chunk, text_rows, prefix_rows, offsets):
    """Media clock from G (not T); event k at ``t(start_k) - len_k + arange(len_k)`` on the time axis."""
    first = next(start for start, _, _, event in qwen_groups if event >= 0)
    positions[text_rows:, 0] -= text_rows - first
    for start, stop, _, event in qwen_groups:
        if event < 0:
            continue
        # Each chunk begins with its video rows.
        begin = positions[prefix_rows + offsets[event_of_chunk.index(event)], 0]
        positions[start:stop, 0] = (
            begin - (stop - start) + torch.arange(stop - start, dtype=positions.dtype, device=positions.device)
        )
        positions[start:stop, 1:] = 0
