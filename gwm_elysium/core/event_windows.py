"""Allocate an inference frame budget over a sequence of aligned clips."""

import math

from .ar.temporal_geometry import (
    covered_chunks,
    min_video_frames_for_chunk,
    plan_text_event_segments,
)


def _available_frames(sample, metadata):
    """Only the interval common to a clip and its conditioning videos is usable."""
    tracks = [sample[key] for key in ("event_clips", "src_video", "control_video") if sample[key]]
    for start, *paths in zip(sample["start_time"], *tracks, strict=True):
        duration = min(metadata[path]["duration"] for path in paths)
        yield max(0, math.floor((duration - start) * 24 + 1e-3))


def _chunk_count(frames, chunk):
    # Discard the codec's five trailing pixel frames before counting full AR chunks.
    return (frames - 5) // 17 * 5 // chunk


def event_budget(sample, metadata, frames, chunk):
    """Round down to a reachable chunk count on the codec's 17n+5 frame grid."""
    available = sum(_available_frames(sample, metadata))
    chunks = min(_chunk_count(frames, chunk), covered_chunks(available, chunk))
    if chunks < 1:
        raise ValueError(
            f"One {chunk}-latent chunk requires a budget of at least {min_video_frames_for_chunk(chunk)} frames"
        )
    groups = math.ceil(chunks * chunk / 5)
    # Some counts are unreachable, e.g. 5n latents can hold 8 or 10 three-latent chunks but never 9.
    if groups * 5 // chunk > chunks:
        groups -= 1
    if groups < 1:
        raise ValueError(f"No codec block fits within {chunks} chunks of {chunk} latents")
    return groups * 17 + 5


def event_windows(sample, metadata, frames, chunk):
    """Return (clip, start, length) windows and the surviving prompts in temporal order."""
    windows = []
    remaining = frames
    for index, available in enumerate(_available_frames(sample, metadata)):
        count = min(remaining, available)
        if count:
            windows.append((index, sample["start_time"][index], count))
            remaining -= count
        if not remaining:
            break

    if not windows or windows[0][0] != 0:
        raise ValueError("The opening clip has no usable frames")
    counts = tuple(count for _, _, count in windows)
    segments, event_of_chunk = plan_text_event_segments(counts, chunk, _chunk_count(frames, chunk))
    prompts = tuple(sample["text_events"][windows[clip][0] - 1] for *_, clip in segments[1:])
    return windows, {
        "clip_frames": counts,
        "event_of_chunk": event_of_chunk,
        "event_segments": segments,
        "text_events": prompts,
    }
