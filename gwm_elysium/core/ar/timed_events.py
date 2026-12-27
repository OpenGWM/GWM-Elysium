"""Parse timed prompts once for the interactive and joint audio-video samplers."""

from itertools import pairwise
from math import isfinite

from .temporal_geometry import (
    chunk_pixel_range,
    covered_chunks,
    plan_text_event_segments,
    snap_pixel_to_chunk,
)


def request_events(record, task):
    """`[(at_seconds, prompt)]` of one request's ``events: [{"at_seconds", "prompt"}]``, in time order."""
    if isinstance(record.get("video_path"), list) or "text_events" in record or "scorer_text_events" in record:
        raise ValueError("Choose either timed events or a list of clips")
    events = record.get("events")
    if events is None:
        return []
    if not task.text_events:
        raise ValueError(f"{task.task_id}: segment prompts need its *_events twin task")
    if not isinstance(events, list) or not events:
        raise ValueError('events must be a nonempty list of {"at_seconds": float, "prompt": str}')
    result = []
    for event in events:
        if not isinstance(event, dict) or set(event) != {"at_seconds", "prompt"}:
            raise ValueError(f"Every event must hold exactly at_seconds and prompt, got {event!r}")
        if not isinstance(event["prompt"], str) or not event["prompt"].strip():
            raise ValueError("Every event needs a non-empty prompt")
        seconds = event["at_seconds"]
        # Keep accepting numeric strings from existing streaming manifests.
        if isinstance(seconds, str):
            seconds = float(seconds)
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
            raise ValueError("Event time must be a finite nonnegative number")
        result.append((seconds, event["prompt"].strip()))
    if any(a[0] > b[0] for a, b in pairwise(result)):
        raise ValueError("events must be listed in increasing at_seconds")
    return result


def check_event_grid(record, chunk_latents):
    expected = record.get("event_chunk_latent_frames")
    if expected is not None and (type(expected) is not int or expected != chunk_latents):
        raise ValueError(f"Prompt grid requires {expected} latents per chunk, checkpoint uses {chunk_latents}")


def timed_event_metadata(events, frames, chunk_latent_frames, fps):
    """Resolve a no-clip inference request on the same grid as a clip-list record."""
    # A native 17n+5 bucket drops its five tail pixels before AR alignment.
    if frames < 22 or (frames - 5) % 17:
        raise ValueError("Timed requests need a 17n+5 video frame budget with at least one codec group")
    chunks = covered_chunks(frames - 5, chunk_latent_frames)
    if chunks < 1:
        raise ValueError("The frame budget must cover an AR chunk")
    boundaries = [0]
    for seconds, _ in events:
        if seconds * fps >= frames:
            raise ValueError("Event outside the frame budget")
        start = snap_pixel_to_chunk(round(seconds * fps), chunk_latent_frames)
        if not 0 < start < chunks:
            raise ValueError("Event must land after chunk zero and before the end of the rollout")
        pixel, _ = chunk_pixel_range(start, chunk_latent_frames)
        if pixel <= boundaries[-1]:
            raise ValueError("Multiple prompts land in the same chunk")
        boundaries.append(pixel)
    counts = tuple(b - a for a, b in pairwise([*boundaries, frames]))
    segments, plan = plan_text_event_segments(counts, chunk_latent_frames, chunks)
    return {
        "clip_frames": counts,
        "event_segments": segments,
        "event_of_chunk": plan,
        "text_events": tuple(prompt for _, prompt in events),
    }
