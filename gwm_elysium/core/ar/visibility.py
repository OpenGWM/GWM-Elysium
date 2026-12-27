"""Causal key visibility and rotary-window coordinates for autoregressive inference."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .layout_types import OmniARLayout


def qwen_groups(chunk_ids, event_ids):
    """Contiguous (start, stop, chunk, event) row ranges, built once rather than synchronized per layer."""
    groups = []
    for row, chunk in enumerate(chunk_ids):
        event = event_ids[row]
        if groups and groups[-1][2:] == (chunk, event):
            groups[-1] = (groups[-1][0], row + 1, chunk, event)
        else:
            groups.append((row, row + 1, chunk, event))
    return tuple(groups)


def qwen_condition_key_spans(layout: OmniARLayout, chunk: int, *, history: bool = False, event: int = -1):
    """Safe global Qwen plus aligned/past temporal Qwen presentations and the reader's own event."""
    return _merge_spans(
        [
            (start, stop)
            for start, stop, key_chunk, key_event in layout.qwen_query_groups
            if key_event in (-1, event)
            and (key_chunk == -1 or (chunk >= 0 and (key_chunk <= chunk if history else key_chunk == chunk)))
        ]
    )


def condition_key_spans(
    layout: OmniARLayout, chunk: int, *, history: bool = False, event: int | None = None
) -> list[tuple[int, int]]:
    """Targets read aligned conditions; COND may read its causal history.

    ``chunk=-1`` selects safe globals only, preventing text/static-image
    states from relaying temporal video information to earlier targets.
    ``event`` defaults to the event of target chunk ``chunk``; COND groups pass their own.
    """
    if not -1 <= chunk < layout.num_chunks:
        raise ValueError(f"Invalid chunk {chunk} for {layout.num_chunks} chunks")
    if event is None:
        event = layout.event_of_chunk[chunk] if chunk >= 0 else -1
    spans = qwen_condition_key_spans(layout, chunk, history=history, event=event)
    for block in layout.reference_blocks:
        span = block.span
        start, stop = span.start, span.stop
        if block.kind.endswith("video"):
            if chunk < 0:
                continue
            selected = block.chunk_slices[chunk]
            start = span.start if history else selected.start
            stop = selected.stop
        if not 0 <= span.start <= start < stop <= span.stop <= layout.prefix_rows:
            raise ValueError("Reference visibility escaped its own condition block")
        spans.append((start, stop))
    return _merge_spans(spans)


def static_condition_spans(layout: OmniARLayout) -> list[tuple[int, int]]:
    """Prefix rows without a target-aligned time: non-event Qwen rows and static image references."""
    spans = [(0, layout.num_global_qwen_rows)]
    spans += [
        (block.span.start, block.span.stop) for block in layout.reference_blocks if not block.kind.endswith("video")
    ]
    return _merge_spans(spans)


def window_time_shift(layout: OmniARLayout, chunk: int) -> float:
    """Temporal RoPE offset of chunk ``chunk``'s window start from target chunk 0.

    sliding_local translates the window (and its aligned video conditions) back
    by this amount, preserving the native codec spacing inside the window; it
    is applied equivalently by advancing static condition keys by the same amount.
    """
    if not 0 <= chunk < layout.num_chunks:
        raise ValueError(f"Invalid chunk {chunk} for {layout.num_chunks} chunks")
    first = max(0, chunk - layout.window_chunks + 1)
    times = layout.position_ids[:, 0]
    span = layout.noisy_chunk_span
    return float(times[span(first).start] - times[span(0).start])


def shifted_condition_positions(layout: OmniARLayout, chunk: int | None) -> torch.Tensor:
    """sliding_local prefix positions read by target chunk ``chunk`` (``None``: native positions).

    Static rows advance by ``window_time_shift``. Event k is not shifted; it is clamped to the window start,
    ``max(t(start_k), t(first)) - len_k + arange(len_k)``, so it never drifts out of the window's range.
    """
    positions = layout.position_ids[: layout.prefix_rows].to(torch.float32, copy=True)
    if chunk is None:
        return positions
    shift = window_time_shift(layout, chunk)
    if shift:
        for start, stop in static_condition_spans(layout):
            positions[start:stop, 0] += shift
    if layout.has_text_events:
        times = layout.position_ids[:, 0]
        first = max(0, chunk - layout.window_chunks + 1)
        window = float(times[layout.noisy_chunk_span(first).start])
        starts = layout.event_start_chunks()
        for start, stop, event in layout.event_spans():
            if starts[event] >= first:
                continue  # inside the window: the native (interleaved) position
            positions[start:stop, 0] = (
                window - (stop - start) + torch.arange(stop - start, dtype=torch.float64, device=positions.device)
            ).to(torch.float32)
    return positions


def query_group_key_spans(layout: OmniARLayout):
    """Yield each conditioning query and its causal key spans in packed order."""
    for start, stop, chunk, event in layout.qwen_query_groups:
        yield start, stop, condition_key_spans(layout, chunk, history=True, event=event)
    for block in layout.reference_blocks:
        if block.chunk_slices:
            for chunk, section in enumerate(block.chunk_slices):
                yield section.start, section.stop, condition_key_spans(layout, chunk, history=True, event=-1)
        else:
            yield block.span.start, block.span.stop, condition_key_spans(layout, -1, history=True, event=-1)


def _merge_spans(spans):
    ordered = sorted((start, stop) for start, stop in spans if start < stop)
    merged = []
    for start, stop in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged
