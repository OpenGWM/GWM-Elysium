"""Packed AR layout and reference geometry."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReferenceBlock:
    """An encoded reference in native Omni order.

    Supply kind and actual (F,H,W) latent geometry. The layout builder fills
    the coordinate ranges. Images may have independent spatial sizes;
    aligned videos use the target canvas.
    """

    kind: str
    latent_shape: tuple[int, int, int]
    patch_size: tuple[int, int, int] = (1, 2, 2)
    packed_slice: slice | None = None
    chunk_slices: tuple[slice, ...] = ()

    @property
    def span(self) -> slice:
        """Packed coordinates become available once the reference is part of a layout."""
        if self.packed_slice is None:
            raise ValueError("Reference has not been packed")
        return self.packed_slice


@dataclass
class OmniARLayout:
    """One conditioning prefix followed by the joint video/audio rows of each chunk."""

    position_ids: torch.Tensor
    token_tags: torch.Tensor
    prefix_rows: int
    num_condition_video_rows: int
    num_latent_frames: int
    chunk_latent_frames: int
    num_chunks: int
    window_chunks: int
    video_chunk_rows: int
    reference_blocks: tuple[ReferenceBlock, ...]
    qwen_chunk_ids: tuple[int, ...]
    qwen_event_ids: tuple[int, ...]
    event_of_chunk: tuple[int, ...]
    qwen_query_groups: tuple[tuple[int, int, int, int], ...]
    audio_chunk_bounds: tuple[int, ...]
    audio_rows: torch.Tensor
    audio_latents: int
    chunk_row_offsets: tuple[int, ...]

    @property
    def sequence_length(self) -> int:
        """Use the checkpoint's original token budget for both target and history."""
        return self.prefix_rows + 2 * self.chunk_row_offsets[-1]

    @property
    def has_text_events(self) -> bool:
        return any(e >= 0 for e in self.qwen_event_ids)

    @property
    def needs_qwen_causal(self) -> bool:
        return any(c >= 0 for c in self.qwen_chunk_ids) or self.has_text_events

    @property
    def num_global_qwen_rows(self) -> int:
        """G: Qwen rows that are not event rows (global + chunk presentations); the media clock starts here."""
        return next((i for i, e in enumerate(self.qwen_event_ids) if e >= 0), len(self.qwen_event_ids))

    def event_spans(self) -> list[tuple[int, int, int]]:
        return [(start, stop, event) for start, stop, _, event in self.qwen_query_groups if event >= 0]

    def event_start_chunks(self) -> dict[int, int]:
        starts = {}
        for chunk, event in enumerate(self.event_of_chunk):
            starts.setdefault(event, chunk)
        starts.pop(-1, None)
        return starts

    @property
    def num_audio_rows(self) -> int:
        return self.audio_rows.numel()

    def chunk_row_count(self, chunk: int) -> int:
        return self.chunk_row_offsets[chunk + 1] - self.chunk_row_offsets[chunk]

    def noisy_chunk_span(self, chunk: int) -> slice:
        start = self.prefix_rows + self.chunk_row_offsets[chunk]
        return slice(start, start + self.chunk_row_count(chunk))
