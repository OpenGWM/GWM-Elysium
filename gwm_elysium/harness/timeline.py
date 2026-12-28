"""Compile released prompts onto GWM-Elysium-v1's causal media clock. No model imports or I/O."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby
from typing import Literal

from ..core.ar.temporal_geometry import (
    H3_LATENT_FRAMES_PER_CODEC_CHUNK,
    H3_PIXEL_FRAMES_PER_CODEC_CHUNK,
    chunk_pixel_range,
    covered_chunks,
    snap_pixel_to_chunk,
)
from ..core.tasks import TASKS, canvas_size
from ..tasks import sampler_id

FPS = 24


def _ceil_div(n: int, d: int) -> int:
    return -(-n // d)


def first_chunk(at_ms: int, chunk_latents: int = 5) -> int:
    """First boundary at or after release, even for nonuniform 3-latent chunks."""
    if type(at_ms) is not int or at_ms < 0:
        raise ValueError("Expected a nonnegative integer release time in milliseconds")
    if type(chunk_latents) is not int or chunk_latents < 1:
        raise ValueError("Expected a positive integer chunk size")
    pixel = _ceil_div(at_ms * FPS, 1000)
    return covered_chunks(pixel - 1, chunk_latents) + 1 if pixel else 0


@dataclass(frozen=True)
class Reference:
    slot: str
    asset_id: str
    scope: str = ""


@dataclass(frozen=True)
class Cue:
    event_id: str
    at_ms: int
    prompt: str
    # None preserves the current bindings. An empty tuple explicitly clears them.
    references: tuple[Reference, ...] | None = None
    # Commands on the same channel replace one another until the next boundary.
    channel: str | None = None


@dataclass(frozen=True)
class Segment:
    chunk: int
    frame: int
    cues: tuple[Cue, ...]
    references: tuple[Reference, ...]

    @property
    def prompt(self) -> str:
        latest = {cue.channel: cue for cue in self.cues if cue.channel is not None}
        return "\n".join(cue.prompt for cue in self.cues if cue.channel is None or latest[cue.channel] is cue)


@dataclass(frozen=True)
class Timeline:
    """An offline input script. The original release and the aligned frame are both observable."""

    task: str
    duration_ms: int
    prompt: str
    cues: tuple[Cue, ...]
    references: tuple[Reference, ...] = ()
    source_video: str | None = None
    alignment: Literal["causal", "nearest"] = "causal"

    def segments(self, chunk_latents: int = 5) -> tuple[Segment, ...]:
        if type(self.duration_ms) is not int or self.duration_ms <= 0:
            raise ValueError("Expected a positive duration in milliseconds")
        if type(chunk_latents) is not int or chunk_latents < 1:
            raise ValueError("Expected a positive integer chunk size")
        if not self.prompt.strip():
            raise ValueError("Missing opening prompt")
        if self.alignment not in ("causal", "nearest"):
            raise ValueError("Expected causal or nearest event alignment")
        seen = set()
        previous = 0
        changes = []
        for cue in self.cues:
            if not cue.event_id or cue.event_id in seen or not cue.prompt.strip():
                raise ValueError(f"Duplicate ID or empty cue: {cue.event_id!r}")
            if type(cue.at_ms) is not int or not 0 <= cue.at_ms < self.duration_ms:
                raise ValueError(f"Cue outside the timeline: {cue.event_id}")
            if cue.at_ms < previous:
                raise ValueError(f"Out-of-order cue: {cue.event_id}")
            if self.alignment == "nearest":
                # Prerecorded edits may snap back, but only an explicit zero-time cue can change the opening.
                start = snap_pixel_to_chunk(round(cue.at_ms * FPS / 1000), chunk_latents)
                if cue.at_ms and not start:
                    raise ValueError(f"Cue {cue.event_id} rounds to the opening chunk")
            else:
                start = first_chunk(cue.at_ms, chunk_latents)
            frame, _ = chunk_pixel_range(start, chunk_latents)
            if frame >= _ceil_div(self.duration_ms * FPS, 1000):
                raise ValueError(f"No chunk left for {cue.event_id}")
            seen.add(cue.event_id)
            previous = cue.at_ms
            changes.append((start, cue))

        refs = self.references
        result = []
        for chunk, group in groupby(changes, key=lambda item: item[0]):
            cues = tuple(cue for _, cue in group)
            for cue in cues:
                if cue.references is not None:
                    refs = cue.references
            frame, _ = chunk_pixel_range(chunk, chunk_latents)
            result.append(Segment(chunk, frame, cues, refs))
        return tuple(result)

    def plan(self, *, width=None, height=None, chunk_latents=5):
        """Return timing and active bindings before attaching paths or encoding the prompt."""
        task_id = sampler_id(self.task)
        task = TASKS.get(task_id)
        width, height = canvas_size(task, width, height)
        if any(type(n) is not int or n <= 0 or n % 32 for n in (width, height)):
            raise ValueError("Width and height must be positive multiples of 32")
        segments = self.segments(chunk_latents)
        opening = self.prompt
        refs = self.references
        events = []
        for segment in segments:
            if segment.chunk == 0:
                from ..pe.captions import extend_opening

                opening = extend_opening(opening, segment.prompt)
                refs = segment.references
                continue
            if segment.references != refs:
                raise ValueError(f"Reference bindings change at chunk {segment.chunk}; use the timeline adapter")
            events.append({"at_seconds": segment.frame / FPS, "prompt": segment.prompt})

        latents = first_chunk(self.duration_ms, chunk_latents) * chunk_latents
        groups = _ceil_div(latents, H3_LATENT_FRAMES_PER_CODEC_CHUNK)
        record = {
            "task_id": task_id + ("_events" if events else ""),
            "type": "video",
            "text": opening,
            "sample_height": height,
            "sample_width": width,
            "sample_frames": groups * H3_PIXEL_FRAMES_PER_CODEC_CHUNK + 5,
            "output_path": "output.mp4",
        }
        if events:
            record.update(events=events, event_chunk_latent_frames=chunk_latents)
        # A source or control video only needs to cover the requested time, not the codec padding.
        if self.alignment == "nearest" or (task and task.conditions.video_role):
            record["output_frames"] = _ceil_div(self.duration_ms * FPS, 1000)
        return record, refs

    def request(
        self, assets: Mapping[str, str], *, width: int | None = None, height: int | None = None, chunk_latents: int = 5
    ) -> dict:
        """One continuous GWM-Elysium-v1 request with a fixed set of input media."""
        record, refs = self.plan(width=width, height=height, chunk_latents=chunk_latents)
        task = TASKS.get(sampler_id(self.task))
        if not task or task.text_events or task.motion_control:
            raise ValueError(f"Expected a base GWM-Elysium-v1 video task without control video, got {self.task!r}")
        if task.source_video != bool(self.source_video):
            raise ValueError(f"Source video does not match task {self.task}")
        task.conditions.check_pictures(len(refs))
        missing = {ref.asset_id for ref in refs} - assets.keys()
        if self.source_video and self.source_video not in assets:
            missing.add(self.source_video)
        if missing:
            raise ValueError(f"Missing media in asset manifest: {sorted(missing)}")
        if refs:
            record["src_image_path"] = [assets[ref.asset_id] for ref in refs]
        if self.source_video:
            record["src_video_path"] = assets[self.source_video]
        return record
