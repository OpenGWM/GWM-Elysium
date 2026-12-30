"""Generate one clip with the four-step audio-video checkpoint."""

from __future__ import annotations

from pathlib import Path

from . import sampling
from .core.checkpoint import Checkpoint
from .harness import Cue, Timeline
from .pe import DEFAULT_PE, CoreRequest


def prepare(
    request: CoreRequest,
    output: str | Path,
    *,
    checkpoint: Checkpoint | None = None,
    fields=None,
    pe=DEFAULT_PE,
    settings=None,
    events: tuple[Cue, ...] = (),
    alignment="causal",
    event_pe=None,
    duration_ms=6000,
    width=None,
    height=None,
) -> dict:
    """Plan the entire timeline before sending any prompt or media to a provider."""
    from .pe.adapter import bind_inputs, plan_prompts

    if event_pe == "rewrite" and not events:
        raise ValueError("Event planning requires timed edits")
    if any(cue.references is not None for cue in events):
        raise ValueError("A single clip keeps the same input media. Plan changing reference snapshots separately.")
    if not str(output).strip():
        raise ValueError("Expected a nonempty output path")
    record = bind_inputs(request)
    sources = list(request.pictures)
    if request.video is not None:
        sources.append(request.video)
    sampling.check_output(output, sources)
    timeline = Timeline(record["task_id"], duration_ms, request.original, events, alignment=alignment)
    chunk = checkpoint.chunk if checkpoint else 5
    plan, _ = timeline.plan(width=width, height=height, chunk_latents=chunk)
    record.update(plan, output_path=str(output))
    if checkpoint and record.get("events"):
        checkpoint.validate_events(video=request.video is not None)
    segments = [s for s in timeline.segments(chunk) if s.chunk] if "events" in record else None
    plan_prompts(request, record, pe=pe, fields=fields, settings=settings, event_pe=event_pe, segments=segments)
    return record


def generate(
    request: CoreRequest,
    output: str | Path,
    *,
    checkpoint: str | Path,
    model_dir=None,
    fast=False,
    seed=42,
    device=None,
    resume=False,
    max_packed_tokens=None,
    **kwargs,
) -> Path:
    """Run a single request without a manifest or subprocess and return its output path."""
    model = Checkpoint.read(checkpoint)
    output = Path(output).expanduser().resolve()
    options = sampling.SamplingOptions(
        model_dir=model_dir,
        fast=fast,
        seed=seed,
        device=device or "cuda",
        resume=resume,
        max_packed_tokens=max_packed_tokens,
    )
    record = prepare(request, output, checkpoint=model, **kwargs)
    if sampling.run(model, options, record=record):
        raise RuntimeError(f"Could not generate {output}")
    return output
