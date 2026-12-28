"""Generate one clip with the four-step audio-video checkpoint."""

from __future__ import annotations

from pathlib import Path

from . import sampling
from .core.checkpoint import Checkpoint
from .harness import Cue, Timeline
from .pe import CoreRequest
from .pe.task_specs import LIVE_EDIT


def prepare(
    request: CoreRequest,
    output: str | Path,
    *,
    checkpoint: Checkpoint | None = None,
    fields=None,
    pe="off",
    settings=None,
    events: tuple[Cue, ...] = (),
    alignment="causal",
    event_pe="raw",
    duration_ms=6000,
    width=None,
    height=None,
) -> dict:
    """Plan the entire timeline before sending any prompt or media to a provider."""
    from .pe.adapter import bind_inputs, compile_text, rewrite_updates
    from .pe.captions import is_compiled_prompt

    if pe not in ("off", "gemini", "qwen4", "api") or (pe != "off" and fields is not None):
        raise ValueError("Choose raw text, a saved JSON plan or an MLLM planner")
    if event_pe not in ("raw", "rewrite") or (event_pe == "rewrite" and (pe == "off" or not events)):
        raise ValueError("Event planning requires a planner backend and timed edits")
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
    opening = record["text"]
    compiled = is_compiled_prompt(opening)
    needs_model = (not compiled and request.route[0] != LIVE_EDIT) or (event_pe == "rewrite" and "events" in record)
    if pe != "off" and settings is None and needs_model:
        from .pe import Settings

        settings = Settings.load(backend=pe)
    if fields is not None or (pe != "off" and not compiled):
        record["text"] = compile_text(request, opening, fields=fields, settings=settings)
    if event_pe == "rewrite" and "events" in record:
        segments = (s for s in timeline.segments(chunk) if s.chunk)
        rewrite_updates(opening, record["events"], segments, request.route[1], settings)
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
