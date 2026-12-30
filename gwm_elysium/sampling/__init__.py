"""Offline sampling for the four-step GWM-Elysium-v1 audio-video checkpoint."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from gwm_elysium.pe import DEFAULT_PE

if TYPE_CHECKING:
    from gwm_elysium.core.checkpoint import Checkpoint

__all__ = ["SamplingOptions", "run"]


@dataclass(frozen=True)
class SamplingOptions:
    model_dir: str | Path | None = None
    fast: bool = False
    device: str = "cuda"
    seed: int = 42
    resume: bool = False
    width: int | None = None
    height: int | None = None
    frames: int = 124
    data_root: str | Path | None = None
    request_canvas: bool = False
    shard: int = 0
    num_shards: int = 1
    sgf_condition_cache: bool = False
    max_packed_tokens: int | None = None
    max_reference_tokens: int | None = None
    encode_batch: int = 8
    schedule: str = "grouped"
    pe: str = DEFAULT_PE
    event_pe: str | None = None


def output_paths(output: str | Path) -> tuple[Path, Path, Path]:
    """Files the sampler can publish, replace or remove for a single output."""
    path = Path(output)
    return path, path.with_suffix(path.suffix + ".json"), path.with_suffix(path.suffix + ".err")


def check_output(output: str | Path, inputs: Iterable[str | Path]) -> None:
    """Protect source files, including aliases through symbolic links."""
    destinations = {path.resolve() for path in output_paths(output)}
    for source in inputs:
        if Path(source).resolve() in destinations:
            raise ValueError(f"Output would overwrite input: {source}")


def run(checkpoint: Checkpoint, options: SamplingOptions, *, record=None, requests=None) -> int:
    """Render an in-memory request or a manifest shard. Return the number of failed requests."""
    if (record is None) == (requests is None):
        raise ValueError("Provide one record or one JSONL manifest")
    if not 0 <= options.shard < options.num_shards or (record is not None and options.num_shards != 1):
        raise ValueError("Select a valid shard of a JSONL manifest, or use one shard for a single record")
    if options.fast and (options.encode_batch < 1 or options.schedule not in ("grouped", "per-request")):
        raise ValueError("Fast sampling requires a positive batch size and a grouped or per-request schedule")

    # Prompt previews and timeline planning do not require the inference dependencies.
    from .causal import CausalSampler
    from .requests import Request, read_inputs, report_failure

    manifest = Path(requests).resolve() if requests is not None else None
    rows, failed = read_inputs(manifest, record, options)
    if not rows:
        return failed
    engine = CausalSampler(checkpoint, options)
    jobs = []
    for line, data in rows:
        output = (manifest.parent if manifest else Path.cwd()) / data["output_path"]
        try:
            job = Request.prepare(data, manifest, output, engine)
            if options.resume and job.completed():
                continue
            if manifest is not None:
                job.plan_conditioning(data, options)
            if options.fast:
                jobs.append(job)
            else:
                engine.sample_one(job)
        except (KeyError, ValueError, OSError, RuntimeError, ArithmeticError, TypeError):
            if not (options.resume or options.fast):
                raise
            failed += 1
            report_failure(output, f"{manifest}:{line}")
            if not options.fast:
                engine.unload()

    if jobs:
        from .grouped import run_fast

        failed += run_fast(engine, jobs)
    return failed
