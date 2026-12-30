"""Plan request media and timing. Publish a clip together with its resume metadata."""

import hashlib
import json
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path

from gwm_elysium.core.ar.temporal_geometry import aligned_latent_frames, h3_pixel_frames_for_latents
from gwm_elysium.core.ar.timed_events import check_event_grid, request_events, timed_event_metadata
from gwm_elysium.core.data import inference_bucket, load_sample
from gwm_elysium.core.media_io import save_video
from gwm_elysium.core.tasks import TASKS, TaskSpec, adapt_record, canvas_size, image_paths
from gwm_elysium.pe import CoreRequest
from gwm_elysium.pe.adapter import plan_prompts
from gwm_elysium.pipeline.constants import MINIMAX_H3_FPS
from gwm_elysium.pipeline.latents import video_latent_num_frames

from . import check_output, output_paths


def source_paths(record, root):
    """Find media without decoding it. Timeline clips alternate with instructions."""
    paths = list(image_paths(record.get("src_image_path")))
    for key in ("src_video_path", "control_video_path", "video_path"):
        value = record.get(key)
        if isinstance(value, list):
            paths.extend(value[::2] if key == "video_path" else value)
        elif value:
            paths.append(value)
    return [root / path for path in paths]


def read_inputs(manifest, record, options):
    """Reserve the inputs and all prospective outputs before loading the model."""
    root = Path(options.data_root or (manifest.parent if manifest else Path.cwd())).resolve()
    if manifest is None:
        if not record.get("output_path"):
            raise ValueError("A sampler record needs an output_path")
        check_output(record["output_path"], source_paths(record, root))
        return [(1, record)], 0

    rows, owners = [], {}
    inputs = {manifest.resolve()}
    index = failed = 0
    with manifest.open(encoding="utf-8") as source:
        for line, raw in enumerate(source, 1):
            if not raw.strip():
                continue
            selected = index % options.num_shards == options.shard
            index += 1
            try:
                item = json.loads(raw)
                name = item.get("output_path") if isinstance(item, dict) else None
                if not isinstance(name, str) or not name:
                    raise ValueError(f"{manifest}:{line}: expected a record with output_path")
                inputs.update(path.resolve() for path in source_paths(item, root))
            except (ValueError, TypeError, OSError):
                # Only the owning shard reports a malformed record.
                if selected:
                    if not (options.resume or options.fast):
                        raise
                    report_failure(None, f"{manifest}:{line}")
                    failed += 1
                continue
            for destination in output_paths(manifest.parent / name):
                path = destination.resolve()
                if path in owners:
                    raise ValueError(f"{manifest}: lines {owners[path]} and {line} share output {path}")
                owners[path] = line
            if selected:
                rows.append((line, item))
    conflicts = inputs.intersection(owners)
    if conflicts:
        path = min(conflicts)
        raise ValueError(f"{manifest}:{owners[path]}: output would overwrite input: {path}")
    return rows, failed


def report_failure(output, location):
    details = traceback.format_exc()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        _, _, error = output_paths(output)
        error.write_text(details, encoding="utf-8")
    print(f"FAILED {output or location}\n{details}", flush=True)


@dataclass
class Request:
    task: TaskSpec
    sample: dict
    output: Path
    bucket: tuple[int, int, int]
    output_frames: int
    key: dict

    @classmethod
    def prepare(cls, record, manifest, output, engine):
        options, checkpoint = engine.options, engine.checkpoint
        root = Path(options.data_root or (manifest.parent if manifest else Path.cwd())).resolve()
        sample = adapt_record(record, manifest, root)
        task = TASKS[sample["task_id"]]
        if manifest is None or options.request_canvas:
            frames, height, width = (int(record[f"sample_{axis}"]) for axis in ("frames", "height", "width"))
        else:
            frames = options.frames
            width, height = canvas_size(options.width, options.height)

        events = request_events(record, task) if record.get("events") is not None else []
        if events:
            check_event_grid(record, checkpoint.chunk)
        if task.text_events:
            if not events and not sample["event_clips"]:
                raise ValueError(f"{task.task_id} requires timed events or a clip list")
            checkpoint.validate_events(video=bool(sample["src_video"] or sample["control_video"]))

        frames, height, width = inference_bucket(sample, frames, height, width, engine.config.data_processing)
        latents = aligned_latent_frames(video_latent_num_frames(frames), checkpoint.chunk)
        native_frames = h3_pixel_frames_for_latents(latents)
        output_frames = record.get("output_frames", native_frames)
        if type(output_frames) is not int or not 0 < output_frames <= native_frames:
            raise ValueError(f"output_frames must lie within the decoded window of {native_frames} frames")
        if events:
            if events[-1][0] * MINIMAX_H3_FPS >= output_frames:
                raise ValueError("The last event falls outside the output window")
            sample["timed_plan"] = timed_event_metadata(events, frames, checkpoint.chunk, MINIMAX_H3_FPS)
        payload = json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
        key = {
            **engine.receipt,
            "data_root": str(root),
            "request_sha256": hashlib.sha256(payload).hexdigest(),
            "task_id": task.task_id,
            "requested_pixel_frames": frames,
            "height": height,
            "width": width,
        }
        if manifest is not None:
            key.update(pe=options.pe, event_pe=options.event_pe)
        return cls(task, sample, output, (frames, height, width), output_frames, key)

    def plan_conditioning(self, record, options):
        """Plan one manifest row after resume checks, before any grouped retries."""
        sample = self.sample
        video = sample["src_video"] or sample["control_video"]
        if isinstance(video, tuple):
            video = video[0]  # The opening only sees the first conditioning clip.
        request = CoreRequest(
            self.task.task_id.removesuffix("_events"),
            sample["text"],
            pictures=tuple(map(Path, sample["src_images"] or sample["ref_images"])),
            video=Path(video) if video else None,
            bindings=record.get("bindings", []),
        )
        timeline = sample.get("timed_plan", sample)
        plan = {"text": request.original, "events": [{"prompt": text} for text in timeline["text_events"]]}
        plan_prompts(request, plan, pe=options.pe, event_pe=options.event_pe)
        sample["text"] = plan["text"]
        timeline["text_events"] = tuple(event["prompt"] for event in plan["events"])

    def completed(self):
        output, metadata, error = output_paths(self.output)
        if not output.is_file() or not output.stat().st_size or error.exists():
            return False
        try:
            receipt = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(receipt, dict) and all(receipt.get(k) == v for k, v in self.key.items())

    def load(self, processing):
        batch = load_sample(self.sample, self.bucket, processing)
        batch.update(self.sample.get("timed_plan", {}))
        segments = batch["event_segments"]
        if segments and segments[-1][2] >= self.output_frames:
            raise ValueError("The last event lands after the output ends")
        return batch

    def publish(self, latents, chunks, waveform, sample_rate, events):
        metadata = {
            **self.key,
            **events,
            "generated_latent_frames": latents.shape[2],
            "decoded_pixel_frames": self.output_frames,
            "soundtrack_samples": None if waveform is None else waveform.shape[-1],
        }
        output, receipt, error = output_paths(self.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Only a completely written clip may be marked as resumable.
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            media = Path(tmp) / output.name
            sidecar = Path(tmp) / receipt.name
            shape = (self.output_frames, *self.bucket[1:])
            save_video(chunks, media, shape, audio=waveform, sample_rate=sample_rate)
            sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            receipt.unlink(missing_ok=True)
            media.replace(output)
            sidecar.replace(receipt)
            error.unlink(missing_ok=True)
        print(json.dumps({"output": str(output), **metadata}), flush=True)
