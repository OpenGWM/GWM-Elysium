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
from gwm_elysium.core.tasks import TASKS, TaskSpec, adapt_record
from gwm_elysium.pipeline.constants import MINIMAX_H3_FPS
from gwm_elysium.pipeline.latents import video_latent_num_frames


def read_inputs(manifest, record, options):
    """Detect duplicate destinations across shards before writing any outputs."""
    if manifest is None:
        if not record.get("output_path"):
            raise ValueError("A sampler record needs an output_path")
        return [(1, record)], 0

    rows, owners = [], {}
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
            except ValueError:
                # Only the owning shard reports a malformed record.
                if selected:
                    if not (options.resume or options.fast):
                        raise
                    report_failure(None, f"{manifest}:{line}")
                    failed += 1
                continue
            output = (manifest.parent / name).resolve()
            if output in owners:
                raise ValueError(f"{manifest}: lines {owners[output]} and {line} share output {output}")
            owners[output] = line
            if selected:
                rows.append((line, item))
    return rows, failed


def report_failure(output, location):
    details = traceback.format_exc()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(output.suffix + ".err").write_text(details, encoding="utf-8")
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
            frames, height, width = options.frames, options.height, options.width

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
        return cls(task, sample, output, (frames, height, width), output_frames, key)

    def completed(self):
        if (
            not self.output.is_file()
            or not self.output.stat().st_size
            or self.output.with_suffix(self.output.suffix + ".err").exists()
        ):
            return False
        try:
            receipt = json.loads(self.output.with_suffix(self.output.suffix + ".json").read_text(encoding="utf-8"))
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
        output = self.output
        output.parent.mkdir(parents=True, exist_ok=True)
        receipt = output.with_suffix(output.suffix + ".json")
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
            output.with_suffix(output.suffix + ".err").unlink(missing_ok=True)
        print(json.dumps({"output": str(output), **metadata}), flush=True)
