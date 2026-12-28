"""Resolve sampler geometry and manifest inputs for the shared tasks."""

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from ..tasks import EDIT_SIZE, FIRST_FRAME, GENERATION_SIZE, PROXY, REFERENCE_TASKS, SAMPLER_TASKS, Task, sampler_id
from ..tasks import TASKS as PAPER_TASKS


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    conditions: Task
    first_frame: bool = False
    source_video: bool = False
    motion_control: bool = False
    multi_reference: bool = False
    audio: bool = False
    text_events: bool = False


TASKS = {
    task_id: TaskSpec(
        task_id,
        conditions=PAPER_TASKS[name],
        first_frame=name in (FIRST_FRAME, PROXY),
        source_video=PAPER_TASKS[name].video_role == "source",
        motion_control=name == PROXY,
        multi_reference=name in REFERENCE_TASKS,
        audio=mode == "av",
    )
    for (name, mode), task_id in SAMPLER_TASKS.items()
}
TASKS.update(
    {f"{name}_events": replace(task, task_id=f"{name}_events", text_events=True) for name, task in TASKS.items()}
)


def canvas_size(task: TaskSpec | None, width: int | None, height: int | None) -> tuple[int, int]:
    """Only source-video edits use the editing canvas. Proxy video controls generation."""
    w, h = EDIT_SIZE if task and task.source_video else GENERATION_SIZE
    return w if width is None else width, h if height is None else height


def _path(root, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Media paths must be nonempty strings")
    return str((root / value).resolve())


def image_paths(value) -> list[str]:
    """Accept one path or an ordered list, including a JSON-encoded list."""
    if isinstance(value, str) and value.lstrip().startswith("["):
        value = json.loads(value)
    match value:
        case None:
            return []
        case str():
            return [value.strip()]
        case list():
            return value
        case _:
            raise ValueError("src_image_path expects a path or an ordered list")


def _images(record, task, root):
    paths = image_paths(record.get("src_image_path"))
    task.conditions.check_pictures(len(paths))
    if "first_frame" in record:
        expected = bool(paths) if task.motion_control else True
        if record["first_frame"] is not expected:
            raise ValueError(f"{task.task_id}: first_frame must match the supplied inputs")
    return [_path(root, path) for path in paths]


def _timeline(record, task, root):
    """Clip lists alternate between a video and the instruction for the following clip."""
    clips = record.get("video_path")
    if not task.text_events:
        if isinstance(clips, list):
            raise ValueError("video_path lists require an events task")
        return (), ()
    if "video_path" not in record:
        return (), ()  # Timed prompts operate on one continuous window.
    if not isinstance(clips, list) or len(clips) < 3 or len(clips) % 2 == 0:
        raise ValueError("video_path must alternate clips and prompts, starting and ending with a clip")
    prompts = clips[1::2]
    if not all(isinstance(text, str) and text.strip() for text in prompts):
        raise ValueError("Each clip transition needs a nonempty prompt")
    return tuple(_path(root, p) for p in clips[::2]), tuple(prompts)


def _video(root, value, clips):
    if not value:
        return None
    if not clips:
        return _path(root, value)
    if not isinstance(value, list) or len(value) != len(clips):
        raise ValueError("Supply one conditioning video per timeline clip")
    return tuple(_path(root, p) for p in value)


def _start_times(value, count):
    values = value if isinstance(value, list) else [value] * max(1, count)
    if isinstance(value, list) and (not count or len(values) != count):
        raise ValueError("start_time must be a scalar or one value per clip")
    starts = tuple(float(v) if v is not None else 0.0 for v in values)
    if not all(math.isfinite(t) and t >= 0 for t in starts):
        raise ValueError("Timeline offsets must be finite and nonnegative")
    return starts if count else starts[0]


def adapt_record(record, jsonl, data_root=None):
    """Resolve a sampler request relative to its manifest or an explicit media root."""
    name = record.get("task_id")
    task = TASKS.get(sampler_id(name)) if isinstance(name, str) else None
    if task is None or record.get("type") != "video":
        raise ValueError("Supply a supported task_id and its matching video type")
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{task.task_id}: nonempty text required")
    if "anchor_time" in record or any(k.startswith("camera") and v is not None for k, v in record.items()):
        raise ValueError("Camera and anchor_time inputs are not supported")
    if record.get("audio_path") is not None or record.get("src_audio_path") is not None:
        raise ValueError("The sampler generates audio and cannot condition on an input soundtrack")

    root = Path(data_root) if data_root else Path(jsonl).resolve().parent
    images = _images(record, task, root)
    clips, prompts = _timeline(record, task, root)
    source = record.get("src_video_path")
    control = record.get("control_video_path")
    if bool(source) != task.source_video:
        raise ValueError(f"{task.task_id}: unexpected or missing src_video_path")
    if bool(control) != task.motion_control:
        raise ValueError(f"{task.task_id}: unexpected or missing control_video_path")
    return {
        "task_id": task.task_id,
        "text": text,
        "src_video": _video(root, source, clips),
        "control_video": _video(root, control, clips),
        "src_images": [] if task.multi_reference else images,
        "ref_images": images if task.multi_reference else [],
        "event_clips": clips,
        "text_events": prompts,
        "start_time": _start_times(record.get("start_time"), len(clips)),
        "output_frames": record.get("output_frames"),
        "output_path": record.get("output_path"),
    }
