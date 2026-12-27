"""Bind ordered media to the shared tasks and build each model request."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, TypeVar

from gwm_elysium.tasks import (
    FIRST_FRAME,
    LIVE_EDIT,
    PROXY,
    REFERENCE_EDIT,
    REFERENCE_GEN,
    REFERENCE_TASKS,
    SAMPLER_TASKS,
    TASK_ROUTES,
    TASKS,
    TEXT,
)

from .bindings import index_bindings

CORE_VERSION = "core.v1"
PLACEHOLDER = "{EDIT_INSTRUCTION}"
NO_SOURCE_FRAMES = (
    "No source video frames are attached. Refine strictly from the supplied "
    "instruction without inventing unseen scene details."
)


Media = TypeVar("Media")


def check_file(path, label):
    if not isinstance(path, (str, Path)):
        raise TypeError(f"Expected one file path for {label}")
    if not Path(path).is_file():
        raise FileNotFoundError(f"{label} is missing or not a regular file: {path}")


@dataclass(frozen=True)
class CoreRequest(Generic[Media]):
    """Use paths for file inputs and visible frames for a live request."""

    task: str
    original: str
    pictures: tuple[Media, ...] = ()
    video: Media | None = None
    bindings: list = field(default_factory=list)
    audio_mode: str | None = None

    @property
    def route(self) -> tuple[str, str]:
        if not isinstance(self.task, str) or self.task not in TASK_ROUTES:
            raise ValueError(f"Unsupported task {self.task!r}")
        task, default = TASK_ROUTES[self.task]
        mode = default if self.audio_mode is None else self.audio_mode
        if (task, mode) not in SAMPLER_TASKS:
            raise ValueError(f"Unsupported audio_mode={mode!r} for {self.task}")
        return task, mode

    def check(self, *, live=False):
        task, _ = self.route
        spec = TASKS[task]
        if not isinstance(self.original, str) or not self.original.strip():
            raise ValueError("Prompt must be a non-empty string")
        if not isinstance(self.pictures, (tuple, list)):
            raise TypeError("pictures must be a sequence")
        spec.check_pictures(len(self.pictures))
        if spec.video_role and self.video is None and not live:
            raise ValueError(f"{spec.display_name} requires exactly one {spec.video_role} video")
        if not spec.video_role and self.video is not None:
            raise ValueError(f"{spec.display_name} does not accept video")
        if self.bindings:
            if task not in REFERENCE_TASKS:
                raise ValueError("Picture bindings require a reference-guided task")
            index_bindings(self.bindings, len(self.pictures))
        if not live:
            if self.video is not None:
                check_file(self.video, "Video")
            for i, path in enumerate(self.pictures, 1):
                check_file(path, f"Picture {i}")


RULES = {
    TEXT: """Describe the scene from the user prompt without media labels. Write one summary
sentence, then continue in playback order without repeating it. Preserve the requested
subjects, relationships, style, actions and camera movement. Do not invent unrequested outcomes.""",
    FIRST_FRAME: """Use <Picture 1> as the opening frame. In observations, describe the visible
appearance and position of each main subject. Write one summary sentence, then continue
from the opening frame with the requested action and camera movement. Avoid repeating the
summary. Omit media labels, shot markers and inferred times. The compiler adds the opening sentence.""",
    PROXY: """<Video 1> provides layout, geometry, motion, timing and camera control only.
Follow the user prompt for final appearance, colors, materials, lighting and style rather than
visual artifacts from the control video. Preserve requested subjects and end at the last visible state.
Omit the fixed task prefix and input relationship sentence from summary. Use no media labels
except <Picture 1> for the opening frame when supplied.""",
    REFERENCE_GEN: """Describe a new audiovisual scene using the supplied pictures as references.
Preserve the requested subjects, actions, setting and style. Use identity_reference for a
subject's appearance or attribute_transfer for specific visual attributes.""",
    REFERENCE_EDIT: """Edit <Video 1> as directed. Preserve all unspecified regions, motion,
timing, framing, scale, lighting, contacts and attributes across occlusion and cuts.
Describe the resulting scene in summary and detailed_description without media labels.
For replacement, identify the existing subject briefly in source_target. Use identity_reference
for an addition or attribute_transfer to change a specific attribute of a retained subject.
Set source_target to null for these last two operations.""",
}

SUBJECT_RULES = """List subjects in order of first reference, starting with <Subject 1> and
numbering without gaps. Use one record for multiple views of the same subject in the same role.
A picture may show several subjects. Include every <Picture N> in at least one record's references.
Choose a type for each subject from character, animal, object, environment or graphic asset.
In both summary and detailed_description, place each subject's ID in parentheses after its
first description. Use details supported by the pictures and the prompt. Omit picture and
video labels from both captions. Begin detailed_description with style, lighting and [Shot 1]."""


def schema(task: str, num_pictures: int | None = None) -> dict:
    if task not in TASKS:
        raise ValueError(f"Unsupported task {task!r}")
    spec = TASKS[task]
    if task == LIVE_EDIT:
        raise ValueError("Live video editing has no model response schema")
    if num_pictures is None:
        num_pictures = spec.min_pictures
    spec.check_pictures(num_pictures)
    result = {}
    if task == FIRST_FRAME:
        result["observations"] = ["..."]
    if task in REFERENCE_TASKS:
        subject = {"id": "<Subject 1>", "type": "...", "references": ["<Picture 1>"], "operation": "identity_reference"}
        if task == REFERENCE_EDIT:
            subject["source_target"] = None
        result["subjects"] = [subject]
    result["summary"] = "..."
    result["continuation" if task in (TEXT, FIRST_FRAME) else "detailed_description"] = "..."
    result.update(overall_soundscape="...", non_diegetic_music="...")
    return result


def user_text(req: CoreRequest, *, live=False) -> str:
    req.check(live=live)
    task, _ = req.route
    expected = schema(task, len(req.pictures))
    lines = [f"Task {task} ({TASKS[task].display_name}).", RULES[task]]
    if task in REFERENCE_TASKS:
        lines.append(SUBJECT_RULES)
        if task == REFERENCE_EDIT and req.video is None:
            lines.append(NO_SOURCE_FRAMES)
        if req.bindings:
            lines.append("reference_bindings in picture order: " + json.dumps(req.bindings, ensure_ascii=False))
    if task == PROXY:
        lines.append(
            'Use exactly "[Shot 1] The shot begins from <Picture 1>." for the supplied first frame.'
            if req.pictures
            else "Control only. No first-frame picture or anchor."
        )
    lines.extend(["Original prompt:", req.original, "Return only JSON with exactly this schema:", json.dumps(expected)])
    return "\n".join(lines)


def build_user_content(req: CoreRequest[Path], num_frames: int = 6) -> list[dict]:
    """Validate the request before opening any media for the model."""
    instruction = user_text(req)
    if type(num_frames) is not int or num_frames < 2:
        raise ValueError("num_frames must be an integer of at least 2")

    parts = [{"type": "text", "text": instruction}]
    if req.video is None and not req.pictures:
        return parts

    from . import media

    images = []
    if req.video is not None:
        parts.append({"type": "text", "text": f"<Video 1> ({TASKS[req.route[0]].video_role})"})
        frames = media.extract_video_frames(req.video, num_frames)
        for i, (t, url) in enumerate(frames, 1):
            timestamp = "end" if i == len(frames) else f"{t:.2f}s"
            images.append((f"Frame {i}/{len(frames)} (t={timestamp})", url))
    images.extend((f"<Picture {i}>", media.encode_image_data_url(path)) for i, path in enumerate(req.pictures, 1))
    for label, url in images:
        parts.append({"type": "text", "text": label})
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts
