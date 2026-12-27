"""Bind ordered media and compile the opening instruction before sampling."""

from dataclasses import replace
from pathlib import Path

from gwm_elysium.core.tasks import TASKS
from gwm_elysium.pe.captions import is_compiled_prompt
from gwm_elysium.pe.compiler import compile_response
from gwm_elysium.pe.events import rewrite_event
from gwm_elysium.pe.infer import run_core_request
from gwm_elysium.pe.task_specs import FIRST_FRAME, LIVE_EDIT, SAMPLER_TASKS, TEXT, CoreRequest


def bind_inputs(request: CoreRequest) -> dict:
    """Resolve aliases and ordered media once for PE and sampling."""
    request.check()
    task_id = SAMPLER_TASKS[request.route]
    task = TASKS[task_id]
    record = {"task_id": task_id}
    if request.pictures:
        record["src_image_path"] = [str(Path(p).resolve()) for p in request.pictures]
    if request.video is not None:
        video_key = "src_video_path" if task.source_video else "control_video_path"
        record[video_key] = str(Path(request.video).resolve())
        if task.motion_control:
            record["first_frame"] = bool(request.pictures)

    return record


def compile_text(request: CoreRequest, opening: str, *, fields=None, settings=None):
    """Fold zero-time edits into the opening, leaving future cues to the sampler."""
    edit = opening.removeprefix(request.original).strip()
    request = replace(request, original=opening)
    family, mode = request.route
    if fields is None or family == LIVE_EDIT:
        return run_core_request(request, settings=settings)["model_prompt"]
    if mode == "none" and isinstance(fields, dict):
        fields = {"overall_soundscape": "N/A", "non_diegetic_music": "N/A", **fields}
    if edit and isinstance(fields, dict):
        key = "continuation" if family in (TEXT, FIRST_FRAME) else "detailed_description"
        if isinstance(fields.get(key), str) and fields[key].strip():
            fields = {**fields, key: fields[key].rstrip() + " " + edit}
    text, errors = compile_response(request, fields)
    if errors:
        raise ValueError("Invalid response fields: " + " / ".join(errors))
    return text


def rewrite_updates(opening, updates, segments, audio_mode, settings):
    """Rewrite only released instructions. Keep exact speech and playback controls intact."""
    history = []
    for update, segment in zip(updates, segments, strict=True):
        raw = update["prompt"]
        verbatim = "<d>" in raw or raw.startswith("Visitor:") or any(c.channel == "speech" for c in segment.cues)
        if not verbatim and not is_compiled_prompt(raw):
            update["prompt"] = rewrite_event(opening, raw, released=history, audio_mode=audio_mode, settings=settings)
        history.append(raw)
