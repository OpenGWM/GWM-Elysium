"""Bind ordered media and plan offline prompts before sampling."""

from dataclasses import replace
from pathlib import Path

from gwm_elysium.core.tasks import TASKS
from gwm_elysium.pe import DEFAULT_PE, PE_BACKENDS
from gwm_elysium.pe.api_client import Settings
from gwm_elysium.pe.captions import is_compiled_prompt
from gwm_elysium.pe.compiler import compile_response
from gwm_elysium.pe.events import rewrite_event
from gwm_elysium.pe.infer import run_core_request
from gwm_elysium.pe.task_specs import FIRST_FRAME, LIVE_EDIT, SAMPLER_TASKS, TEXT, CoreRequest


def bind_inputs(request: CoreRequest) -> dict:
    """Resolve aliases and ordered media once for the planner and renderer."""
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


def plan_prompts(
    request: CoreRequest, record: dict, *, pe=DEFAULT_PE, event_pe=None, settings=None, fields=None, segments=None
):
    """Compile the opening once, then rewrite each edit with only the released raw context."""
    if pe not in PE_BACKENDS:
        raise ValueError(f"Unknown planner backend: {pe}")
    if event_pe not in (None, "raw", "rewrite") or (event_pe == "rewrite" and pe == "off"):
        raise ValueError("Event planning requires an enabled planner backend")

    opening = record["text"]
    family, audio_mode = request.route
    if fields is not None:
        record["text"] = compile_text(request, opening, fields=fields)
    elif pe != "off" and not is_compiled_prompt(opening):
        if family != LIVE_EDIT:
            settings = settings or Settings.load(backend=pe)
        record["text"] = compile_text(request, opening, settings=settings)

    if pe == "off" or event_pe == "raw":
        return
    history = []
    for index, update in enumerate(record.get("events", ())):
        raw = update["prompt"]
        speech = segments is not None and any(c.channel == "speech" for c in segments[index].cues)
        verbatim = "<d>" in raw or raw.startswith("Visitor:") or speech
        if not verbatim and not is_compiled_prompt(raw):
            settings = settings or Settings.load(backend=pe)
            update["prompt"] = rewrite_event(opening, raw, released=history, audio_mode=audio_mode, settings=settings)
        history.append(raw)
