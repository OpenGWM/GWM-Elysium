"""Plan a timed update using the released scene and an optional appearance reference."""

import json
import re
from collections.abc import Sequence
from decimal import Decimal
from functools import partial
from pathlib import Path

from . import api_client, media
from .captions import (
    CAPTION_FORMAT,
    LABEL_LIKE,
    SHOT,
    TAG,
    check_keys,
    clean_field,
    strip_prefixes,
    validate_six_section_text,
)
from .language import has_audio_cue
from .prompts import SYSTEM_PROMPT
from .task_specs import REFERENCE_GEN, CoreRequest

EVENT_SYSTEM = (
    SYSTEM_PROMPT.rstrip()
    + """

For P0 describe only the active opening. Keep idle devices and conditional controls idle. Never anticipate later releases.
For suffix_update return only the current change in 1-3 sentences, respecting the released state and requested modality.
For global_ref_update use <Picture 1> only for scoped appearance, style or identity of <Subject 1>. Never restart from it or copy its backdrop.
Preserve ongoing progress, geometry, camera and motion except for explicit changes."""
)

RULES = """Write only the current incremental change in 1-3 sentences, 5-140 words (4-140 for audio-only).
Keep the latest camera pose, relative directions and current action. When a structured
action or phase is supplied, express it and its direction explicitly. Preserve whether
it starts, continues, stops or occurs as one bounded pulse. If duration_ms is present, include
its exact numeric duration in ms or seconds, including 0 ms for an immediate stop.
For video-only describe the visible change and omit audible backstory. For audio-only
describe the audible change and identify its source without introducing any visual
action or camera move. For joint updates preserve both the visible change or continuing
scene and the synchronized sound. No headers, labels, replay or anticipation."""

SCHEMA = {"update": "..."}
REFERENCE_RULES = """Continue the current scene from the latest released state. Inspect
<Picture 1> solely for the requested subject, style or attributes. It may be an isolated
object. Ignore its backdrop, layout, pose and framing. Never use it as a first frame.
Write a standalone updated scene, preserving camera, geometry, progress, action and motion
except where explicitly changed. Apply only the current instruction, including resets,
timing and protected details. Tag the relevant subject or appearance as (<Subject 1>) in
both summary and detailed_description. No picture/video tags, new shots or replay.
Give 20-300 words of detailed_description. The compiler inserts scope and retention."""
REFERENCE_SCHEMA = {"summary": "...", "detailed_description": "..."}
CONTROL_KEYS = ("type", "action", "phase", "duration_ms", "update_modality", "visual_prompt", "audio_prompt")
EVENT_KEYS = {
    *CONTROL_KEYS,
    "interaction_type",
    "temporal_dependency",
    "depends_on",
    "prompt",
    "prompt_id",
    "activation_time_seconds",
    "at_seconds",
    "at_ms",
    "text",
    "instruction",
}
MODALITIES = {
    "video_only": "video",
    "audio_only": "audio",
    "joint_audio_video": "joint",
    "audio_video": "joint",
    "av": "joint",
}
DURATION = re.compile(r"(?<![\w.-])(\d+(?:\.\d+)?|\.\d+)[\s-]*(milliseconds?|ms|seconds?|secs?|s)\b", re.IGNORECASE)
WORD = re.compile(r"[^\W\d_]{3,}")
MOTION = re.compile(
    r"\b(?:camera (?:moves?|pans?|tilts?|zooms?|cuts?)|(?:pan|tilt|zoom|jump|walk|nod)s|"
    r"panning|tilting|zooming|jumping|walking|nodding)\b",
    re.IGNORECASE,
)
ACTION = {
    "move": r"mov\w*|walk\w*|driv\w*|travel\w*|go|goes|going",
    "turn": r"turn\w*|rotat\w*|pivot\w*",
    "strafe": r"straf\w*|sidestep\w*|slid\w*|sideways|laterally",
    "forward": r"forwards?|ahead",
    "backward": r"backwards?|back",
    "start": r"start\w*|begin\w*|initiat\w*",
    "continue": r"continu\w*|keep\w*|maintain\w*|resume\w*",
    "stop": r"stop\w*|halt\w*|ceas\w*|ends?|standstill",
}


def event_data(event: str | dict) -> str | dict:
    """Exclude unrelated case metadata and any precomputed model output."""
    if isinstance(event, str):
        return event
    return {k: v for k, v in event.items() if k in EVENT_KEYS and v is not None}


def event_controls(event: dict) -> dict:
    values = {key: event.get(key) for key in CONTROL_KEYS}
    values["type"] = values["type"] or event.get("interaction_type")
    if mode := values["update_modality"]:
        name = mode.strip().lower().replace(" ", "_").replace("-", "_")
        values["update_modality"] = MODALITIES.get(name, name)
    return {k: v for k, v in values.items() if v not in (None, "")}


def cue_terms(text):
    """Match a requested action to its ongoing form, such as swing and swinging."""
    words = WORD.findall(text.casefold())
    terms = {word.removesuffix("ing") if len(word) > 5 else word for word in words}
    return terms - {"the", "and", "with", "from", "while", "into", "for"}


def modality_errors(text: str, controls: dict, audio_mode: str | None):
    """Check explicit channels without trying to classify arbitrary sound sources."""
    mode = controls.get("update_modality")
    audible = has_audio_cue(text)
    if (audio_mode == "none" or mode == "video") and audible:
        yield "Video-only updates must describe visible changes only"
    if mode not in ("audio", "joint"):
        return

    visual = MOTION.search(re.sub(r'["“].*?["”]|<d>.*?</d>', "", text))
    if mode == "audio" and visual:
        yield "Audio-only updates must not introduce visible motion"
    sound_prompt = controls.get("audio_prompt", "")
    sound = cue_terms(sound_prompt)
    scene = cue_terms(controls.get("visual_prompt", ""))
    output = cue_terms(text)
    sound_only, scene_only = sound - scene, scene - sound
    if not audible and (
        has_audio_cue(sound_prompt) or (mode == "joint" and sound_only and output.isdisjoint(sound_only))
    ):
        yield "Include the requested audible change"
    if mode == "joint" and not visual and scene_only and output.isdisjoint(scene_only):
        yield "Include the ongoing scene or visual change as well as the sound"


def compile_update(request: CoreRequest, fields: dict, *, controls: dict) -> tuple[str, list[str]]:
    """Return an unlabelled suffix and precise feedback for the shared repair loop."""
    try:
        check_keys(fields, SCHEMA)
        text = clean_field(fields["update"], "update")
    except ValueError as exc:
        return "", [str(exc)]

    mode = controls.get("update_modality")
    minimum = 4 if mode == "audio" else 5
    errors = list(modality_errors(text, controls, request.audio_mode))
    if not minimum <= len(text.split()) <= 140 or len(re.split(r"(?<=[.!?])\s+", text)) > 3:
        errors.append(f"Use 1-3 sentences with {minimum}-140 words")
    if LABEL_LIKE.search(text) or SHOT.search(text) or TAG.match(text):
        errors.append("Omit shot, media and task labels")
    if "duration_ms" in controls:
        ms = controls["duration_ms"]
        times = {Decimal(n) * (1 if unit.lower().startswith("m") else 1000) for n, unit in DURATION.findall(text)}
        if times != {ms}:
            errors.append(f"Include the exact duration of {ms} ms with units")
    for key in ("action", "phase"):
        for word in re.findall(r"[^\W_]+", controls.get(key, "").casefold()):
            pattern = ACTION.get(word, re.escape(word) + r"\w*")
            if not re.search(rf"\b(?:{pattern})\b", text, re.IGNORECASE):
                errors.append(f"Express the requested {key} explicitly: {controls[key]}")
                break
    return text, errors


def event_message(task, request, opening, released, controls):
    rules, schema = (RULES, SCHEMA) if task == "suffix_update" else (REFERENCE_RULES, REFERENCE_SCHEMA)
    context = {"opening": opening, "released": [event_data(item) for item in released]}
    lines = [f"Task {task}, audio_mode={request.route[1]}.", rules]
    if controls:
        lines.append("Current controls: " + json.dumps(controls, ensure_ascii=False))
    lines.extend(
        [
            "Context: " + json.dumps(context, ensure_ascii=False),
            "Current instruction:",
            request.original,
            "Return only JSON with exactly this schema:",
            json.dumps(schema),
        ]
    )
    return {"type": "text", "text": "\n".join(lines)}


def rewrite_event(
    opening: str,
    event: str | dict,
    *,
    released: Sequence[str | dict] = (),
    audio_mode: str = "av",
    settings: api_client.Settings | None = None,
    max_attempts: int = 5,
) -> str:
    """Use the raw opening and previously released controls, never a future timeline."""
    current = event_data(event)
    controls = event_controls(current) if isinstance(current, dict) else {}
    mode = controls.get("update_modality")
    if mode not in (None, "audio", "video", "joint") or (audio_mode == "none" and mode in ("audio", "joint")):
        raise ValueError(f"Invalid update modality {mode!r} for audio_mode={audio_mode}")
    original = current if isinstance(current, str) else json.dumps(current, ensure_ascii=False)
    request = CoreRequest("t2va", original, audio_mode=audio_mode)
    request.check()
    message = event_message("suffix_update", request, opening, released, controls)
    text, _ = api_client.run_with_validation(
        request,
        EVENT_SYSTEM,
        [message],
        settings or api_client.Settings.load(),
        max_attempts,
        compile_fields=partial(compile_update, controls=controls),
    )
    return text


def compile_reference(request, fields):
    """A scoped reference replaces the visual description, never the initial frame."""
    try:
        check_keys(fields, REFERENCE_SCHEMA)
        summary = strip_prefixes(clean_field(fields["summary"], "summary"))
        detail = clean_field(fields["detailed_description"], "detailed_description")
    except ValueError as exc:
        return "", [str(exc)]
    text = CAPTION_FORMAT.format(
        subject_definitions="<Subject 1> is the scoped appearance or identity reference shown in <Picture 1>.",
        summary="[reference generation] " + summary,
        retention_analysis=(
            f"<Subject 1>: {request.bindings[0]['operation']} - preserve the ongoing scene, camera, geometry "
            f"and motion except for the scoped change. Apply only this instruction: {request.original}"
        ),
        detailed_description=detail,
        overall_soundscape="N/A",
        non_diegetic_music="N/A",
    )
    errors = validate_six_section_text(text, task=REFERENCE_GEN, num_pictures=1, num_subjects=1)
    if len(detail.split()) > 300:
        errors.append("Use at most 300 words for the updated description")
    if SHOT.search(summary + detail) or re.search(
        r"first[ -]frame|opening frame|restart|reset the shot", summary + detail, re.IGNORECASE
    ):
        errors.append("Preserve the ongoing scene without resetting the shot")
    return text, errors


def rewrite_reference(opening, instruction, picture, *, released=(), operation="attribute_transfer", settings=None):
    """Return a full, silent scene prompt for the active picture in a streaming renderer."""
    if operation not in ("identity_reference", "replacement", "attribute_transfer"):
        raise ValueError(f"Unknown reference operation: {operation}")
    request = CoreRequest(
        "multiref_video_gen",
        clean_field(instruction, "instruction"),
        pictures=(Path(picture),),
        bindings=[{"operation": operation}],
    )
    request.check()
    message = event_message("global_ref_update", request, opening, released, {"type": "reference_update"})
    content = [
        message,
        {"type": "text", "text": "<Picture 1>"},
        {"type": "image_url", "image_url": {"url": media.encode_image_data_url(request.pictures[0])}},
    ]
    text, _ = api_client.run_with_validation(
        request,
        EVENT_SYSTEM,
        content,
        settings or api_client.Settings.load(),
        compile_fields=compile_reference,
    )
    return text
