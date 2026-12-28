"""Deterministic verifier for GWM-Elysium-v1 conditioning specifications."""

import json
import re

from .bindings import check_bindings
from .captions import (
    ANCHOR,
    CAPTION_FORMAT,
    EDIT_SENTENCE,
    KEYFRAME_PREFIX,
    LABEL_LIKE,
    NO_MEDIA,
    NO_SUBJECTS,
    OPENING_SHOT,
    PROXY_PREFIX,
    PROXY_SENTENCE,
    REFERENCE_PREFIXES,
    check_keys,
    clean_field,
    strip_prefixes,
    validate_six_section_text,
)
from .language import caption_prose
from .task_specs import FIRST_FRAME, PROXY, REFERENCE_EDIT, TEXT, CoreRequest, schema

# A trailing block must never start inside a JSON string and span a later block.
THINK_BLOCK = r"<think>(?:(?!</?think>).)*</think>\s*"
THINKING = re.compile(rf"^(?:{THINK_BLOCK})+|(?:{THINK_BLOCK})+\Z", re.IGNORECASE | re.DOTALL)


def strip_thinking(raw: str) -> str:
    return THINKING.sub("", raw.strip()).strip()


def extract_json_object(raw: str) -> dict:
    def unique(pairs):
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise ValueError("Duplicate JSON keys")
        return obj

    text = strip_thinking(raw)
    if not text.startswith("{"):
        raise ValueError("Expected a single JSON object")
    return json.loads(text, object_pairs_hook=unique)


OPERATIONS = {
    "replacement": "replace {target} in <Video 1> with {subject}, retaining its staging and motion",
    "identity_reference": "preserve the referenced appearance of {subject} in the described action",
    "attribute_transfer": "transfer only the specified visual attributes of {subject} to the described target",
}


def describe_subjects(records, editing, num_pictures, bindings=()):
    targets = check_bindings(records, bindings, num_pictures, editing=editing)
    definitions, retention = [], []
    if editing:
        definitions.append("<Video 1> is the source video to be edited.")
        retention.append(
            "<Video 1>: source_edit - apply only the specified changes, preserving "
            "all unspecified regions, motion, timing, camera, and attributes."
        )
    for record in records:
        sid, op = record["id"], record["operation"]
        refs = ", ".join(record["references"])
        definitions.append(f"{sid} is the {record['type']} shown in {refs}.")

        target = targets.get(sid)
        if op == "replacement":
            target = target or record["source_target"]
        if target:
            target = clean_field(target, "target")
            if LABEL_LIKE.search(target) or len(target.splitlines()) != 1:
                raise ValueError(f"Invalid target for {sid}")
        instruction = OPERATIONS[op].format(subject=sid, target=target)
        if target and op != "replacement":
            instruction += f". Target: {target}"
        retention.append(f"{sid}: {op} - {instruction}.")
    return definitions, retention


def describe_motion_control(summary, detail, anchored):
    definitions = ["<Video 1> is the structural control for layout, geometry, motion and camera."]
    retention = [
        (
            "<Video 1>: attribute_transfer - follow the frame-by-frame geometry, timing, "
            "motion and camera while using the target appearance."
        )
    ]
    prefix = PROXY_PREFIX
    if anchored:
        definitions.append("<Picture 1> is the target first frame of [Shot 1].")
        retention.append("<Picture 1>: fully_preserved - retain opening composition, materials, colors and lighting.")
        prefix = KEYFRAME_PREFIX
        prose = caption_prose(detail)
        if ANCHOR not in prose:
            marker = OPENING_SHOT.search(prose)
            if marker:
                detail = detail[: marker.start()] + ANCHOR + detail[marker.end() :]
            else:
                detail = ANCHOR + "\n" + detail
    summary = strip_prefixes(summary, PROXY_SENTENCE)
    return definitions, retention, prefix + " " + summary, detail


def visual_sections(request: CoreRequest, fields: dict):
    """Build the visual sections from task-specific model fields."""
    task, _ = request.route
    pictures = len(request.pictures)
    summary = clean_field(fields["summary"], "summary")
    if task in (TEXT, FIRST_FRAME):
        continuation = clean_field(fields["continuation"], "continuation")
        detail = continuation if continuation.startswith(summary) else summary + " " + continuation
        if task == TEXT:
            return [NO_SUBJECTS], [NO_MEDIA], summary, detail
        notes = fields["observations"]
        if not isinstance(notes, list) or not notes:
            raise ValueError("observations must be a non-empty list")
        for note in notes:
            clean_field(note, "observations")
        definition = "<Picture 1> is the target first frame of [Shot 1]."
        retention = (
            "<Picture 1>: fully_preserved - preserve the entire supplied opening frame "
            "and continue with the described motion."
        )
        return [definition], [retention], summary, ANCHOR + "\n" + detail

    detail = clean_field(fields["detailed_description"], "detailed_description")
    if task == PROXY:
        return describe_motion_control(summary, detail, pictures)

    editing = task == REFERENCE_EDIT
    definitions, retention = describe_subjects(fields["subjects"], editing, pictures, request.bindings)
    summary = strip_prefixes(summary, EDIT_SENTENCE if editing else None)
    return definitions, retention, REFERENCE_PREFIXES[task] + " " + summary, detail


def compile_response(request: CoreRequest, fields: dict) -> tuple[str, list[str]]:
    """Assemble the conditioning specification and return diagnostics for plan revision."""
    task, _ = request.route
    count = len(request.pictures)
    try:
        check_keys(fields, schema(task, count))
        definitions, retention, summary, detail = visual_sections(request, fields)
        text = CAPTION_FORMAT.format(
            subject_definitions="\n".join(definitions),
            summary=summary,
            retention_analysis="\n".join(retention),
            detailed_description=detail,
            overall_soundscape=clean_field(fields["overall_soundscape"], "overall_soundscape"),
            non_diegetic_music=clean_field(fields["non_diegetic_music"], "non_diegetic_music"),
        )
    except ValueError as exc:
        return "", [str(exc)]

    errors = validate_six_section_text(
        text, task=task, num_pictures=count, num_subjects=len(fields.get("subjects", []))
    )
    return text, errors
