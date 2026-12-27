"""Read StreamEval v1 public inputs for offline replay, without importing its judges."""

from __future__ import annotations

import json
from collections.abc import Mapping
from operator import attrgetter

from .timeline import Cue, Reference, Timeline

CONVERSATION = "{persona}\nKnown facts: {known_facts}\nListen until addressed, then answer in character."
# Each opening reads only the fields defined for its input profile.
PROFILES = {
    "general_text_to_video": ("t2v", "{prompt}"),
    "general_image_text_to_video": ("ti2v", "{prompt}"),
    "edit_instruction": ("general_v2v", "Edit the source video. Preserve all unaffected regions and motion."),
    "edit_reference_v1_preloaded_a": ("multiref_video_edit", "{reference[scope]}"),
    "conversation_text": ("ti2va", CONVERSATION),
    "conversation_audio": ("ti2va", CONVERSATION),
    "avatar_performance_audio": ("ti2va", "{rendering_context}"),
}
TEXT_FIELDS = {
    "user_prompt": "text",
    "text_control": "text",
    "camera_control": "text",
    "reference_update": "instruction",
    "reference_control": "scope",
}
AUDIO_PROMPTS = {"user_audio": "{text}", "speech_audio": "Say exactly once: <d>{text}</d>"}


def update_references(current: tuple[Reference, ...], change: dict) -> tuple[Reference, ...]:
    """Apply a slot update without changing the bindings of earlier events."""
    if change.get("type") == "reference_update":
        return (Reference("image_0", change["asset_id"]),)
    operation = change["operation"]
    if operation not in {"reset", "set", "patch", "remove"}:
        raise ValueError(f"Unknown reference operation {operation!r}")
    slots = {} if operation in {"set", "reset"} else {ref.slot: ref for ref in current}
    for name in change["remove"]:
        slots.pop(name, None)
    for item in change["references"]:
        ref = Reference(item["target_slot"], item["asset_id"], item["scope"])
        slots[ref.slot] = ref
    return tuple(slots.values())


def read_transcript(event: dict, receipts: Mapping[str, dict]) -> tuple[int, str]:
    """A recording cannot condition a frame until the transcript is available."""
    key = event["event_id"]
    receipt = receipts.get(key)
    if not receipt:
        raise ValueError(f"{key}: supply a transcript and recorded audio timing")
    start = event["release"].get("at_ms", receipt.get("released_ms"))
    end, ready = receipt.get("audio_end_ms"), receipt.get("ready_ms")
    if not (type(start) is int and type(end) is int and type(ready) is int and 0 <= start < end <= ready):
        raise ValueError(f"{key}: invalid or missing release, audio end or ASR completion time")
    if receipt.get("asset_id") != event["payload"]["asset_id"] or not receipt["text"].strip():
        raise ValueError(f"{key}: missing transcript or audio asset mismatch")
    return ready, AUDIO_PROMPTS[event["payload"]["type"]].format(text=receipt["text"])


def from_case(case: dict, *, receipts: Mapping[str, dict] | None = None) -> Timeline:
    """Build an offline timeline using only the public initialization and released events."""
    profile, init = case["input_profile"], case["initialization"]
    if profile not in PROFILES:
        raise ValueError(f"Unknown StreamEval input profile {profile!r}")
    task, template = PROFILES[profile]
    conversation = profile.startswith("conversation_")
    if conversation:
        facts = json.dumps(init["known_facts"], ensure_ascii=False, sort_keys=True)
        opening = template.format(persona=init["persona"], known_facts=facts)
    else:
        opening = template.format_map(init)

    if task == "multiref_video_edit":
        initial_refs = update_references((), init["reference"])
    else:
        images = init["reference_asset_ids"] if task in {"ti2v", "t2v"} else ()
        initial_refs = tuple(Reference(f"image_{i}", asset) for i, asset in enumerate(images))
        if task == "ti2va":
            initial_refs = (Reference("portrait", init["portrait_asset_id"]),)

    refs = initial_refs
    cues = []
    for event in case["events"]:
        key, payload = event["event_id"], event["payload"]
        kind = payload["type"]
        at = event["release"].get("at_ms")
        changed = None
        if kind in AUDIO_PROMPTS:
            at, text = read_transcript(event, receipts or {})
        elif kind == "action":
            text = f"{payload['phase']} {payload['action'].replace('_', ' ')}"
            if payload["duration_ms"]:
                text += f" for {payload['duration_ms']} ms"
        else:
            if kind not in TEXT_FIELDS:
                raise ValueError(f"{key}: unsupported input {kind!r}")
            text = payload[TEXT_FIELDS[kind]]
            if kind in {"reference_update", "reference_control"}:
                changed = update_references(refs, payload)

        if type(at) is not int or at < 0:
            raise ValueError(f"{key}: missing release time")
        if conversation:
            text = f"Visitor: {text}\nRespond aloud in character."
        if changed is not None:
            refs = changed
        cues.append(Cue(key, at, text, changed))

    # A transcript may arrive after the next visual cue. Preserve input order for ties.
    cues.sort(key=attrgetter("at_ms"))
    return Timeline(task, case["duration_ms"], opening, tuple(cues), initial_refs, init.get("source_video_asset_id"))
