"""Dialogue planning and prompt enhancement for a single on-camera speaker."""

import json
from dataclasses import dataclass, replace

from gwm_elysium.harness import Turn
from gwm_elysium.pe.api_client import Settings, call_chat
from gwm_elysium.pe.compiler import extract_json_object


@dataclass(frozen=True)
class Persona:
    role: str = "You are a friendly host speaking with one visitor."
    facts: tuple[str, ...] = ()
    language: str = "Chinese"
    voice: str = "a warm, clear voice at a conversational pace"
    setting: str = "Keep the setting, lighting and framing of the opening image."


@dataclass(frozen=True)
class Performance:
    """An empty line is a listening shot. Spoken words are already final."""

    line: str = ""
    action: str = ""
    ambience: str = "Soft room tone."


DIALOGUE = """Answer the visitor directly in character. Use the supplied facts for personal details.
The history contains only what the visitor heard. A reply may have been interrupted.
Write one short spoken line that fits the clip, with no stage directions.
Return a JSON object with two strings. "line" is exactly what to say in the requested
language. "action" is one simultaneous, visible gesture in English, in the present tense.
Do not include speaker labels, dialogue tags or captions."""

DIRECTION = """Turn the direction into a concrete action for a single portrait video.
Return a JSON object with two English strings. "action" describes one visible gesture
or camera movement in at most 25 words. "ambience" describes its environmental sounds
in at most 15 words. Omit voices, dialogue and music. Keep the existing setting."""


def model_reply(settings: Settings, system: str, context: dict, keys: tuple[str, str]) -> tuple[str, str]:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ]
    raw, _ = call_chat(settings, messages, temperature=0.3)
    data = extract_json_object(raw)
    for key in keys:
        field = data.get(key)
        if not isinstance(field, str) or not field.strip() or "<d>" in field or "</d>" in field:
            raise ValueError(f"Avatar model must return plain text for {key}")
    return data[keys[0]], data[keys[1]]


def plan_reply(
    persona: Persona,
    visitor: str,
    settings: Settings,
    *,
    history: tuple[Turn, ...] = (),
    duration_ms: int = 4000,
) -> Performance:
    context = {
        "facts": persona.facts,
        "language": persona.language,
        "seconds": duration_ms / 1000,
        "setting": persona.setting,
        "history": [{"visitor": t.user, "heard": t.heard, "interrupted": t.interrupted} for t in history[-3:]],
        "visitor": visitor,
    }
    line, action = model_reply(settings, persona.role + "\n" + DIALOGUE, context, ("line", "action"))
    return Performance(line, action)


def rewrite_action(persona: Persona, part: Performance, settings: Settings) -> Performance:
    """The direction model never receives the dialogue or the portrait."""
    action, ambience = model_reply(
        settings, DIRECTION, {"setting": persona.setting, "direction": part.action}, ("action", "ambience")
    )
    return replace(part, action=action, ambience=ambience)


def compile_prompt(persona: Persona, part: Performance, *, identity_reference: bool = False) -> str:
    """The first image sets the opening pose. Only Ref2VA gets a separate identity portrait."""
    opening = (
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    )
    sections = [opening]
    if identity_reference:
        sections.append(
            "subject_definitions:\n<Subject 1> is the person in <Picture 2>. Preserve their exact appearance."
        )

    if part.line:
        action = part.action or "The speaker makes a subtle gesture while speaking."
        body = (
            f"At 00:00.000, the person from <Picture 1> (S1), who has {persona.voice}, "
            f"immediately begins speaking and says: <d>[{persona.language}] {part.line}</d> {action}"
        )
    else:
        action = part.action or "The speaker listens attentively and nods gently."
        body = f"{action} Their lips stay closed. They do not speak."

    sections.extend(
        [
            (
                "integrated_multimodal_description: [Shot 1] One continuous shot, continuing seamlessly from "
                f"<Picture 1>. {persona.setting} {body} No subtitles or on-screen text."
            ),
            f"overall_soundscape: {part.ambience}",
            "non_diegetic_music: N/A",
        ]
    )
    return "\n\n".join(sections)
