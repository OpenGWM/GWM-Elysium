"""Dialogue and action planning for a conversational avatar."""

import json
import re
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, replace

from gwm_elysium.harness import Turn
from gwm_elysium.pe.api_client import Settings

from .chat import completion, reply_lines
from .phrasing import ACTION_IDS, CJK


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


DIALOGUE = """Answer the visitor directly in character, using the supplied facts for personal details.
The history contains only what the visitor heard. A reply may have been interrupted.
Use the requested language. Write one or two short sentences (15 to 30 characters in Chinese).
Do not include stage directions, captions, dialogue tags, emojis or speaker labels.
Return only JSON in this order: {"a": "gesture ID", "d": ["first sentence", "second sentence"]}.
Choose a single gesture ID, or write "custom:" followed by a short English movement.
Gesture IDs: """ + ", ".join(ACTION_IDS)

DIRECTION = """Rewrite the viewer instruction for a video model. Output exactly two lines, English only.
Line 1: One sentence of at most 25 words describing the visible action or camera move.
Line 2: One sentence of at most 15 words describing ambient and action sounds.
Never mention voices, speech or silence."""

# The dialogue model shares a GPU with the renderer. Serialize model calls, not video playback.
DIALOGUE_QUEUE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatar-chat")


def turn_settings(settings: Settings, *, max_tokens: int, timeout: float) -> Settings:
    return replace(
        settings,
        max_tokens=max_tokens if settings.max_tokens == Settings.max_tokens else settings.max_tokens,
        timeout=timeout if settings.timeout == Settings.timeout else settings.timeout,
    )


def stream_reply(
    persona: Persona,
    visitor: str,
    settings: Settings,
    *,
    history: tuple[Turn, ...] = (),
    duration_ms: int = 4000,
    first_only: bool = False,
) -> Iterator[Performance]:
    """Start rendering the first sentence while the dialogue model finishes the turn."""
    context = {
        "facts": persona.facts,
        "language": persona.language,
        "seconds": duration_ms / 1000,
        "setting": persona.setting,
        "history": [{"visitor": t.user, "heard": t.heard, "interrupted": t.interrupted} for t in history[-3:]],
        "visitor": visitor,
    }
    messages = [
        {"role": "system", "content": persona.role + "\n" + DIALOGUE},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ]
    cfg = turn_settings(settings, max_tokens=110, timeout=5)
    yield from stream_lines(cfg, messages, persona.language, first_only)


def stream_lines(cfg: Settings, messages: list, language: str, first_only: bool = False) -> Iterator[Performance]:
    """Release the first line while the chat worker collects the rest of this turn."""
    first: Future[Performance] = Future()

    def collect():
        with closing(reply_lines(cfg, messages, language)) as lines:
            head = Performance(*next(lines))
            if first_only:
                return [head]
            first.set_result(head)
            return [Performance(*item) for item in lines]

    rest = DIALOGUE_QUEUE.submit(collect)
    wait((first, rest), return_when=FIRST_COMPLETED)
    if first.done():
        yield first.result()
    yield from rest.result()


def plan_reply(
    persona: Persona,
    visitor: str,
    settings: Settings,
    *,
    history: tuple[Turn, ...] = (),
    duration_ms: int = 4000,
) -> Performance:
    """Plan a single clip and release the chat stream at the first playable line."""
    parts = stream_reply(persona, visitor, settings, history=history, duration_ms=duration_ms, first_only=True)
    return next(parts)


def rewrite_action(persona: Persona, part: Performance, settings: Settings) -> Performance:
    """The direction model never receives the dialogue or the portrait."""
    context = {"setting": persona.setting, "direction": part.action}
    messages = [
        {"role": "system", "content": DIRECTION},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ]
    cfg = turn_settings(settings, max_tokens=90, timeout=4)
    raw = "".join(completion(cfg, messages, dialogue=False)).strip()
    lines = [
        re.sub(r"^line \d:\s*", "", line.strip(), flags=re.IGNORECASE) for line in raw.splitlines() if line.strip()
    ]
    if not lines or not lines[0] or CJK.search(" ".join(lines[:2])) or "<d>" in raw or "</d>" in raw:
        raise ValueError("Expected an English action and ambient sounds")
    return replace(part, action=lines[0], ambience=lines[1] if len(lines) > 1 else part.ambience)


def speech_cue(persona: Persona, line: str, *, speaker: str = "the person from <Picture 1>") -> str:
    return (
        f"At 00:00.000, {speaker} (S1), who has {persona.voice}, "
        f"immediately begins speaking and says: <d>[{persona.language}] {line}</d>"
    )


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
        body = f"{speech_cue(persona, part.line)} {action}"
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
