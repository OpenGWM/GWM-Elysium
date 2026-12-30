"""GWM-Elysium-v1 local fast path and shared verification of section order and media labels."""

import re

from .language import SECTION_ORDER, caption_prose, clean_field
from .prompts import PROMPTS
from .task_specs import (
    FIRST_FRAME,
    LIVE_EDIT,
    PLACEHOLDER,
    PROXY,
    REFERENCE_EDIT,
    REFERENCE_GEN,
    REFERENCE_TASKS,
    TASKS,
    TEXT,
)

CAPTION_FORMAT = "\n\n".join(f"{key}:\n{{{key}}}" for key in SECTION_ORDER)
HEADERS = re.compile(r"^(" + "|".join(SECTION_ORDER) + r"):$", re.MULTILINE)
LABEL = re.compile(r"<(Picture|Video|Subject) ([1-9][0-9]*)>")
LABEL_LIKE = re.compile(r"<\s*/?\s*(?:picture|video|subject)", re.IGNORECASE)
GEN_PREFIX = "[reference generation]"
EDIT_PREFIX = "[video editing + reference generation] The target video is an edited version of <Video 1>."
REFERENCE_PREFIXES = {REFERENCE_GEN: GEN_PREFIX, REFERENCE_EDIT: EDIT_PREFIX}
PROXY_PREFIX = "[reference generation] The target video follows the frame-by-frame structure and motion of <Video 1>."
KEYFRAME_PREFIX = (
    "[keyframe completion + reference generation] The target video begins from <Picture 1> "
    "and follows the frame-by-frame structure and motion of <Video 1>."
)
TAG = re.compile(
    r"\[\s*(?:video\s+editing|(?:(?:video\s+editing|keyframe\s+completion)\s*\+\s*)?"
    r"reference\s+generation)\s*\]",
    re.IGNORECASE,
)
EDIT_SENTENCE = re.compile(r"The\s+target\s+video\s+is\s+an\s+edited\s+version\s+of\s+<Video 1>", re.IGNORECASE)
PROXY_SENTENCE = re.compile(
    r"The\s+target\s+video\s+(?:begins\s+from\s+<Picture 1>\s+and\s+)?"
    r"follows\s+the\s+frame-by-frame\s+structure\s+and\s+motion\s+of\s+<Video 1>",
    re.IGNORECASE,
)
SHOT = re.compile(r"\[\s*shot\s+\w+\s*\]", re.IGNORECASE)
OPENING_SHOT = re.compile(r"(?<!\w)\[Shot 1\](?!\w)")
ABSENCE_MARKER = re.compile(r"(?:n(?:\s*/)?\s*a|none|null)[\s.!?,;:]*", re.IGNORECASE)
SIX_SECTION_TASKS = frozenset(TASKS) - {LIVE_EDIT}
ANCHOR = "[Shot 1] The shot begins from <Picture 1>."
TEMPLATE = (PROMPTS / "v2v_template.md").read_text(encoding="utf-8")
NO_SUBJECTS = "No supplied reference subjects."
NO_MEDIA = "No reference media."


def is_compiled_prompt(text: str) -> bool:
    """Recognize both exact edit templates and six-section prompts during playback."""
    stripped = text.lstrip()
    return stripped.startswith("subject_definitions:") and (
        "edit_instruction:" in stripped or "detailed_description:" in stripped
    )


def strip_prefixes(summary, sentence=None):
    """Models occasionally echo the task label supplied by the compiler."""
    while match := TAG.match(summary) or (sentence and sentence.match(summary)):
        summary = re.sub(r"^[\s.,;:!]+", "", summary[match.end() :])
    return clean_field(summary, "summary")


def check_keys(fields, expected):
    if not isinstance(fields, dict) or set(fields) != set(expected):
        raise ValueError("Expected exactly these keys: " + ", ".join(expected))


def label_errors(sections, task, pictures, subjects):
    """Check complete, contiguous labels and their assignment to supplied media."""
    definitions = sections["subject_definitions"]
    text = "\n".join(sections.values())
    if LABEL_LIKE.search(LABEL.sub("", text)):
        yield "Malformed reference label"

    defined = {match[0] for match in LABEL.finditer(definitions)}
    used = {match[0] for match in LABEL.finditer(text)}
    if subjects is None:
        subjects = sum(label.startswith("<Subject ") for label in defined)
    if bool(subjects) != (task in REFERENCE_TASKS):
        yield "Only reference-guided tasks require subjects"

    picture_ids = {f"<Picture {i}>" for i in range(1, pictures + 1)}
    subject_ids = {f"<Subject {i}>" for i in range(1, subjects + 1)}
    video_ids = {"<Video 1>"} if TASKS[task].video_role else set()
    if used != defined or defined != picture_ids | subject_ids | video_ids:
        yield "Use only supplied media labels and define every reference"
    if task not in REFERENCE_TASKS:
        return

    bound = set()
    for sid in sorted(subject_ids):
        lines = [line for line in definitions.splitlines() if line.startswith(sid + " ")]
        refs = {m[0] for line in lines for m in LABEL.finditer(line) if m[1] == "Picture"}
        if len(lines) != 1 or not refs:
            yield f"{sid} needs one definition with picture references"
        bound.update(refs)
        for key in ("summary", "detailed_description"):
            if sid not in sections[key]:
                yield f"Insert the literal tag ({sid}) after the first mention of this subject in {key}."
    if bound != picture_ids:
        yield "Every picture must be assigned to a subject"


def caption_errors(sections, task, pictures, subjects):
    """Keep the shared prose checks independent of sampler audio settings."""
    summary, detail = sections["summary"], sections["detailed_description"]
    if not 20 <= len(detail.split()) <= 800:
        yield "detailed_description must contain 20 to 800 words"
    for key in SECTION_ORDER[-2:]:
        if sections[key] != "N/A" and ABSENCE_MARKER.fullmatch(sections[key]):
            yield f"Use N/A for an absent {key} layer"
    yield from label_errors(sections, task, pictures, subjects)

    if task == TEXT:
        if sections["subject_definitions"] != NO_SUBJECTS or sections["retention_analysis"] != NO_MEDIA:
            yield "Incorrect no-reference declarations"
    elif task == FIRST_FRAME:
        if not detail.startswith(ANCHOR) or SHOT.findall(summary + "\n" + detail) != ["[Shot 1]"]:
            yield "Use exactly one opening frame sentence and no other shot markers"
    elif len(TAG.findall(summary)) != 1:
        yield "Expected exactly one summary task prefix"

    if task == PROXY:
        prefix = KEYFRAME_PREFIX if pictures else PROXY_PREFIX
        if not summary.startswith(prefix + " ") or len(PROXY_SENTENCE.findall(summary)) != 1:
            yield "Expected the canonical proxy relationship exactly once"
        if pictures and caption_prose(detail).count(ANCHOR) != 1:
            yield "Expected exactly one proxy first frame anchor"
    elif task in REFERENCE_TASKS:
        prefix = REFERENCE_PREFIXES[task]
        if not summary.startswith(prefix + " "):
            yield f"Expected summary prefix {prefix}"
        if re.search(r"<(?:Picture|Video) ", summary.removeprefix(prefix) + "\n" + detail):
            yield "No picture or video labels in the caption fields"
        if task == REFERENCE_EDIT and len(EDIT_SENTENCE.findall(summary)) != 1:
            yield "Expected the editing relationship exactly once"


def validate_six_section_text(text: str, *, task: str, num_pictures=None, num_subjects=None) -> list[str]:
    """Validate a caller-provided caption or a freshly compiled response."""
    if task not in SIX_SECTION_TASKS:
        return ["Unknown six-section task"]
    spec = TASKS[task]
    if num_pictures is None:
        num_pictures = spec.min_pictures
    try:
        spec.check_pictures(num_pictures)
        parts = HEADERS.split(text)
        if parts[0] or tuple(parts[1::2]) != SECTION_ORDER:
            return ["Expected exact six-section order with no leading content"]
        sections = {k: clean_field(v, k) for k, v in zip(SECTION_ORDER, parts[2::2], strict=True)}
    except ValueError as exc:
        return [str(exc)]
    return list(caption_errors(sections, task, num_pictures, num_subjects))


def compile_live_edit_template(instruction: str) -> str:
    """Preserve the template's exact whitespace, including its leading newline."""
    instruction = clean_field(instruction, "Edit instruction")
    if PLACEHOLDER in instruction:
        raise ValueError(f"Edit instruction must not contain {PLACEHOLDER}")
    return TEMPLATE.replace(PLACEHOLDER, instruction)


def live_instruction(text: str) -> str:
    """Recover an instruction only when it round-trips through the exact local template."""
    start, end = TEMPLATE.split(PLACEHOLDER)
    instruction = text[len(start) : -len(end)]
    if compile_live_edit_template(instruction) != text:
        raise ValueError("Expected the exact live_video_editing template")
    return instruction


def extend_opening(opening: str, update: str) -> str:
    """Merge a zero-time edit into the instruction without corrupting section boundaries."""
    if is_compiled_prompt(update):
        raise ValueError("A zero-time edit must be an instruction, not a complete specification")
    if not is_compiled_prompt(opening):
        return opening + "\n" + update
    if "edit_instruction:" not in opening:
        raise ValueError("Merge the zero-time edit into the original instruction before planning a six-section opening")
    return compile_live_edit_template(live_instruction(opening) + "\n" + update)


def validate_official_prompt(text: str, task: str, num_pictures: int = 0) -> list[str]:
    if not isinstance(text, str):
        return ["Prompt must be a string"]
    if task != LIVE_EDIT:
        return validate_six_section_text(text, task=task, num_pictures=num_pictures)
    try:
        TASKS[LIVE_EDIT].check_pictures(num_pictures)
        live_instruction(text)
    except ValueError as exc:
        return [str(exc)]
    return []
