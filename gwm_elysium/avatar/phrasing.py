"""Expand chat gestures and split generated speech into short clips."""

import re
from collections.abc import Iterator

ACTIONS = {
    "wave": "She waves at the camera with a bright smile",
    "heart_hands": "She makes a heart shape with both hands and smiles",
    "finger_heart": "She makes a small finger heart near her cheek and smiles",
    "blow_kiss": "She blows a kiss to the camera",
    "tilt_head_smile": "She tilts her head and grins playfully at the camera",
    "nod_smile": "She nods warmly and smiles at the camera",
    "laugh": "She laughs happily, her shoulders shaking a little",
    "giggle_cover_mouth": "She giggles and covers her mouth with one hand",
    "shy_cover_face": "She covers part of her face with both hands, shy and smiling",
    "wink": "She winks at the camera with a playful smile",
    "pout": "She pouts her lips cutely at the camera",
    "lean_closer": "She leans closer to the camera with a curious smile",
    "lean_back": "She leans back slightly and smiles",
    "thumbs_up": "She gives the camera a thumbs-up and smiles",
    "peace_sign": "She makes a peace sign next to her face and smiles",
    "clap": "She claps her hands happily",
    "point_camera": "She points at the camera with a smile",
    "point_behind": "She points over her shoulder at something behind her",
    "hold_drink": "She lifts a drink cup up to the camera to show it",
    "sip_drink": "She takes a small sip from a drink cup and smiles",
    "touch_hair": "She tucks a strand of hair behind her ear and smiles",
    "rest_chin": "She rests her chin on her hand and looks at the camera",
    "think": "She looks up thoughtfully, finger on her chin",
    "surprised": "She widens her eyes in surprise, hand over her mouth",
    "shrug": "She shrugs lightly with a smile",
    "shake_head": "She shakes her head gently with a smile",
    "sway": "She sways gently from side to side",
    "dance": "She dances on the spot, moving her shoulders, arms and hips in a smooth, lively routine",
    "spin": "She turns around once in a full circle and faces the camera again",
    "stretch": "She stretches her arms up and yawns softly",
    "wave_bye": "She waves goodbye to the camera with both hands",
    "bow": "She bows her head slightly in thanks and smiles",
    "fist_cheer": "She raises a fist and cheers excitedly",
    "look_around": "She glances around and then back at the camera",
    "sing": "She sings softly, swaying her head with the melody",
}
# Multi-clip dances and close-up movements need an explicit request.
ACTION_IDS = tuple(key for key in ACTIONS if key not in {"dance", "lean_closer"})
CJK = re.compile(r"[\u3400-\u9fff]")
# Match the browser's 14 UTF-16 code units, including emoji in mixed replies.
LINE_BYTES = 14 * 2
END = r"[。！？!?～~]"
TRAILING_PUNCTUATION = tuple("，。！？～")
SENTENCE_BREAK = re.compile(rf"(?<={END})|(?<!{END})\s+")


def action_of(value: str) -> str:
    """Accept a known gesture, a full sentence, or a custom verb phrase."""
    value = str(value or "").strip()
    if "<d>" in value or "</d>" in value:
        raise ValueError("Expected a plain gesture")
    if value in ACTIONS:
        return ACTIONS[value]

    custom = value.lower().startswith("custom:")
    text = value.partition(":")[2].strip() if custom else value
    if text and not CJK.search(text):
        if re.match(r"^(she|he|they|the|a|an)\s", text, re.IGNORECASE):
            return text
        if custom:
            return "She " + text[0].lower() + text[1:]
    return ACTIONS["nod_smile"]


def chinese_phrases(lines: list[str]) -> Iterator[str]:
    for line in lines:
        for sentence in SENTENCE_BREAK.split(line):
            if len(sentence.encode("utf-16-le")) > LINE_BYTES:
                yield from re.split(r"(?<=[，、,；;])", sentence)
            else:
                yield sentence


def is_chinese(language: str) -> bool:
    return language.lower().split("-")[0] in {"chinese", "zh", "mandarin", "中文"}


def split_lines(raw: str | list[str], *, language: str) -> list[str]:
    """Remove stage directions and group Chinese phrases to fit a four-second clip."""
    lines = [raw] if isinstance(raw, str) else raw
    if not isinstance(lines, list) or not all(isinstance(s, str) and "<d>" not in s and "</d>" not in s for s in lines):
        raise ValueError("Expected plain spoken lines")
    speech = [re.sub(r"[（(].*?[)）]", "", line) for line in lines if line]
    if not is_chinese(language):
        sentences = (s.strip() for line in speech for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])", line))
        return [s for s in sentences if s][:3]

    clips: list[str] = []
    for phrase in chinese_phrases(speech):
        phrase = phrase.strip()
        if not CJK.search(phrase):
            continue
        if clips and len((clips[-1] + phrase).encode("utf-16-le")) <= LINE_BYTES:
            joiner = "" if clips[-1].endswith(TRAILING_PUNCTUATION) else "，"
            clips[-1] += joiner + phrase
        else:
            clips.append(phrase)
    return clips[:3]
