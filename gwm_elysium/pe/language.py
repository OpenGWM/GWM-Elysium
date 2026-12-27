"""Keep quoted signs and dialogue intact when checking shot markers and sound cues."""

import re

SECTION_ORDER = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
HEADER = re.compile(
    r"\b(?:" + "|".join(SECTION_ORDER + ("edit_instruction",)).replace("_", "[ _-]") + r")\s*:|^\s*#{1,6}\s",
    re.IGNORECASE | re.MULTILINE,
)
FENCE = re.compile(r"```|~~~")


def clean_field(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if FENCE.search(value) or HEADER.search(value):
        raise ValueError(f"{field} must not contain fences or section headers")
    return value.strip()


QUOTED = (
    r"""(?:"[^"\n]*"|“[^”\n]*”|"""
    r"'(?:[^'\n]|(?<=\w)'(?=\w)|(?<=[sS])'(?=\s+\S))*'(?!\w)|"
    r"‘(?:[^‘’\n]|(?<=\w)’(?=\w)|(?<=[sS])’(?=\s+\S))*’(?!\w))"
)
SIGNAGE = re.compile(
    r"""\b(?:sign|text|reads?|reading|lettering|caption|banner|label|balloon|bubble|comic|"""
    r"""display|screen|neon|logo|stamp|billboard|inscription)\b\s*"""
    r"""(?:(?:that\s+)?(?:reads?|reading|says?|shows?|displays?)\s*)?[:,=-]?\s*""" + QUOTED,
    re.IGNORECASE,
)
DIALOGUE_SPAN = re.compile(r"<d>.*?</d>", re.IGNORECASE | re.DOTALL)


def caption_prose(text: str) -> str:
    """Mask speech and lettering without shifting offsets in the original caption."""

    def mask(match):
        return " " * len(match[0])

    return SIGNAGE.sub(mask, DIALOGUE_SPAN.sub(mask, text))


VISUAL_NOUN = re.compile(
    r"\b(?:music[ -](?:videos?|box(?:es)?|stands?|notes?|sheets?)|sheet music|"
    r"sound[ -]waves?|(?:audio|sound)[ -]waveforms?|dialogue[ -](?:bubbles?|balloons?))\b",
    re.IGNORECASE,
)
DIALOGUE = re.compile(r"<\s*/?d\s*>", re.IGNORECASE)
AUDIO_EDIT = re.compile(
    r"\b(?:add|insert|overlay|apply|play|mute|remove|replace|change|boost|lower|fade|mix)\s+"
    r"(?:[\w'-]+\s+){0,3}(?:music|audio|sounds?|voices?|narration|soundtrack|score|"
    r"dialogue|songs?|melod(?:y|ies))\b",
    re.IGNORECASE,
)
PRODUCTION = re.compile(
    r"\b(?:soundscape|soundtrack|voice-?over|background score|background music|audio track|"
    r"music track|sound effects?|sfx|audible|audibly|inaudible|narrator|narration|"
    r"spoken dialogue|plays? music|music plays?|loud music)\b",
    re.IGNORECASE,
)
CUES = re.compile(
    r"\b(?:sounds?|audio|voices?|speak(?:s|ing)?|dialogue|conversation|whisper(?:s|ing)?|"
    r"shout(?:s|ing)?|sing(?:s|ing)?|music|melody|songs?|ambient(?=\s*(?:[.,!?;:]|$))|applause|laughter|"
    r"sirens?|thunder|chirp(?:s|ing)?|hum(?:s|ming)?|buzz(?:es|ing)?|hiss(?:es|ing)?)\b",
    re.IGNORECASE,
)


def has_audio_cue(text):
    """Find audible cues in timed edits, excluding printed labels and visual phrases."""
    prose = VISUAL_NOUN.sub(" ", SIGNAGE.sub(" ", text))
    return bool(DIALOGUE.search(text) or PRODUCTION.search(prose) or AUDIO_EDIT.search(prose) or CUES.search(prose))
