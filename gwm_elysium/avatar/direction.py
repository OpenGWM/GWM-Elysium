"""Compile a portrait, a spoken turn and the visitor's props into one exhibition shot."""

import re

from .expo import CAMERA, gesture
from .pe import Performance

OPENING = (
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
)
STYLE = "Live-action, vertical smartphone video, soft flattering beauty light, natural skin texture, sharp focus, true-to-life colours"
GARMENT = re.compile(
    r"\b(jacket|coat|blazer|sweater|cardigan|jumper|hoodie|sweatshirt|shirt|blouse|t-shirt|tee|top|dress|qipao|"
    r"cheongsam|hanfu|vest|knit|pullover|pajama|pajamas|pyjamas|uniform|tracksuit|overalls|suit|parka|puffer|"
    r"windbreaker|turtleneck)s?\b",
    re.IGNORECASE,
)
CAMERA_MOVE = re.compile(
    r"\bcamera\s+(slowly\s+)?(pans|zooms|pushes|pulls|tilts|orbits|tracks|dollies|moves|swings|rises|lowers)\b"
    r"|\bzoom(s|ing)?\s+(in|out)\b|推近|拉远|镜头(移动|推|拉|摇|转|跟)",
    re.IGNORECASE,
)

PROP_ACTIONS = {
    "wear": (
        "At 00:00.000 everything she wears on her upper body, including any jacket or outer layer, magically "
        "transforms, with a soft shimmer, into the garment shown in <Picture 3>{what}, exactly matching its colour, "
        "pattern and details; from 00:01.000 it is the only garment on her upper body, with no jacket or other "
        "layer over it and none of her old clothes left. She looks down at it, smooths it with both hands and "
        "smiles at the camera"
    ),
    "acc": (
        "At 00:00.000 the accessory shown in <Picture 3>{what} magically appears on her with a soft shimmer, "
        "worn where it belongs, exactly matching its colour, shape and details; her clothes stay exactly as they are, "
        "and no hands or other people come into the frame. She touches it lightly and smiles at the camera"
    ),
    "hold": (
        "She holds up the item shown in <Picture {slot}>{what} in one hand beside her face, turning it a little "
        "to show it to the camera"
    ),
}


def prop_action(kind: str, description: str, *, wearing: bool = False) -> str:
    """A worn item occupies picture 3 for as long as the visitor keeps it on the avatar."""
    label = re.sub(r"[^ -~]", "", description).strip()[:90]
    return PROP_ACTIONS[kind].format(what=f" ({label})" if label else "", slot=4 if wearing else 3)


def sentence(text: str) -> str:
    return text.strip().removesuffix(".") + "."


def definite(text: str) -> str:
    return "the " + re.sub(r"^(an?|the) ", "", text, flags=re.IGNORECASE)


def outfit_of(look: str) -> str:
    """Find the original garment so it cannot compete with the new outfit."""
    for phrase in re.split(r",\s*|\s+and\s+(?=an?\s)", look):
        if GARMENT.search(phrase) and not re.search(r"\bhair\b", phrase, re.IGNORECASE):
            return re.sub(r"^(and|wearing|in)\s+", "", phrase, flags=re.IGNORECASE)
    return ""


def appearance(card: dict, wear: str, accessory: bool, kept_outfit: str) -> str:
    look = card["cast"][0]["look"]
    if not wear:
        return look
    own = card.get("outfit") or outfit_of(look)
    worn = f"{definite(wear)} shown in <Picture 3>"
    if accessory:
        if own and kept_outfit:
            previous = f"{definite(kept_outfit)} she changed into earlier, as in <Picture 1>"
            look = look.replace(own, previous, 1)
        return f"{look.removesuffix('.')}, also wearing {worn}"
    if own and own in look:
        return look.replace(own, worn, 1)
    return f"{look.removesuffix('.')}, now wearing {worn} instead of her own clothes"


def retention_for_wear(accessory: bool, changing: bool) -> str:
    if accessory:
        source = (
            "<Picture 1>: supplies the scene, her appearance, her clothes, pose and the camera framing. "
            "<Picture 2>: supplies her identity only: her face, head, body shape, colours and every feature exactly "
            "as shown. <Picture 3>: supplies only the accessory: "
        )
        state = (
            "within the first second the exact accessory shown in <Picture 3> appears on her, worn where it belongs, "
            "matching its colour, shape and details, and she wears it for the rest of the shot"
            if changing
            else "she is wearing this exact accessory, matching its colour, shape and details, for the whole shot"
        )
        return source + state + "; her clothes stay exactly as they are."
    source = (
        "<Picture 1>: supplies the scene, her appearance, pose and the camera framing. "
        "<Picture 2>: supplies her identity only: her face, head, body shape, colours and every feature exactly "
        "as shown, not her clothes. <Picture 3>: supplies only the outfit: "
    )
    state = (
        "within the first second her own clothes magically transform into the exact garment shown in <Picture 3>, "
        "matching its colour, pattern and details, and she wears it for the rest of the shot."
        if changing
        else "she is wearing this exact garment, matching its colour, pattern and details, for the whole shot."
    )
    return source + state


def performance_text(card: dict, action: str, line: str) -> str:
    if not line:
        return f"{sentence(action)} She is not speaking: her lips stay closed or in a soft smile, no talking."
    speaker = f"{card['cast'][0]['name']} from <Picture 1> (S1)"
    if card.get("voice"):
        speaker += f", who has {card['voice']},"
    dialogue = f"<d>[Chinese] {line}</d>"
    if action.startswith("At 00:00"):
        return f"{sentence(action)} Then {speaker} says: {dialogue}"
    return (
        f"At 00:00.000, {speaker} immediately begins speaking without any pause and says: {dialogue} "
        f"{action.strip().removesuffix('.')} while she speaks."
    )


def render_prompt(
    card: dict,
    part: Performance,
    *,
    wear: str = "",
    hold: str = "",
    accessory: bool = False,
    kept_outfit: str = "",
) -> str:
    """Pictures 1 and 2 supply the visible frame and identity. Props follow in wear, hold order."""
    name = card["cast"][0]["name"]
    look = sentence(appearance(card, wear, accessory, kept_outfit))
    action = gesture(card, part.action)
    subjects = [f"<Subject 1> is {name} in <Picture 2>: {look}"]
    retention = []
    scene = ""
    if wear:
        kind = "accessory" if accessory else "outfit"
        subjects.append(f"<Subject 2> is the {kind} ({definite(wear)}) shown in <Picture 3>.")
        changing = bool(re.search(r"transforms|appears on (her|him|his)", part.action))
        retention.append(retention_for_wear(accessory, changing))
        scene = f" Right now: She is wearing the {kind} shown in <Picture 3>."
    if hold:
        slot = 4 if wear else 3
        subjects.append(f"<Subject {slot - 1}> is {definite(hold)} shown in <Picture {slot}>.")
        retention.append(
            f"<Picture {slot}>: supplies only the item she holds up; match its shape, colours and details exactly."
        )

    sections = [OPENING, "subject_definitions:\n" + "\n".join(subjects)]
    if retention:
        sections.append("retention_analysis:\n" + " ".join(retention))
    style = re.sub(r",?\s*in the style of a Douyin vlog", "", card.get("style") or STYLE, count=1, flags=re.IGNORECASE)
    keep = "the place exactly as it looks" if wear else "the place and every character exactly as they look"
    camera = "" if CAMERA_MOVE.search(action) else " " + (card.get("camera") or CAMERA)
    description = (
        f"integrated_multimodal_description: [Shot 1] {sentence(style)} One continuous shot with no cuts, "
        f"continuing seamlessly from <Picture 1>, keeping {keep}. The place: {sentence(card['setting'])} "
        f"{name[0].upper()}{name[1:]}: {look}{scene} {performance_text(card, action, part.line)}{camera} "
        "No subtitles, captions or on-screen text."
    )
    sections.extend((description, f"overall_soundscape: {sentence(part.ambience)}", "non_diegetic_music: N/A"))
    prompt = "\n\n".join(sections)
    # Apply pronouns to stage directions but never to the speaker's words.
    prose = re.split(r"(<d>.*?</d>)", prompt, flags=re.DOTALL)
    prose[::2] = [gesture(card, text) for text in prose[::2]]
    return "".join(prose)
