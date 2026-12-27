"""Structured replies and compiler assertions shared across prompt tests."""

from pathlib import Path

from gwm_elysium.pe import CoreRequest
from gwm_elysium.pe.task_specs import FIRST_FRAME, PROXY, REFERENCE_EDIT, REFERENCE_GEN, TASKS, TEXT

# Compiling a prompt binds these ordered references without reading the files.
PICTURES = (Path("ball.png"), Path("box.png"), Path("table.png"))
SOURCE = Path("source.mp4")

SUMMARY = "A bright red ball rolls across a table."
DETAIL = (
    "[Shot 1] A red ball moves across the gray tabletop toward image-right. "
    "The fixed camera frames the entire surface and the open blue box behind it."
)
AUDIO = {"overall_soundscape": "A soft hum follows the spinning ball.", "non_diegetic_music": "N/A"}
GEN = {"summary": SUMMARY, "continuation": DETAIL.removeprefix("[Shot 1] "), **AUDIO}
SCENE = {"summary": SUMMARY, "detailed_description": DETAIL, **AUDIO}
API_CASES = (
    (TEXT, 0),
    (FIRST_FRAME, 1),
    (REFERENCE_GEN, 1),
    (REFERENCE_GEN, 9),
    (REFERENCE_EDIT, 1),
    (REFERENCE_EDIT, 9),
    (PROXY, 0),
    (PROXY, 1),
)
EDIT = "Turn the red ball on image-left bright green throughout the shot."


def checked(result):
    text, errors = result
    assert not errors, errors
    return text


def rejected(result):
    assert result[1], result[0]


def subject(i, *pictures):
    return {
        "id": f"<Subject {i}>",
        "type": "object",
        "references": [f"<Picture {p}>" for p in pictures],
        "operation": "replacement",
        "source_target": "the old ball",
    }


def multi(merged=True, edit=True):
    subjects = [subject(1, 1, 2)] if merged else [subject(1, 1), subject(2, 2)]
    if not edit:
        for record in subjects:
            record.update(operation="identity_reference")
            del record["source_target"]
    caption = "The red ball (<Subject 1>) rolls beside the box" + ("." if merged else " (<Subject 2>).")
    return {**SCENE, "subjects": subjects, "summary": caption, "detailed_description": caption + " " + DETAIL}


def example(task, count, picture=PICTURES[0], source=SOURCE):
    req = CoreRequest(task, SUMMARY, pictures=(picture,) * count, video=source if TASKS[task].video_role else None)
    if task == TEXT:
        fields = GEN.copy()
    elif task == FIRST_FRAME:
        fields = {**GEN, "observations": ["A red ball at image-left."]}
    elif task == PROXY:
        fields = SCENE.copy()
    else:
        fields = multi(edit=task == REFERENCE_EDIT)
        fields["subjects"][0]["references"] = [f"<Picture {i}>" for i in range(1, count + 1)]
    return req, fields
