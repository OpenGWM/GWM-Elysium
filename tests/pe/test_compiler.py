"""Test shared prompt assembly separately from file IO or the chat backend."""

import json

import pytest

from gwm_elysium.pe import CoreRequest, captions
from gwm_elysium.pe.compiler import compile_response, extract_json_object, strip_thinking
from gwm_elysium.pe.language import has_audio_cue
from gwm_elysium.pe.task_specs import FIRST_FRAME, PROXY, REFERENCE_EDIT, REFERENCE_GEN, TEXT

from .prompt_cases import API_CASES, AUDIO, DETAIL, GEN, SCENE, SUMMARY, checked, example, rejected


@pytest.mark.parametrize("task,count", API_CASES)
def test_six_section_roundtrip(task, count):
    request, fields = example(task, count)
    text = checked(compile_response(request, fields))
    assert tuple(captions.HEADERS.findall(text)) == captions.SECTION_ORDER
    assert not captions.validate_official_prompt(text, task, count)
    for key in AUDIO:
        missing = fields.copy()
        del missing[key]
        rejected(compile_response(request, missing))


@pytest.mark.parametrize("task,count", API_CASES)
@pytest.mark.parametrize("n,valid", [(19, False), (20, True), (800, True), (801, False)])
def test_assembled_word_bounds(task, count, n, valid):
    request, fields = example(task, count)
    anchored = task == FIRST_FRAME or (task == PROXY and count)
    remaining = n - (len(captions.ANCHOR.split()) if anchored else 0) - len(fields["summary"].split())
    if task in (TEXT, FIRST_FRAME):
        fields["continuation"] = "rolls " * remaining
    else:
        fields["detailed_description"] = fields["summary"] + " " + "rolls " * remaining
    text, errors = compile_response(request, fields)
    detail = text.split("detailed_description:\n")[1].split("\n\noverall_soundscape:")[0]
    assert len(detail.split()) == n
    assert errors == ([] if valid else ["detailed_description must contain 20 to 800 words"])


@pytest.mark.parametrize("key", AUDIO)
@pytest.mark.parametrize("value", ["", "na", "none.", "N / a ;", "Null ?", "N/A.", "~~~"])
def test_sound_fields_use_literal_absence_markers(key, value):
    rejected(compile_response(CoreRequest(TEXT, SUMMARY), {**GEN, key: value}))


@pytest.mark.parametrize("task,count", API_CASES)
def test_sound_layers_are_independent_of_sampling_mode(task, count):
    request, fields = example(task, count)
    for sound, music in (("N/A", "N/A"), ("N/A", "A piano score."), ("A hum.", "N/A"), ("A hum.", "A piano score.")):
        fields.update(overall_soundscape=sound, non_diegetic_music=music)
        text = checked(compile_response(request, fields))
        assert text.endswith(f"overall_soundscape:\n{sound}\n\nnon_diegetic_music:\n{music}")


@pytest.mark.parametrize("task", [REFERENCE_EDIT, REFERENCE_GEN])
@pytest.mark.parametrize("count", [1, 9])
def test_reference_prefix(task, count):
    request, fields = example(task, count)
    prefix = captions.REFERENCE_PREFIXES[task]
    text = checked(compile_response(request, fields))
    assert f"summary:\n{prefix} " in text
    fields["summary"] = (prefix + " ") * 2 + fields["summary"]
    assert checked(compile_response(request, fields)) == text
    assert captions.validate_official_prompt(text.replace(prefix, prefix.upper()), task, count)


@pytest.mark.parametrize(
    "verbatim",
    [
        "<d>[English] Please replace his right glove.</d>",
        'A sign reads "Take her left hand."',
        "A sign reads 'Don't replace her left glove.'",
        "A sign reads ‘Don’t replace her left glove.’",
        "A banner displays “Replace his right glove.”",
    ],
)
def test_sides_in_dialogue_and_signs(verbatim):
    request, fields = example(REFERENCE_EDIT, 1)
    fields["detailed_description"] += " " + verbatim
    assert verbatim in checked(compile_response(request, fields))
    fields["detailed_description"] += " She raises her right hand."
    assert "She raises her right hand." in checked(compile_response(request, fields))


@pytest.mark.parametrize("key", ["summary", "continuation", *AUDIO])
def test_audio_text_is_not_a_reference_input(key):
    fields = {**GEN, key: GEN[key] + " <Audio 1>"}
    assert "<Audio 1>" in checked(compile_response(CoreRequest(TEXT, SUMMARY), fields))


def test_dialogue_and_section_order():
    line = "(S1) <d>[English] Look at that!</d>"
    fields = {**GEN, "continuation": GEN["continuation"] + " " + line}
    text = checked(compile_response(CoreRequest(TEXT, "A voice speaks."), fields))
    assert text == (
        "subject_definitions:\nNo supplied reference subjects.\n\n"
        f"summary:\n{SUMMARY}\n\n"
        "retention_analysis:\nNo reference media.\n\n"
        f"detailed_description:\n{SUMMARY} {fields['continuation']}\n\n"
        f"overall_soundscape:\n{AUDIO['overall_soundscape']}\n\n"
        "non_diegetic_music:\nN/A"
    )
    for bad in ("summary: text", "~~~", "<Subject x>"):
        assert captions.validate_official_prompt(text.replace("Look at that!", bad), TEXT)


def test_image_opening():
    request, fields = example(FIRST_FRAME, 1)
    text = checked(compile_response(request, fields))
    assert text.count(captions.ANCHOR) == 1 and fields["observations"][0] not in text
    for bad in (None, [], [" "], [3], "fine"):
        rejected(compile_response(request, {**fields, "observations": bad}))
    fields["continuation"] += " [Shot 2] A close-up."
    rejected(compile_response(request, fields))


@pytest.mark.parametrize("count", [0, 1])
def test_proxy_prefix_and_anchors(count):
    request, fields = example(PROXY, count)
    prefix = captions.KEYFRAME_PREFIX if count else captions.PROXY_PREFIX
    fields["summary"] = (prefix.upper().rstrip(".") + "! ") * 2 + SUMMARY
    text = checked(compile_response(request, fields))
    assert text.count(prefix) == 1 and text.count(captions.ANCHOR) == count
    assert ("<Picture 1>" in text) == bool(count)
    assert "<Video 1>" in text
    rejected(compile_response(request, {**fields, "summary": SUMMARY + " " + prefix}))


@pytest.mark.parametrize(
    "verbatim",
    [
        'A sign reads "[Shot 1]".',
        "<d>[English] Announce [Shot 1] aloud.</d>",
        "A sign reads ‘Don’t remove [Shot 1].’",
        "A sign reads 'Writers' Workshop [Shot 1]'.",
        "A label shows code[Shot 1]suffix.",
        f'A sign reads "{captions.ANCHOR}".',
    ],
)
@pytest.mark.parametrize("with_marker", [False, True])
def test_proxy_anchor_preserves_verbatim_text(verbatim, with_marker):
    request, _ = example(PROXY, 1)
    scene = DETAIL.removeprefix("[Shot 1] ")
    detail = verbatim + " " + (DETAIL if with_marker else scene)
    text = checked(compile_response(request, {**SCENE, "detailed_description": detail}))
    expected = f"{verbatim} {captions.ANCHOR} {scene}" if with_marker else f"{captions.ANCHOR}\n{detail}"
    assert f"detailed_description:\n{expected}\n\n" in text


@pytest.mark.parametrize("key", ["summary", "detailed_description"])
def test_proxy_rejects_a_fictitious_video_instead_of_rewriting_it_as_the_first_frame(key):
    request, fields = example(PROXY, 1)
    fields[key] += " Use <Video 2> as the first frame."
    rejected(compile_response(request, fields))


def test_thinking_outside_json_only():
    fields = {**GEN, "summary": 'A sign reads "<think>Original</think>".'}
    payload = json.dumps(fields)
    raw = " \n<think>before</think>\n" + payload + " <think>after</think>\n<THINK>last</THINK> "
    assert strip_thinking(raw) == payload
    assert extract_json_object(raw) == fields
    for bad in ('{"a":1,"a":2}', "prose {}", "<think>unfinished {}", "[]", '{"a": <think>inside</think>1}'):
        with pytest.raises(ValueError):
            extract_json_object(bad)


def test_sound_cues_in_timed_edits():
    assert not has_audio_cue('A placard reads "Add music". A music box sits nearby.')
    assert has_audio_cue("A voice whispers.")
