"""Exercise the camera path against the same reference contract as offline AV edits."""

import io
import json
from unittest.mock import Mock

import pytest
from PIL import Image

from gwm_elysium.pe import CoreRequest, api_client, run_core_request
from gwm_elysium.pe.captions import EDIT_PREFIX, validate_six_section_text
from gwm_elysium.pe.compiler import compile_response
from gwm_elysium.pe.live import LiveConditioningPlanner, PlannerConfig
from gwm_elysium.pe.prompts import SYSTEM_PROMPT
from gwm_elysium.pe.task_specs import LIVE_EDIT, REFERENCE_EDIT, user_text


def test_camera_reference_single_pass_and_cache(monkeypatch):
    frame = Image.new("RGB", (18, 16), "red")
    refs = [{"pil": Image.new("RGB", (16, 12), "blue"), "role": "style", "description": "soft daylight"}]
    fields = {
        "subjects": [
            {
                "id": "<Subject 1>",
                "type": "graphic asset",
                "references": ["<Picture 1>"],
                "operation": "attribute_transfer",
                "source_target": None,
            }
        ],
        "summary": "Soft daylight (<Subject 1>) illuminates a green cup.",
        "detailed_description": (
            "[Shot 1] A green cup sits in soft daylight (<Subject 1>) on a wooden table. "
            "Water flows into the cup as the camera remains still."
        ),
        "overall_soundscape": "Water trickles.",
        "non_diegetic_music": "N/A",
    }

    def answer(**changes):
        message = {"content": json.dumps({**fields, **changes})}
        return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    send = Mock(side_effect=[answer(), answer(), answer()])
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)
    pe = LiveConditioningPlanner(
        PlannerConfig(mode="gemini", api_base="https://example.invalid/v1", api_key="test-credential", timeout_s=7)
    )
    edit = "Apply the lighting to the cup."
    result = pe.compile_live_edit(edit, frame, refs, sound_hint="Hold the water sound.")
    assert result["effective_backend"] == "gemini"
    assert result["summary"].startswith(EDIT_PREFIX)
    assert result["overall_soundscape"] == fields["overall_soundscape"]
    prompt = result["compiled_prompt"]
    assert "<Subject 1>: attribute_transfer" in prompt
    assert not validate_six_section_text(prompt, task=REFERENCE_EDIT, num_pictures=1)

    initial = json.loads(send.call_args.args[0].data)
    assert send.call_count == 1 and initial["temperature"] == 0
    assert send.call_args.kwargs["timeout"] == 7
    assert initial["model"] == "gemini-3.8-flash" and "response_format" not in initial
    assert initial["messages"][0]["content"] == SYSTEM_PROMPT
    instruction, source, camera, picture, reference = initial["messages"][1]["content"]
    assert "soft daylight" in instruction["text"] and "attribute_transfer" in instruction["text"]
    assert "<Video 1>" in source["text"] and picture["text"] == "<Picture 1>"
    assert camera["image_url"] != reference["image_url"]
    assert pe.compile_live_edit(edit, frame, refs, sound_hint="Hold the water sound.")["cache_hit"]
    assert pe.compile_live_edit(prompt + "\n", refs=refs)["compiled_prompt"] == prompt + "\n"
    refs[0]["description"] = "warm light"
    assert not pe.compile_live_edit(edit, frame, refs, sound_hint="Hold the water sound.")["cache_hit"]
    assert not pe.compile_live_edit(edit, frame, refs, sound_hint="Hold the water sound.", session_scope="new")[
        "cache_hit"
    ]
    assert send.call_count == 3
    offline = CoreRequest(REFERENCE_EDIT, edit, pictures=(refs[0]["pil"],), video=frame)
    assert compile_response(offline, fields) == (prompt, [])


def test_no_future_frame_required_for_live_reference_only():
    picture = Image.new("RGB", (12, 12))
    request = CoreRequest("multiref_va_edit", "A forest backdrop.", pictures=(picture,))
    assert "No source video frames" in user_text(request, live=True)
    with pytest.raises(ValueError, match="source"):
        user_text(request)

    pe = LiveConditioningPlanner(PlannerConfig(mode="off"))
    result = pe.compile_live_edit(request.original, refs=[{"pil": picture, "role": "background"}])
    prompt = result["compiled_prompt"]
    assert "replace the scene background in <Video 1> with <Subject 1>" in prompt
    assert not validate_six_section_text(prompt, task=REFERENCE_EDIT, num_pictures=1)
    plain = pe.compile_live_edit("Warm lighting.", sound_hint="Rain.")["compiled_prompt"]
    assert "<Picture" not in plain and "<Subject" not in plain and "Rain." in plain
    one = pe.compile_live_edit("Add the outfit from <Picture 1>.", refs=[{"pil": picture, "role": "clothing"}])
    assert "Add the outfit from the reference image." in one["compiled_prompt"]


@pytest.mark.parametrize("mode", ["fast", "off", "api", "gemini", "qwen4", "local"])
def test_source_only_is_identical_to_file_rewrite_without_a_model(mode, tmp_path):
    source = tmp_path / "stream.mp4"
    source.touch()
    file_result = run_core_request(CoreRequest(LIVE_EDIT, "变成夜景 Scene sound: Rain.", video=source))
    pe = LiveConditioningPlanner(PlannerConfig(mode=mode, local_model_path="unavailable"))
    result = pe.compile_live_edit("  变成夜景 ", sound_hint="Rain.", music_hint="N/A", strict=True)
    assert result["effective_backend"] == "template"
    prompt = result["compiled_prompt"]
    assert prompt == file_result["model_prompt"]
    assert pe.compile_live_edit("", compiled_prompt=prompt)["compiled_prompt"] == prompt
    with pytest.raises(ValueError):
        pe.compile_live_edit("", compiled_prompt=prompt.strip())


def test_local_picture_slots_and_saved_prompt_must_agree():
    pe = LiveConditioningPlanner(PlannerConfig())
    refs = [
        {"role": "wardrobe", "source_target": "the blue jacket"},
        {"role": "style", "description": "ink drawing"},
        {"role": "subject", "description": "red fox"},
    ]
    result = pe.compile_live_edit('Use <Picture 1> on her left hand. Keep the sign "her left".', refs=refs)
    prompt = result["compiled_prompt"]
    assert "replace the blue jacket in <Video 1> with <Subject 1>" in prompt
    assert "<Subject 2>: attribute_transfer" in prompt
    assert "<Subject 3>: identity_reference" in prompt
    assert 'Use <Subject 1> on her left hand. Keep the sign "her left".' in prompt
    second = pe.compile_live_edit("Use <Picture 2> on her left hand.", refs=refs)
    assert "Use <Subject 2> on her left hand." in second["compiled_prompt"]
    with pytest.raises(ValueError, match="supplied media"):
        pe.compile_live_edit("Apply <Picture 7>.", refs=refs)
    assert pe.compile_live_edit("", refs=refs, compiled_prompt=prompt)["compiled_prompt"] == prompt
    with pytest.raises(ValueError):
        pe.compile_live_edit("", refs=refs[:2], compiled_prompt=prompt)


def test_stacked_edit_keeps_three_views_of_one_person_and_a_separate_outfit():
    person = {"subject_group": "portrait", "source_target": "the presenter", "description": "a young adult"}
    refs = [person, person, person, {"role": "clothing", "description": "a green jacket"}]
    pe = LiveConditioningPlanner(PlannerConfig())
    result = pe.compile_live_edit("Dress the person in <Picture 3> in the jacket from <Picture 4>.", refs=refs)
    prompt = result["compiled_prompt"]
    assert "<Subject 1> is the character shown in <Picture 1>, <Picture 2>, <Picture 3>." in prompt
    assert "<Subject 2> is the object shown in <Picture 4>." in prompt
    assert "Dress the person in <Subject 1> in the jacket from <Subject 2>." in result["summary"]
    assert "replace the presenter in <Video 1> with <Subject 1>" in prompt
    assert not validate_six_section_text(prompt, task=REFERENCE_EDIT, num_pictures=4)
