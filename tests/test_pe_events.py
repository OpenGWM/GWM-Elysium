"""Timed updates use released inputs and share the planner’s verification budget."""

import json
from unittest.mock import Mock

import pytest
from PIL import Image

from gwm_elysium import CoreRequest, Cue, prepare
from gwm_elysium.pe import Settings, api_client, rewrite_event, rewrite_reference
from gwm_elysium.pe.captions import compile_live_edit_template

SETTINGS = Settings("https://example.invalid/v1", "gemini-3.8-flash", "test")


def test_picture_update_preserves_the_scene_instead_of_starting_a_new_shot(tmp_path, monkeypatch):
    picture = tmp_path / "shell.png"
    Image.new("RGB", (16, 16), "blue").save(picture)
    detail = (
        "On the water the blue shell (<Subject 1>) of the boat catches the light "
        "as it continues across the inlet toward the lighthouse."
    )
    reply = {"summary": "The boat has a blue shell (<Subject 1>).", "detailed_description": detail}
    chat = Mock(
        side_effect=[
            (json.dumps(dict(reply, detailed_description="[Shot 1] " + detail)), "1"),
            (json.dumps(reply), "2"),
        ]
    )
    monkeypatch.setattr(api_client, "call_chat", chat)
    output = rewrite_reference(
        "A boat.", "Match the shell color.", picture, released=["Follow the boat."], settings=SETTINGS
    )
    assert chat.call_count == 2
    content = chat.call_args.args[1][1]["content"]
    assert "Follow the boat." in content[0]["text"] and content[-1]["type"] == "image_url"
    assert "[reference generation]" in output and "attribute_transfer" in output
    assert "[Shot" not in output and output.endswith("non_diegetic_music:\nN/A")


def test_timed_anatomical_action_preserves_body_side_and_prior_context(monkeypatch):
    line = "She raises her right hand."
    chat = Mock(return_value=(json.dumps({"update": line}), "id"))
    monkeypatch.setattr(api_client, "call_chat", chat)
    previous = "She turns toward the camera."
    assert rewrite_event("A guide.", line, released=[previous], settings=SETTINGS) == line
    chat.assert_called_once()
    system, user = chat.call_args.args[1]
    assert "her right hand" in system["content"]
    assert previous in user["content"][0]["text"]


def test_joint_update_matches_actions_across_verb_forms(monkeypatch):
    event = {
        "update_modality": "joint",
        "visual_prompt": "The dogs swing their tails.",
        "audio_prompt": "The dogs bark.",
    }
    reply = "The dogs are swinging their tails and barking."
    chat = Mock(return_value=(json.dumps({"update": reply}), "first"))
    monkeypatch.setattr(api_client, "call_chat", chat)
    assert rewrite_event("At the park.", event, settings=SETTINGS) == reply
    chat.assert_called_once()


def test_event_context_uses_raw_history_and_current_control_only(monkeypatch):
    previous = {"prompt_id": "P1", "prompt": "向左转", "activation_time_seconds": 30}
    current = {
        "prompt_id": "P2",
        "prompt": "Ring a bell.",
        "activation_time_seconds": 60,
        "interaction_type": "text",
        "update_modality": "audio-only",
        "audio_prompt": "The bell rings twice.",
    }
    reply = "The bell rings twice."
    chat = Mock(return_value=(json.dumps({"update": reply}), "id"))
    monkeypatch.setattr(api_client, "call_chat", chat)
    text = rewrite_event(
        "A quiet street.",
        dict(current, updates=[{"prompt_id": "P3"}]),
        released=[dict(previous, model_prompt="Earlier expansion")],
        settings=SETTINGS,
    )
    assert text == reply
    _, messages, temperature = chat.call_args.args
    assert temperature == 0.2
    assert "Never anticipate later releases." in messages[0]["content"]
    message = messages[1]["content"][0]["text"]
    assert "P3" not in message and "Earlier expansion" not in message
    assert "向左转" in message
    controls, context, _, event, _, schema = message.splitlines()[-6:]
    assert json.loads(controls.removeprefix("Current controls: ")) == {
        "type": "text",
        "update_modality": "audio",
        "audio_prompt": current["audio_prompt"],
    }
    assert json.loads(context.removeprefix("Context: ")) == {"opening": "A quiet street.", "released": [previous]}
    assert json.loads(event) == current
    assert json.loads(schema) == {"update": "..."}


@pytest.mark.parametrize(
    ("duration", "reply"),
    [
        (0, "The camera stops turning left immediately at 0 ms."),
        (1500, "The camera stops turning left after 1.5 seconds."),
    ],
)
def test_control_repair_preserves_direction_and_duration(monkeypatch, duration, reply):
    event = {"action": "turn_left", "phase": "stop", "duration_ms": duration}
    chat = Mock(
        side_effect=[
            ('{"update":"The camera starts turning right for 500 ms."}', "first"),
            (json.dumps({"update": reply}), "second"),
        ]
    )
    monkeypatch.setattr(api_client, "call_chat", chat)
    assert rewrite_event("Desert", event, audio_mode="none", settings=SETTINGS) == reply
    _, messages, temperature = chat.call_args.args
    assert temperature == 0.1
    feedback = messages[-1]["content"]
    assert "turn_left" in feedback and "stop" in feedback and f"{duration} ms" in feedback


@pytest.mark.parametrize(
    ("event", "reply", "error"),
    [
        ({"update_modality": "video_only"}, "The camera pans right as thunder sounds.", "Video-only"),
        ({"update_modality": "audio_only"}, "The camera pans as thunder sounds.", "Audio-only"),
        ({"update_modality": "joint", "audio_prompt": "Thunder sounds."}, "The camera pans toward trees.", "audible"),
        ({"update_modality": "joint", "visual_prompt": "Leaves fall."}, "Thunder sounds across the valley.", "scene"),
        ("The sky darkens.", "The sky darkens. Rain falls. Clouds part. Snow settles.", "1-3 sentences"),
    ],
)
def test_invalid_suffix_exhausts_shared_budget(monkeypatch, event, reply, error):
    chat = Mock(return_value=(json.dumps({"update": reply}), "id"))
    monkeypatch.setattr(api_client, "call_chat", chat)
    with pytest.raises(RuntimeError, match=error):
        rewrite_event("A forest", event, settings=SETTINGS, max_attempts=1)
    chat.assert_called_once()


def test_zero_time_instruction_stays_inside_the_compiled_specification(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    local = compile_live_edit_template("Close the door.")
    opening = CoreRequest("live_video_editing", local, video=source)
    cue = Cue("color", 0, "Make it blue.")
    record = prepare(opening, tmp_path / "out.mp4", pe="gemini", events=(cue,))
    assert record["text"] == compile_live_edit_template("Close the door.\nMake it blue.")

    from gwm_elysium.pe.compiler import compile_response
    from tests.pe.prompt_cases import GEN

    full, errors = compile_response(CoreRequest("text_to_av", "A ball."), GEN)
    assert not errors
    with pytest.raises(ValueError, match="zero-time"):
        prepare(CoreRequest("text_to_av", full), "out.mp4", events=(cue,))


def test_compiled_event_keeps_its_exact_bytes_until_encoding(tmp_path):
    import torch

    from gwm_elysium.core.ar.causal_conditioning import encode_text_event
    from gwm_elysium.core.ar.timed_events import request_events
    from gwm_elysium.core.tasks import TASKS, adapt_record

    specification = compile_live_edit_template("Add rain.")
    cue = {"at_seconds": 1, "prompt": specification}
    ((_, prompt),) = request_events({"events": [cue]}, TASKS["general_v2v_events"])
    assert prompt == specification
    clips = {
        "type": "video",
        "task_id": "general_v2v_events",
        "text": "A dry street.",
        "video_path": ["a.mp4", specification, "b.mp4"],
        "src_video_path": ["source1.mp4", "source2.mp4"],
    }
    assert adapt_record(clips, tmp_path / "clips.jsonl")["text_events"] == (specification,)
    encode = Mock(return_value=(torch.zeros((1, 1, 1)), [0]))
    encode_text_event(encode, "Opening", None, 0, 0, prompt, encoding="standalone", tokenize=None)
    encode.assert_called_once_with("## Event 1\n" + specification, None)
