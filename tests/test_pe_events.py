"""Timed updates use released inputs and share the ordinary PE repair budget."""

import json
from unittest.mock import Mock

import pytest
from PIL import Image

from gwm_elysium.pe import Settings, api_client, rewrite_event, rewrite_reference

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
