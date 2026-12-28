"""Reference presets must follow the source performance, including after a late edit."""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from gwm_elysium.live.api import create_app
from gwm_elysium.live.presets import DETAILS
from gwm_elysium.live.requests import PACKAGED_ASSETS


@pytest.fixture(scope="module")
def replacements():
    cards = json.loads((PACKAGED_ASSETS / "presets.json").read_text(encoding="utf-8"))
    return [
        card
        for card in cards
        if card["category"] == "person" and card["refs"] and card["refs"][0]["operation"] == "replacement"
    ]


def test_replacement_presets_preserve_motion_in_both_edit_modes(replacements):
    assert len(replacements) == 26
    for card in replacements:
        for prompt in (card["compiled_prompt"], card["instruction_en"]):
            assert "turns smoothly" not in prompt and "gestures expressively" not in prompt
            assert "still" in prompt and "gaze" in prompt and "blinks" in prompt


def test_preset_enhancement_only_adds_selected_visual_constraints(live_host, monkeypatch, replacements):
    prompt = next(card["compiled_prompt"] for card in replacements if len(card["refs"]) == 4)
    live_host.pe.qwen = Mock()
    monkeypatch.setattr("gwm_elysium.live.presets.decode_image", Mock())
    monkeypatch.setattr(live_host.pe, "describe", Mock(return_value="hands hands. Turn and wave."))
    with TestClient(create_app(live_host)) as client:
        body = {"frame_b64": "unused", "compiled_prompt": prompt}
        result = client.post("/api/pe/preset", json=body).raise_for_status().json()
    visual, audio = prompt.split("\n\noverall_soundscape:")
    assert result["compiled_prompt"] == f"{visual} {DETAILS['hands']}\n\noverall_soundscape:{audio}"


@pytest.mark.parametrize("change", [{"instruction": "Blue walls.", "restart": True}, {"passthrough": True}])
def test_late_enhancement_cannot_replace_pending_edit(live_host, change):
    with TestClient(create_app(live_host)) as client:
        opening = client.post("/api/session", json={"instruction": "Warm light."}).raise_for_status().json()
        sid = opening["sid"]
        url = f"/api/edit/{sid}"
        accepted = client.post(url, json=change).raise_for_status().json()
        late = {"base_revision": 0, "compiled_prompt": opening["pe"]["compiled_prompt"]}
        assert client.post(url, json=late).status_code == 409
        edit, _ = live_host.sessions[sid].take_edit(1)
        assert edit["revision"] == accepted["revision"] == 1
        assert edit["prompt"] == accepted["compiled_prompt"]
        assert edit["passthrough"] == change.get("passthrough", False)
