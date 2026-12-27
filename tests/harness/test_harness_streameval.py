"""Small authored StreamEval inputs. No benchmark data, weights or judge outputs."""

import json
from dataclasses import asdict

import pytest

from gwm_elysium.harness import Dialogue, Timeline
from gwm_elysium.harness.streameval import from_case


def event(key, at_ms, kind, **payload):
    return {"event_id": key, "release": {"at_ms": at_ms}, "payload": dict(type=kind, **payload)}


def case(profile, init, *events):
    return {"input_profile": profile, "duration_ms": 6000, "initialization": init, "events": list(events)}


def test_opening_action_and_private_fields():
    row = case(
        "general_text_to_video",
        {"prompt": "A boat", "reference_asset_ids": []},
        event("e0", 0, "action", action="move_forward", phase="start", duration_ms=500),
    )
    row["judge"] = {"prompt": "secret"}
    row["events"][0]["evaluation"] = "secret"
    timeline = from_case(row)
    assert "secret" not in json.dumps(asdict(timeline))
    assert timeline.request({})["text"] == "A boat\nstart move forward for 500 ms"


def test_reference_update_is_visible_only_from_its_release():
    row = case(
        "general_image_text_to_video",
        {"prompt": "A pond", "reference_asset_ids": ["before"]},
        event("e0", 1000, "camera_control", text="Pan left"),
        event("e1", 3000, "reference_update", asset_id="after", instruction="Change the sky"),
    )
    timeline = from_case(row)
    pan, change = timeline.segments()
    assert pan.references[0].asset_id == "before"
    assert change.references[0].asset_id == "after"
    with pytest.raises(ValueError, match="bindings change"):
        timeline.request({"before": "a.png", "after": "b.png"})


def test_one_source_and_an_opening_edit():
    row = case(
        "edit_instruction",
        {"source_video_asset_id": "clip"},
        event("change", 0, "text_control", text="Turn the cup red."),
    )
    with pytest.raises(ValueError, match="manifest"):
        from_case(row).request({})
    record = from_case(row).request({"clip": "cup.mp4"})
    assert record["src_video_path"] == "cup.mp4" and record["task_id"] == "general_v2v"
    assert record["text"].endswith("Turn the cup red.")


def test_reference_patch_remove_and_reset_are_snapshots():
    def update(op, *names, remove=()):
        refs = [{"asset_id": name, "target_slot": name, "scope": name} for name in names]
        return {"operation": op, "references": refs, "remove": remove, "scope": "Edit the named objects"}

    timeline = from_case(
        case(
            "edit_reference_v1_preloaded_a",
            {"reference": update("set", "a"), "source_video_asset_id": "source"},
            event("a", 1000, "reference_control", **update("patch", "b")),
            event("b", 2000, "reference_control", **update("remove", remove=["a"])),
            event("c", 3000, "reference_control", **update("reset")),
        )
    )
    assert [[ref.asset_id for ref in s.references] for s in timeline.segments()] == [["a", "b"], ["b"], []]


@pytest.mark.parametrize(
    "profile,kind", [("conversation_audio", "user_audio"), ("avatar_performance_audio", "speech_audio")]
)
def test_transcripts_need_the_actual_clip_and_completion_time(profile, kind):
    init = {"portrait_asset_id": "face", "persona": "A guide", "known_facts": {}, "rendering_context": "Sing softly"}
    row = case(profile, init, event("u1", 200, kind, asset_id="speech"))
    with pytest.raises(ValueError, match="transcript"):
        from_case(row)
    receipt = {"asset_id": "speech", "audio_end_ms": 1700, "ready_ms": 1800, "text": "Good morning"}
    row["events"][0]["release"] = {"trigger": {"type": "response_started"}}
    with pytest.raises(ValueError, match="release"):
        from_case(row, receipts={"u1": receipt})
    receipt["released_ms"] = 700
    timeline = from_case(row, receipts={"u1": receipt})
    assert timeline.cues[0].at_ms == 1800
    assert timeline.request({"face": "portrait.png"})["task_id"] == "ti2va_events"
    for invalid in ({"ready_ms": 1699}, {"asset_id": "wrong"}):
        with pytest.raises(ValueError):
            from_case(row, receipts={"u1": {**receipt, **invalid}})


def test_dialogue_cancels_a_prompt_before_the_next_chunk():
    row = case(
        "conversation_text",
        {"portrait_asset_id": "face", "persona": "A guide", "known_facts": {}},
        event("u1", 1000, "user_prompt", text="When?"),
    )
    direct = from_case(row)
    assert "When?" in direct.segments()[0].prompt
    session = Dialogue()
    cues = (session.begin("a", "When?", 0), session.reply("a", "At noon.", 1000), session.begin("b", "Wait!", 1010))
    assert cues[1] is not None
    timeline = Timeline("ti2va", 6000, direct.prompt, (cues[0], cues[1], cues[2]), direct.references)
    request = timeline.request({"face": "photo.jpg"})
    assert len(timeline.segments()[1].cues) == 2
    assert "At noon." not in json.dumps(request)
    assert request["events"][0]["prompt"] == cues[-1].prompt
