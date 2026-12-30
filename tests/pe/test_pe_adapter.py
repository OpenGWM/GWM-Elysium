"""Exercise the planner-to-renderer boundary without external services or weights."""

from pathlib import Path

import pytest

from gwm_elysium import Cue, cli, prepare
from gwm_elysium.core.tasks import adapt_record
from gwm_elysium.pe import CoreRequest, Settings, adapter

SETTINGS = Settings("https://example.invalid/v1", "gemini-3.8-flash", "test")


def test_routes_match_sampler_capabilities(capsys):
    for command in ("rewrite", "generate"):
        with pytest.raises(SystemExit) as exit_info:
            cli.main([command, "--help"])
        assert exit_info.value.code == 0
        help_text = capsys.readouterr().out
        assert "image_proxy_video" in help_text
        assert "image_proxy_va" not in help_text
        assert "proxy_video_rendering" in help_text


@pytest.mark.parametrize(
    "alias,mode,expected,n,has_video",
    [
        ("text_to_av", None, "t2va", 0, False),
        ("image_and_text_to_av", None, "ti2va", 1, False),
        ("reference_guided_generation", None, "multiref_va_gen", 2, False),
        ("reference_guided_editing", None, "multiref_va_edit", 2, True),
        ("proxy_video_rendering", None, "image_proxy_video", 1, True),
        ("live_video_editing", None, "general_v2v", 0, True),
        ("t2va", "none", "t2v", 0, False),
        ("ti2v", "av", "ti2va", 1, False),
        ("v2v", None, "general_v2v", 0, True),
        ("instruction_edit", None, "general_v2v", 0, True),
        ("multi_va_gen", None, "multiref_va_gen", 2, False),
        ("multi_video_gen", None, "multiref_video_gen", 2, False),
        ("multi_video_edit", "av", "multiref_va_edit", 2, True),
        ("multi_va_edit", "none", "multiref_video_edit", 2, True),
        ("image_proxy_video", None, "image_proxy_video", 0, True),
        ("image_proxy_video", None, "image_proxy_video", 1, True),
    ],
)
def test_sampler_resolves_original_media(alias, mode, expected, n, has_video, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pictures = (Path("z,1.png"), Path("a.png"))[:n]
    source = Path("drive.mp4")
    for path in (*pictures, source):
        path.touch()
    request = CoreRequest(alias, "A cyclist.", pictures=pictures, video=source if has_video else None, audio_mode=mode)

    def fake_reply(req, **kwargs):
        assert req == request
        return {"task": alias, "model_prompt": "The cyclist rides past a fountain."}

    monkeypatch.setattr(adapter, "run_core_request", fake_reply)
    record = prepare(request, "out.mp4", pe="api", settings=SETTINGS)
    manifest = tmp_path / "requests" / "example.jsonl"
    sample = adapt_record(record, manifest)
    if mode is None:
        assert adapt_record({**record, "task_id": alias}, manifest) == sample
    assert sample["task_id"] == expected and sample["text"] == "The cyclist rides past a fountain."
    assert sample["src_images"] + sample["ref_images"] == [str(p.resolve()) for p in pictures]
    proxy = expected == "image_proxy_video"
    assert sample["src_video"] == (str(source.resolve()) if has_video and not proxy else None)
    assert sample["control_video"] == (str(source.resolve()) if proxy else None)


@pytest.mark.parametrize(
    "request_args,message",
    [
        ({"task": "v2v"}, "source video"),
        ({"task": "image_proxy_va", "video": Path("clip.mp4")}, "image_proxy_va"),
        ({"task": "image_proxy_video", "audio_mode": "av", "video": Path("clip.mp4")}, "audio_mode"),
    ],
)
def test_reject_unbound_conditions_before_api(request_args, message, monkeypatch):
    monkeypatch.setattr(adapter, "run_core_request", lambda *a, **kw: pytest.fail("unexpected API call"))
    with pytest.raises(ValueError, match=message):
        prepare(CoreRequest(original="A cyclist.", **request_args), "clip.mp4", pe="api")


def test_zero_time_edit_belongs_to_the_opening_not_the_soundtrack(monkeypatch):
    request = CoreRequest("t2v", "A small boat crosses a lake.")
    events = (Cue("sky", 0, "The sky is cloudy."), Cue("wind", 1000, "The wind fills the sail."))
    fields = {
        "summary": request.original,
        "continuation": (
            "A fixed wide shot shows a small boat moving slowly across the lake. "
            "The hull leaves a narrow wake on the smooth surface."
        ),
    }
    original = fields.copy()
    local = prepare(request, "clip.mp4", fields=fields, events=events, pe="off")
    assert fields == original
    assert "The sky is cloudy." in local["text"].split("overall_soundscape:")[0]
    assert local["text"].endswith("non_diegetic_music:\nN/A")

    def reply(req, **kwargs):
        assert req.original == request.original + "\nThe sky is cloudy."
        return {"model_prompt": local["text"]}

    monkeypatch.setattr(adapter, "run_core_request", reply)
    enhanced = prepare(request, "clip.mp4", pe="api", settings=SETTINGS, events=events, event_pe="raw")
    assert enhanced == local
    assert "wind" not in enhanced["text"] and enhanced["events"][0]["prompt"] == events[1].prompt
