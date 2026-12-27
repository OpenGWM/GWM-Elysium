"""The public harness works without weights, a scheduler, or a StreamEval checkout."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from gwm_elysium.core.ar.temporal_geometry import chunk_pixel_range
from gwm_elysium.core.ar.timed_events import (
    check_event_grid,
    request_events,
    timed_event_metadata,
)
from gwm_elysium.core.tasks import TASKS, adapt_record
from gwm_elysium.harness import Cue, Dialogue, Timeline, first_chunk
from gwm_elysium.harness.streameval import from_case

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "examples/harness/studio.jsonl"


@pytest.mark.parametrize("chunk", [1, 3, 5, 7, 10])
def test_release_is_never_early_and_never_delayed_an_extra_chunk(chunk):
    for at_ms in [0, 1, 708, 709, 1000, 14875, 14876, 299999, *range(0, 60000, 37)]:
        index = first_chunk(at_ms, chunk)
        assert 1000 * chunk_pixel_range(index, chunk)[0] >= at_ms * 24
        if index:
            assert 1000 * chunk_pixel_range(index - 1, chunk)[0] < at_ms * 24


@pytest.mark.parametrize("chunk", [3, 5, 7])
def test_compiled_request_round_trips_through_h3(chunk):
    timeline = from_case(json.loads(STUDIO.read_text()))
    record = timeline.request({}, chunk_latents=chunk)
    sample = adapt_record(record, STUDIO)
    assert not sample["event_clips"] and "target" not in sample
    check_event_grid(record, chunk)
    events = request_events(record, TASKS[sample["task_id"]])
    meta = timed_event_metadata(events, record["sample_frames"], chunk, 24)
    assert meta["text_events"] == tuple(cue.prompt for cue in timeline.cues)
    assert [seg[2] for seg in meta["event_segments"][1:]] == [s.frame for s in timeline.segments(chunk)]
    assert len(meta["event_of_chunk"]) == (record["sample_frames"] - 5) // 17 * 5 // chunk
    with pytest.raises(ValueError, match="checkpoint"):
        check_event_grid(record, chunk + 1)


def test_simultaneous_controls_and_zero_release():
    t = Timeline("t2v", 3000, "Opening", (Cue("a", 0, "0"), Cue("b", 1000, "1"), Cue("c", 1001, "2")))
    request = t.request({})
    assert request["text"] == "Opening\n0"
    assert request["events"] == [{"at_seconds": 34 / 24, "prompt": "1\n2"}]
    assert [cue.event_id for cue in t.segments()[1].cues] == ["b", "c"]


@pytest.mark.parametrize("bad", [Cue("a", 600, "x"), Cue("b", 99, "x"), Cue("b", 990, "x"), Cue("b", 700, "")])
def test_bad_cues_do_not_silently_disappear(bad):
    with pytest.raises(ValueError):
        Timeline("t2v", 1000, "Opening", (Cue("a", 100, "x"), bad)).segments()


def test_conflicting_or_unrepresentable_timed_inputs():
    task = TASKS["ti2va_events"]
    events = [{"at_seconds": 1, "prompt": "Smile"}]
    with pytest.raises(ValueError, match="clips"):
        request_events({"video_path": ["a", "b", "c"], "events": events}, task)
    for seconds in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite"):
            request_events({"events": [{"at_seconds": seconds, "prompt": "Smile"}]}, task)
    with pytest.raises(ValueError, match="same chunk"):
        timed_event_metadata([(0.7, "x"), (0.8, "y")], 56, 5, 24)
    with pytest.raises(ValueError, match="budget"):
        timed_event_metadata([(42, "x")], 56, 5, 24)


def test_interruption_keeps_only_played_speech_and_rejects_old_work():
    session = Dialogue()
    session.begin("a", "Question", 0)
    session.reply("a", "A complete answer", 400)
    assert session.history[-1].heard == ""
    assert session.played("a", "A partial", 800)
    session.begin("b", "Wait", 900)
    assert session.reply("a", "Stale", 990) is None
    assert not session.played("a", "A complete answer", 1000, finished=True)
    assert session.history[0].interrupted and session.history[0].heard == "A partial"
    reply = session.reply("b", "Listening", 1010)
    assert reply is not None and reply.prompt == "Listening"
    assert session.played("b", "Listening", 1090, finished=True)
    session.begin("c", "Next", 1100)
    assert not session.history[1].interrupted
    with pytest.raises(ValueError, match="fresh"):
        session.begin("a", "Duplicate", 1200)
    with pytest.raises(ValueError, match="monotonically"):
        session.reply("c", "Too early", 1080)
    with pytest.raises(ValueError, match="precede"):
        session.played("c", "Unplanned", 1150)


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "gwm_elysium.harness", *args], cwd=ROOT, text=True, capture_output=True, check=False
    )


def test_cli_selects_a_case_and_protects_prior_outputs(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(STUDIO.read_text() + json.dumps({"case_id": "other"}) + "\n")
    assert run_cli(cases).returncode != 0
    preview = run_cli(cases, "--case-id", "studio.lamp")
    assert preview.returncode == 0, preview.stderr
    trace = json.loads(preview.stdout)
    assert trace["mode"] == "offline_replay" and trace["segments"][0]["frame"] == 34
    out = tmp_path / "run"
    export = run_cli(STUDIO, "--out", out)
    assert export.returncode == 0, export.stderr
    assert json.loads((out / "timeline.json").read_text()) == trace
    target = out / "requests.jsonl"
    assert json.loads(target.read_text())["sample_frames"] == 158
    target.write_text("keep")
    assert run_cli(STUDIO, "--out", out).returncode != 0
    assert target.read_text() == "keep"
