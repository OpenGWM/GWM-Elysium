"""Exercise planning between a JSONL request and the renderer."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from gwm_elysium.cli import sample_command
from gwm_elysium.pe import Settings, adapter
from gwm_elysium.sampling import causal


def test_manifest_plans_media_and_timed_edits_once_per_render(tmp_path, monkeypatch):
    media = tmp_path / "inputs"
    media.mkdir()
    row = {
        "type": "video",
        "task_id": "reference_guided_editing_events",
        "text": "Use the red jacket.",
        "src_image_path": ["front.png", "back.png"],
        "src_video_path": "ride.mp4",
        "events": [{"at_seconds": 1, "prompt": "Turn left."}, {"at_seconds": 2, "prompt": "Stop."}],
        "output_path": "result.mp4",
    }
    manifest = tmp_path / "requests.jsonl"
    manifest.write_text(json.dumps(row))
    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/GWM-Elysium-v1"
    args = ["--requests", str(manifest), "--data-root", str(media), "--checkpoint", str(checkpoint)]
    jobs, edits = [], []

    def sampler(model, options):
        return SimpleNamespace(
            checkpoint=model,
            options=options,
            config=SimpleNamespace(data_processing={}),
            receipt={},
            sample_one=jobs.append,
        )

    def rewrite(opening, event, *, released, **kwargs):
        edits.append((opening, event, list(released)))
        return "Planned: " + event

    plan = Mock(return_value={"model_prompt": "Enhanced opening"})
    monkeypatch.setattr(causal, "CausalSampler", sampler)
    monkeypatch.setattr(Settings, "load", Mock(return_value=Mock()))
    monkeypatch.setattr(adapter, "run_core_request", plan)
    monkeypatch.setattr(adapter, "rewrite_event", rewrite)
    assert sample_command(args) == 0
    request = plan.call_args.args[0]
    assert request.route == ("reference_guided_editing", "av")
    assert request.pictures == (media / "front.png", media / "back.png")
    assert request.video == media / "ride.mp4"
    assert edits == [(row["text"], "Turn left.", []), (row["text"], "Stop.", ["Turn left."])]
    job = jobs[0]
    assert job.bucket[1:] == (768, 1344)
    assert job.sample["text"] == "Enhanced opening"
    assert job.sample["timed_plan"]["text_events"] == ("Planned: Turn left.", "Planned: Stop.")

    job.output.write_bytes(b"video")
    job.output.with_suffix(".mp4.json").write_text(json.dumps(job.key))
    assert sample_command([*args, "--resume"]) == 0
    assert len(jobs) == 1
    assert sample_command([*args, "--resume", "--pe", "off"]) == 0
    assert jobs[1].sample["text"] == row["text"]
    assert jobs[1].sample["timed_plan"]["text_events"] == ("Turn left.", "Stop.")
    plan.assert_called_once()
    assert len(edits) == 2
