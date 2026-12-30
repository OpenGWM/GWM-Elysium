"""Public route selection and preview without GPU access."""

import json
from unittest.mock import Mock

import pytest

from gwm_elysium import Checkpoint, CoreRequest, Cue, prepare
from gwm_elysium.cli import main
from gwm_elysium.core.tasks import adapt_record


def test_preview_has_no_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(
        [
            "generate",
            "--dry-run",
            "--task",
            "t2v",
            "--audio-mode",
            "av",
            "--prompt",
            "A boat.",
            "--event",
            "1000",
            "The sail rises.",
        ]
    )
    record = json.loads(capsys.readouterr().out)
    assert record["text"] == "A boat." and record["task_id"] == "t2va_events"
    assert (record["sample_width"], record["sample_height"]) == (1344, 768)
    assert record["events"][0]["prompt"] == "The sail rises."
    assert record["sample_frames"] == 158 and record["events"][0]["at_seconds"] == 34 / 24
    assert not list(tmp_path.iterdir())


def test_paper_name_and_sampler_id_share_the_timed_route(tmp_path):
    from gwm_elysium.harness import Timeline

    cue = Cue("wave", 1000, "She raises her right hand.")
    record = Timeline("text_to_av", 3000, "A guide.", (cue,)).request({})
    assert record["task_id"] == "t2va_events"
    manifest = tmp_path / "requests.jsonl"
    named = {**record, "task_id": "text_to_av_events"}
    assert adapt_record(named, manifest) == adapt_record(record, manifest)


def test_manifest_proxy_requires_control_and_accepts_an_optional_first_frame(tmp_path):
    manifest = tmp_path / "clips.jsonl"
    record = {"type": "video", "task_id": "proxy_video_rendering", "text": "A moving train."}
    with pytest.raises(ValueError, match="control_video_path"):
        adapt_record({**record, "src_image_path": "train.png"}, manifest)
    record["control_video_path"] = "control.mp4"
    proxy = adapt_record(record, manifest)
    assert proxy["control_video"] == str(tmp_path / "control.mp4")
    assert proxy["src_images"] == []
    anchored = adapt_record({**record, "src_image_path": "train.png"}, manifest)
    assert anchored["src_images"] == [str(tmp_path / "train.png")]
    assert anchored["ref_images"] == []


def test_null_task_in_batch_is_a_record_error(tmp_path):
    with pytest.raises(ValueError, match="task_id"):
        adapt_record({"task_id": None, "type": "video"}, tmp_path / "clips.jsonl")


def test_multiref_timeline_uses_one_ordered_binding(tmp_path):
    media = [tmp_path / name for name in ("source.mp4", "z.png", "a.png")]
    for path in media:
        path.touch()
    request = CoreRequest("multi_va_edit", "Change the jacket.", pictures=tuple(media[1:]), video=media[0])
    result = prepare(request, "clip.mp4", pe="off", events=(Cue("edit", 1200, "The jacket turns blue."),))
    assert result["task_id"] == "multiref_va_edit_events"
    assert (result["sample_width"], result["sample_height"]) == (1344, 768)
    assert result["src_image_path"] == [str(path) for path in media[1:]]
    assert result["src_video_path"] == str(media[0])


def adapter(tmp_path, *, audio=True, **options):
    settings = {
        "train_mode": "sgf",
        "num_denoising_steps": 4,
        "video_conditioning_version": "chunk-causal-v1",
        "chunk_latent_frames": 5,
        "window_chunks": 6,
        "target_name": "attn.to_q",
        "ref_image_short_edge": 512,
        "ref_image_max_pixels": 262144,
        **options,
    }
    (tmp_path / "resolved_args.json").write_text(json.dumps(settings))
    (tmp_path / "omni_config.json").write_text(json.dumps({"audio": audio, "ar": {"num_denoising_steps": 4}}))
    return tmp_path


@pytest.mark.parametrize(
    "options",
    [
        {"train_mode": "fm"},
        {"train_mode": "ar_tf"},
        {"audio": False},
        {"num_denoising_steps": 8},
        {"sgf_variant": "custom"},
        {"audio_ar_layout_version": 2},
        {"sgf_final_step_size_scale": 0.5},  # Disagrees with the default in omni_config.
        {"student_rope_mode": "sliding_local"},
    ],
)
def test_only_four_step_audio_video_adapters(tmp_path, options):
    with pytest.raises(ValueError):
        Checkpoint.read(adapter(tmp_path, **options))


@pytest.mark.parametrize("fast", [False, True])
def test_manifest_uses_the_same_sampler(tmp_path, monkeypatch, fast):
    from gwm_elysium import sampling

    run = Mock(return_value=0)
    monkeypatch.setattr(sampling, "run", run)
    main(
        [
            "sample",
            "--checkpoint",
            str(adapter(tmp_path)),
            "--requests",
            "jobs.jsonl",
            "--seed",
            "7",
            *(["--fast"] if fast else []),
        ]
    )
    checkpoint, options = run.call_args.args
    assert checkpoint.settings["train_mode"] == "sgf" and checkpoint.config["audio"]
    assert options.fast == fast and options.seed == 7
    assert options.pe == "auto" and options.event_pe is None
    assert str(run.call_args.kwargs["requests"]) == "jobs.jsonl"


@pytest.mark.parametrize("flag", ["--num-steps", "--mode", "--stream"])
def test_removed_sampler_flags_are_rejected(tmp_path, flag):
    with pytest.raises(SystemExit) as exc:
        main(["sample", "--checkpoint", str(tmp_path), "--requests", "jobs.jsonl", flag])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"text_events_trained": False}, "timed prompts"),
        ({"text_event_position_version": "old"}, "position format"),
        ({"text_event_encoding": "unknown"}, "prompt encoding"),
    ],
)
def test_reject_events_before_api_or_gpu(tmp_path, overrides, error):
    settings = {
        "text_events_trained": True,
        "text_event_position_version": "interleaved-rope-v1",
        "text_event_encoding": "suffix",
        **overrides,
    }
    checkpoint = Checkpoint.read(adapter(tmp_path, **settings))
    with pytest.raises(ValueError, match=error):
        prepare(
            CoreRequest("t2v", "Wind."),
            "clip.mp4",
            checkpoint=checkpoint,
            pe="api",
            events=(Cue("rain", 1000, "It rains."),),
        )


def test_video_timing_contract_checked_before_api(tmp_path, monkeypatch):
    from gwm_elysium.pe import adapter as pe

    source = tmp_path / "source.mp4"
    source.touch()
    request = CoreRequest("v2v", "Keep the camera fixed.", video=source)
    saved = {
        "text_events_trained": True,
        "text_event_encoding": "suffix",
        "text_event_position_version": "interleaved-rope-v1",
    }
    monkeypatch.setattr(pe, "compile_text", lambda *a, **kw: pytest.fail("Unexpected planner call"))
    events = (Cue("rain", 1000, "It rains."),)
    with pytest.raises(ValueError, match="video_only"):
        prepare(request, "clip.mp4", checkpoint=Checkpoint.read(adapter(tmp_path, **saved)), pe="api", events=events)
    saved["qwen_chunk_presentation"] = "video_only"
    record = prepare(
        request, "clip.mp4", checkpoint=Checkpoint.read(adapter(tmp_path, **saved)), events=events, pe="off"
    )
    assert record["task_id"] == "general_v2v_events"
    assert (record["sample_width"], record["sample_height"]) == (1344, 768)


def test_offline_tasks_share_the_768p_canvas_and_allow_overrides(tmp_path):
    source = tmp_path / "input.mp4"
    source.touch()
    edit = CoreRequest("live_video_editing", "Make it rain.", video=source)
    custom = prepare(edit, "out.mp4", width=832, height=480)
    assert (custom["sample_width"], custom["sample_height"]) == (832, 480)
    for task in (CoreRequest("t2v", "Rain."), CoreRequest("proxy_video_rendering", "Rain.", video=source)):
        generated = prepare(task, "out.mp4", pe="off")
        assert (generated["sample_width"], generated["sample_height"]) == (1344, 768)


@pytest.mark.parametrize("field", ["audio_path", "src_audio_path"])
def test_sampler_does_not_silently_ignore_input_audio(tmp_path, field):

    record = {"type": "video", "task_id": "t2va", "text": "A bell rings.", field: "bell.wav"}
    with pytest.raises(ValueError, match="soundtrack"):
        adapt_record(record, tmp_path / "requests.jsonl")
