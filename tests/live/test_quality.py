"""Inspect file editing, conditioning replay and muxed timestamps without model weights."""

import json
from types import SimpleNamespace

import av
import numpy as np
import pytest
from PIL import Image

from gwm_elysium import CoreRequest, prepare
from gwm_elysium.live.engine.inputs import sample_chunks
from gwm_elysium.live.engine.recording import quality_recording, write_av_mp4
from gwm_elysium.live.options import hardware_defaults, parse_args
from gwm_elysium.live.quality import read_reference, run_quality_job
from gwm_elysium.pe.live import LiveConditioningPlanner, PlannerConfig

BASE = ["--model-dir", "base", "--checkpoint", "model"]


def render_identity(session):
    assert session.quality and not session.pace_sample
    with quality_recording(session) as writer:
        for frames, _ in sample_chunks(session):
            writer.push_chunk(frames, np.zeros((2, 23000), dtype=np.float32))
    session.done_ev.set()


def test_render_and_replay_one_unpadded_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PE_BASE_URL", "https://example.invalid/v1")
    source, output = tmp_path / "source.mp4", tmp_path / "render.mp4"
    write_av_mp4(source, np.zeros((20, 64, 64, 3), dtype=np.uint8))
    flags = [
        *BASE,
        "--mode",
        "quality",
        "--input",
        str(source),
        "--output",
        str(output),
        "--width",
        "64",
        "--height",
        "64",
    ]
    instruction = "把外套换成蓝色。"
    args = parse_args([*flags, "--instruction", instruction, "--decode", "taeh3"])
    hardware_defaults(args, 140)
    assert (args.fused, args.crf, args.decode, args.pe) == (0, 10, "exact", "api")
    host = SimpleNamespace(
        pe=LiveConditioningPlanner(PlannerConfig(mode=args.pe)),
        audio_capable=True,
        start_session=render_identity,
        check_session_vram_admission=lambda *_: None,
        topology_name="cpu",
        dit_attn_backend="sdpa",
        dit_fp8_enabled=False,
        qwen_fp8_enabled=False,
        rope_mode="sliding_local",
    )
    result = run_quality_job(host, args)
    assert result == json.loads((tmp_path / "render.mp4.json").read_text())
    assert result["input_frames"] == result["output_frames"] == 20
    assert result["output_audio_samples"] == round(20 * 32000 / 24)
    with av.open(str(output)) as media:
        assert len(list(media.decode(video=0))) == 20
        assert media.streams.audio[0].codec_context.sample_rate == 32000
    record = prepare(CoreRequest("general_v2v", instruction, video=source), output, pe="api")
    assert record["text"] == result["compiled_prompt"]
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(record["text"])
    replay = parse_args([*flags, "--compiled-prompt", str(prompt)])
    hardware_defaults(replay, 140)
    assert run_quality_job(host, replay)["compiled_prompt"] == record["text"]
    replay.output = prompt
    with pytest.raises(ValueError, match="overwrite input"):
        run_quality_job(host, replay)
    assert prompt.read_text() == record["text"]
    replay.output = source
    with pytest.raises(ValueError, match="overwrite input"):
        run_quality_job(host, replay)


def test_references_and_hardware_defaults(tmp_path):
    ref = tmp_path / "person:1.jpg"
    Image.new("RGB", (4, 4)).save(ref)
    item = read_reference(f"{ref}:clothing:coat:color: blue")
    assert (item["role"], item["source_target"], item["description"]) == ("clothing", "coat", "color: blue")
    args = parse_args([*BASE, "--gpus", "4"])
    hardware_defaults(args, 45)
    assert (args.width, args.height, args.kv_window, args.pe) == (1344, 768, 2, "fast")
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--mode", "quality", "--input", "test.mp4"])
