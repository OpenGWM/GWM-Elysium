"""Public prompt API, sampler aliases and ordered media."""

import base64
import io
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import av
import pytest
from PIL import Image

from gwm_elysium.pe import CoreRequest, Settings, api_client, captions, infer, media, rewrite_prompt, run_core_request
from gwm_elysium.pe.prompts import SYSTEM_PROMPT
from gwm_elysium.pe.task_specs import (
    CORE_VERSION,
    FIRST_FRAME,
    LIVE_EDIT,
    PROXY,
    REFERENCE_EDIT,
    REFERENCE_GEN,
    SAMPLER_TASKS,
    TASKS,
    TEXT,
    build_user_content,
    schema,
    user_text,
)

from .prompt_cases import API_CASES, EDIT, SUMMARY, example

SETTINGS = Settings("https://example.invalid/v1", "mock", "unused")


def decode(url):
    assert url.startswith("data:image/jpeg;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def make_video(tmp_path):
    path = tmp_path / "source.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.codec_context.width, stream.codec_context.height = 128, 64
        for i in range(32):
            frame = av.VideoFrame.from_image(Image.new("RGB", (128, 64), (i * 8, 0, 0)))
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def test_real_frames(tmp_path):
    source = make_video(tmp_path)
    step = CoreRequest(PROXY, EDIT, video=source)
    frames = media.extract_video_frames(source)
    with av.open(str(source)) as container:
        times = [frame.time for frame in container.decode(video=0)]
    assert len(frames) == 6
    start, end = times[0], times[-1]
    assert start is not None and end is not None
    assert frames[0][0] == 0 and frames[-1][0] == end - start
    for i, (ts, url) in enumerate(frames):
        assert abs(ts - frames[-1][0] * i / 5) <= 0.05
        assert max(decode(url).size) <= 768
    parts = build_user_content(step, 3)
    assert parts[2]["text"] == "Frame 1/3 (t=0.00s)"
    assert parts[-2]["text"] == "Frame 3/3 (t=end)"
    with pytest.raises(ValueError):
        media.extract_video_frames(source, 1)
    assert media._sample_indices([0], 3) == [0, 0, 0]
    assert media._sample_indices([0, 0.2, 0.3, 1.1, 2.0], 3) == [0, 3, 4]


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(path)
    return path


def test_picture_order_and_size(tmp_path, picture):
    other = tmp_path / "wall.png"
    Image.new("RGB", (2048, 1024), "blue").save(other)
    step = CoreRequest(REFERENCE_GEN, SUMMARY, pictures=(picture, other))
    parts = build_user_content(step)
    assert [p["text"] for p in parts[1::2]] == ["<Picture 1>", "<Picture 2>"]
    assert decode(parts[2]["image_url"]["url"]).size == (32, 32)
    image = decode(parts[4]["image_url"]["url"])
    assert image.size == (1024, 512) and image.mode == "RGB"


@pytest.mark.parametrize("task,count", API_CASES)
def test_canonical_task_message(task, count, picture, tmp_path, monkeypatch):
    video = make_video(tmp_path) if TASKS[task].video_role else None
    request, fields = example(task, count, picture, video)
    chat = Mock(return_value=(json.dumps(fields), "local"))
    monkeypatch.setattr(api_client, "call_chat", chat)
    result = run_core_request(request, settings=SETTINGS, num_frames=3)
    chat.assert_called_once()
    cfg, messages, _ = chat.call_args.args
    assert cfg == SETTINGS and messages[0]["content"] == SYSTEM_PROMPT
    parts = messages[1]["content"]
    instruction = parts[0]["text"]
    assert instruction.startswith(f"Task {task} ({TASKS[task].display_name}).")
    assert json.loads(instruction.splitlines()[-1]) == schema(task, count)
    if video:
        assert parts[1]["text"] == f"<Video 1> ({TASKS[task].video_role})"
    assert result["task_family"] == task
    assert not captions.validate_official_prompt(result["model_prompt"], task, count)
    meta = result["pe_meta"]
    assert meta["images"] == count and meta["frames"] == (3 if video else 0)
    assert meta["request_ids"] == ["local"] and meta["attempts"] == 1


@pytest.mark.parametrize(
    "task,alias",
    [
        (TEXT, "t2v"),
        (TEXT, "t2va"),
        (FIRST_FRAME, "ti2v"),
        (FIRST_FRAME, "ti2va"),
        (REFERENCE_GEN, "multiref_video_gen"),
        (REFERENCE_GEN, "multi_va_gen"),
        (REFERENCE_EDIT, "multiref_video_edit"),
        (REFERENCE_EDIT, "multi_va_edit"),
        (PROXY, "image_proxy_video"),
    ],
)
def test_sampler_route_keeps_identical_compiler_input(task, alias, picture, tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    request, _ = example(task, TASKS[task].min_pictures, picture, source)
    routed = replace(request, task=alias)
    assert user_text(request) == user_text(routed)
    assert routed.route[0] == task
    assert SAMPLER_TASKS[routed.route] == alias.replace("multi_", "multiref_")


@pytest.mark.parametrize("task", [LIVE_EDIT, "v2v", "general_v2v", "instruction_edit"])
@pytest.mark.parametrize(
    "prompt", ["Make it blue.", "Mute the dialogue.", "换成蓝色。", "  Keep framing.\nLower the sound.  "]
)
def test_local_edit_never_decodes_or_calls_chat(task, prompt, tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"not a decodable video")
    forbidden = Mock(side_effect=AssertionError("Unexpected API or media access"))
    monkeypatch.setattr(Settings, "load", forbidden)
    monkeypatch.setattr(api_client, "run_with_validation", forbidden)
    monkeypatch.setattr(media, "extract_video_frames", forbidden)
    monkeypatch.setattr(infer, "build_user_content", forbidden)
    result = rewrite_prompt(task, prompt, video=source)
    assert result["model_prompt"] == captions.TEMPLATE.replace("{EDIT_INSTRUCTION}", prompt.strip())
    assert not captions.validate_official_prompt(result["model_prompt"], LIVE_EDIT)
    assert captions.is_compiled_prompt(result["model_prompt"])
    assert result["task_family"] == LIVE_EDIT and result["audio_mode"] == "none"
    assert result["pe_meta"] == {
        "compiler_version": CORE_VERSION,
        "attempts": 0,
        "request_ids": [],
        "offline_template": True,
        "images": 0,
        "frames": 0,
    }
    preview = rewrite_prompt(task, prompt, video=source, dry_run=True)
    assert preview["model_prompt"] is None and preview["pe_meta"]["dry_run"]
    forbidden.assert_not_called()


def test_local_edit_no_model_schema(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    req = CoreRequest(LIVE_EDIT, EDIT, video=source)
    with pytest.raises(ValueError, match="no model response"):
        build_user_content(req)
    with pytest.raises(ValueError, match="locally"):
        api_client.run_with_validation(req, "", [], SETTINGS)


@pytest.mark.parametrize(
    "bad", ["", "  ", "{EDIT_INSTRUCTION}", "a ``` b", "## Title", "edit_instruction: text", "Keep it.\nSUMMARY : text"]
)
def test_template_injection(bad, tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    with pytest.raises(ValueError):
        rewrite_prompt(LIVE_EDIT, bad, video=source, dry_run=True)


@pytest.mark.parametrize(
    "task,count",
    [
        (TEXT, 1),
        (FIRST_FRAME, 0),
        (LIVE_EDIT, 1),
        (PROXY, 2),
        (REFERENCE_GEN, 0),
        (REFERENCE_GEN, 10),
        (REFERENCE_EDIT, 0),
        (REFERENCE_EDIT, 10),
    ],
)
def test_picture_limits(task, count, picture):
    with pytest.raises(ValueError, match="picture"):
        rewrite_prompt(task, SUMMARY, pictures=(picture,) * count, dry_run=True)


@pytest.mark.parametrize("task", [LIVE_EDIT, REFERENCE_EDIT, PROXY])
def test_single_source_file(task, picture, tmp_path):
    request = CoreRequest(task, EDIT, pictures=(picture,) * TASKS[task].min_pictures)
    with pytest.raises(ValueError, match="video"):
        run_core_request(request, dry_run=True)
    for invalid in (tmp_path, tmp_path / "missing"):
        with pytest.raises(FileNotFoundError, match="regular file"):
            run_core_request(replace(request, video=invalid), dry_run=True)


def test_cli(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    args = [sys.executable, "-m", "gwm_elysium.pe.infer", "--task", LIVE_EDIT, "--prompt", EDIT, "--video", str(source)]
    run = subprocess.run(args, cwd=Path(__file__).resolve().parents[2], check=True, capture_output=True, text=True)
    assert not run.stderr
    assert json.loads(run.stdout) == rewrite_prompt(LIVE_EDIT, EDIT, video=source)
