"""A render must leave all source files intact across requests and shards."""

import json
import wave
from unittest.mock import Mock

import pytest

from gwm_elysium import sampling
from gwm_elysium.core.data import probe
from gwm_elysium.sampling import SamplingOptions, causal
from gwm_elysium.sampling.requests import read_inputs


def test_single_request_checks_paths_before_planning(tmp_path, monkeypatch):
    from gwm_elysium import CoreRequest, prepare
    from gwm_elysium.pe import Settings

    image = tmp_path / "opening.png"
    image.touch()
    monkeypatch.setattr(Settings, "load", Mock(side_effect=AssertionError("Planner called before path validation")))
    with pytest.raises(ValueError, match="overwrite input"):
        prepare(CoreRequest("image_and_text_to_av", "A boat.", pictures=(image,)), image, pe="gemini")


def test_inline_source_alias_is_rejected_before_model_load(tmp_path, monkeypatch):
    source = tmp_path / "ride.mp4"
    source.write_bytes(b"original")
    alias = tmp_path / "edited.mp4"
    alias.symlink_to(source)
    sampler = Mock(side_effect=AssertionError("Model loaded before checking input paths"))
    monkeypatch.setattr(causal, "CausalSampler", sampler)
    record = {"src_video_path": str(source), "output_path": str(alias)}
    with pytest.raises(ValueError, match="overwrite input"):
        sampling.run(Mock(), SamplingOptions(), record=record)
    sampler.assert_not_called()
    assert source.read_bytes() == b"original"


@pytest.mark.parametrize(
    "media",
    [
        {"src_image_path": '["first.png", "clip.mp4"]'},
        {"src_video_path": ["one.mp4", "clip.mp4"]},
        {"control_video_path": "clip.mp4"},
        {"video_path": ["opening.mp4", "Turn left.", "clip.mp4"]},
    ],
)
def test_collision_across_shards_respects_data_root(tmp_path, media):
    manifest = tmp_path / "jobs.jsonl"
    rows = [{"output_path": "media/clip.mp4"}, {"output_path": "result.mp4", **media}]
    manifest.write_text("\n".join(map(json.dumps, rows)))
    for shard in (0, 1):
        options = SamplingOptions(data_root=tmp_path / "media", num_shards=2, shard=shard, fast=True)
        with pytest.raises(ValueError, match="overwrite input"):
            read_inputs(manifest, None, options)


def test_timeline_text_is_not_a_media_path(tmp_path):
    manifest = tmp_path / "jobs.jsonl"
    item = {"video_path": ["first.mp4", "Switch the lamp on.", "last.mp4"], "output_path": "Switch the lamp on."}
    manifest.write_text(json.dumps(item))
    assert read_inputs(manifest, None, SamplingOptions()) == ([(1, item)], 0)


@pytest.mark.parametrize("suffix", [".json", ".err"])
def test_receipts_and_error_files_cannot_overwrite_inputs_or_another_output(tmp_path, suffix):
    output = "clip.mp4"
    manifest = tmp_path / (output + suffix)
    manifest.write_text(json.dumps({"output_path": output}))
    with pytest.raises(ValueError, match="overwrite input"):
        read_inputs(manifest, None, SamplingOptions())

    manifest = tmp_path / "jobs.jsonl"
    manifest.write_text("\n".join(json.dumps({"output_path": p}) for p in (output, output + suffix)))
    with pytest.raises(ValueError, match="share output"):
        read_inputs(manifest, None, SamplingOptions())


def test_audio_file_is_a_recoverable_video_input_error(tmp_path):
    path = tmp_path / "sound.wav"
    with wave.open(str(path), "wb") as source:
        source.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        source.writeframes(bytes(3200))
    with pytest.raises(ValueError, match="sound.wav.*no video stream"):
        probe(str(path))
