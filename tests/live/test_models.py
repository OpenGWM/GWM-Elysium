"""Check model contracts on CPU without loading the model or accessing a network."""

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file


@pytest.fixture
def release(tmp_path):
    checker = import_module("gwm_elysium.live.check")
    engine = import_module("gwm_elysium.live.engine.dit_weights")
    base = tmp_path / "base"
    student = tmp_path / "student"
    student.mkdir()
    for name in ("transformer_ref", "text_encoder", "audio_vae", "vae", "processor", "tokenizer"):
        folder = base / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        save_file({"weight": torch.zeros(1)}, folder / "model.safetensors")
    for name, shift in (("scheduler", 12.0), ("audio_scheduler", 3.0)):
        (base / name).mkdir()
        (base / name / "scheduler_config.json").write_text(json.dumps({"shift": shift}))
    adapter = student / "lora_diffusion_pytorch_model.safetensors"
    save_file({"test.lora_down.weight": torch.ones(2, 4), "test.lora_up.weight": torch.ones(4, 2)}, adapter)
    saved = {
        "video_conditioning_version": "chunk-causal-v1",
        "train_mode": "sgf",
        "target_name": "attn.to_q",
        "ref_image_short_edge": 512,
        "ref_image_max_pixels": 262144,
        "chunk_latent_frames": 5,
        "window_chunks": 6,
        "audio_ar_layout_version": 1,
        "sgf_final_step_size_scale": 0.5,
    }
    (student / "resolved_args.json").write_text(json.dumps(saved))
    snapshot = {"audio": True, "camera": False, "ar": {"train_mode": "sgf", "sgf_final_step_size_scale": 0.5}}
    (student / "omni_config.json").write_text(json.dumps(snapshot))
    return SimpleNamespace(
        base=base,
        student=student,
        adapter=adapter,
        engine=engine,
        check=lambda: checker.check_models(str(base), str(student)),
        resolve=lambda: engine.resolve_contract(str(base), str(student)),
    )


def test_live_model_dir(release, monkeypatch):
    monkeypatch.setenv("GWM_MODEL_ROOT", "unused")
    release.check()
    _, cfg = release.resolve()
    assert cfg.model_path == release.base.resolve()
    root = release.base
    (root / "transformer_ref").rename(root / "transformer")
    with pytest.raises(FileNotFoundError, match="transformer_ref"):
        release.check()


@pytest.fixture
def native(release):
    root = release.base
    (root / "transformer_ref").rename(root / "transformer")
    for name in ("scheduler", "audio_scheduler"):
        (root / name).rename(root / f"unused_{name}")
    (root / "model_index.json").write_text(
        json.dumps({"_minimax_h3": {"sigma_shift_scales": {"video": 12.0, "audio": 3.0}}})
    )
    (root / "vae").rename(root / "video_vae")
    (root / "video_vae/config.json").write_text(
        json.dumps(
            {
                "source_path": ".",
                "source_safetensors_path": "model.safetensors",
                "latents_mean": [0.0] * 24,
                "latents_std": [1.0] * 24,
            }
        )
    )
    audio = root / "audio_vae"
    (audio / "config.json").write_text(
        json.dumps({"sample_rate": 32000, "latent_channels": 32, "latents_mean": [0.0] * 32, "latents_std": [1.0] * 32})
    )
    kwargs = {
        "decoder_type": "bigvgan",
        "attn_proj": True,
        "vae_latent_channels": 32,
        "sample_rate": 32000,
        "encoder_dim": 64,
        "encoder_rates": [2, 4, 4, 5, 5],
        "latent_dim": 2048,
        "decoder_dim": 1024,
        "decoder_rates": [5, 5, 2, 2, 2, 2, 2],
    }
    (audio / "metadata.json").write_text(json.dumps({"metadata": {"kwargs": kwargs}}))
    return release


def test_files_only_without_gpu(native, monkeypatch, capsys):
    from gwm_elysium.cli import main

    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("Unexpected CUDA probe"))
    args = ["check", "--files-only", "--model-dir", str(native.base), "--checkpoint", str(native.student)]
    assert main(args) == 0
    assert "video/audio shifts=12.0/3.0" in capsys.readouterr().out
    (native.base / "audio_vae/metadata.json").unlink()
    assert main(args) == 1
    assert "audio_vae/metadata.json" in capsys.readouterr().out


def test_native_video_statistics(native):
    path = native.base / "video_vae/config.json"
    data = json.loads(path.read_text())
    del data["latents_std"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="latents_std"):
        native.check()


@pytest.mark.parametrize("name", ["scheduler", "audio_scheduler"])
def test_missing_diffusers_clock(release, name):
    (release.base / name / "scheduler_config.json").unlink()
    with pytest.raises(FileNotFoundError, match=f"{name}/scheduler_config.json"):
        release.check()


def test_incomplete_sharded_download(release):
    index = release.base / "text_encoder/model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "model.safetensors", "b": "missing.safetensors"}}))
    with pytest.raises(FileNotFoundError, match="missing.safetensors"):
        release.check()


def test_lfs_pointer_instead_of_adapter(release):
    release.adapter.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="adapter header"):
        release.check()


@pytest.mark.parametrize(
    "filename", ["resolved_args.json", "omni_config.json", "lora_diffusion_pytorch_model.safetensors"]
)
def test_missing_student_file(release, filename):
    (release.student / filename).rename(release.student / "unrelated.safetensors")
    with pytest.raises((FileNotFoundError, ValueError)):
        release.check()


@pytest.mark.parametrize(
    "field,value",
    [
        ("chunk_latent_frames", 3),
        ("audio_ar_layout_version", 2),
        ("sgf_final_step_size_scale", 1.0),
        ("student_rope_mode", "sliding_local"),
        ("train_mode", "ar_tf"),
        ("num_denoising_steps", 2),
        ("transformer_path", "missing.safetensors"),
    ],
)
def test_reject_incompatible_metadata(release, field, value):
    metadata = release.student / "resolved_args.json"
    metadata.write_text(json.dumps({**json.loads(metadata.read_text()), field: value}))
    with pytest.raises((ValueError, FileNotFoundError)):
        release.resolve()


def test_base_or_override_changes_invalidate_cache(release):
    adapter, config = release.resolve()
    key = release.engine.cache_paths
    original = key("cache", adapter, config)
    (release.base / "transformer_ref/model.safetensors").write_bytes(b"new")
    changed = key("cache", adapter, config)
    assert changed != original
    adapter.settings["transformer_path"] = str(release.base / "copy.safetensors")
    Path(adapter.settings["transformer_path"]).write_bytes(b"override")
    assert key("cache", adapter, config) != changed


def test_snapshot_symlink_uses_neighboring_metadata(release):
    from gwm_elysium.live.check import check_models

    blob = release.adapter.rename(release.base / "blob")
    release.adapter.symlink_to(blob)
    check_models(str(release.base), str(release.adapter))


def test_detect_adapter_with_wrong_rank_before_loading(release):
    metadata = release.student / "resolved_args.json"
    metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "rank": 768}))
    with pytest.raises(ValueError, match="Expected LoRA rank 768"):
        release.check()
