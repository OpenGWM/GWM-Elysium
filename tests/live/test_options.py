"""Check VAE placement before launch and inside torchrun workers."""

import pytest

from gwm_elysium.live.options import hardware_defaults, parse_args

BASE = ["--model-dir", "base", "--checkpoint", "adapter"]
FILE = ["--mode", "quality", "--input", "in.mp4", "--output", "out.mp4", "--instruction", "Change the lighting."]


@pytest.mark.parametrize("mode, fused, crf", [([], 1, 16), (FILE, 0, 10)])
@pytest.mark.parametrize(
    "profile, vram, window", [("1gpu_h200", 140, 6), ("4gpu_ada", 48, 2), ("8gpu_h200", 140, 8), ("16gpu_h200", 140, 8)]
)
def test_edit_profiles_default_to_768p(monkeypatch, mode, fused, crf, profile, vram, window):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    args = parse_args([*BASE, "--profile", profile, *mode])
    hardware_defaults(args, vram)
    assert (args.width, args.height) == (1344, 768)
    assert (args.decode, args.fused, args.crf) == ("exact", fused, crf)
    assert (args.kv_window, args.refresh_chunks, args.audio) == (window, 9, 1)


@pytest.mark.parametrize("profile", ["1gpu_h200", "8gpu_h200"])
def test_explicit_h200_profiles_select_fast_planning(profile, monkeypatch):
    monkeypatch.setenv("PE_BASE_URL", "https://example.invalid/v1")
    flags = [*BASE, *FILE, "--profile", profile]
    assert parse_args(flags).pe == "fast"
    assert parse_args([*flags, "--pe", "auto"]).pe == "api"


@pytest.mark.parametrize("gpus, sharded", [(1, 0), (4, 0), (8, 1), (16, 1)])
def test_decoder_placement_follows_world_size(gpus, sharded, monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    args = [*BASE, "--gpus", str(gpus)]
    assert parse_args(args).dist_vae_decode == sharded
    monkeypatch.setenv("WORLD_SIZE", str(gpus))
    worker = parse_args(BASE)
    assert (worker.gpus, worker.dist_vae_decode) == (gpus, sharded)


def test_decoder_profile_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    profile = tmp_path / "profile.yaml"
    flags = [*BASE, "--profile", str(profile)]
    profile.write_text("gpus: 4\ndist_vae_decode: true\n")
    assert parse_args(flags).dist_vae_decode == 1
    assert parse_args([*flags, "--dist-vae-decode", "-1"]).dist_vae_decode == 0
    profile.write_text("gpus: 8\ndist_vae_decode: 'off'\n")
    assert parse_args(flags).dist_vae_decode == 0
    profile.write_text("gpus: 8\ndist_vae_decode: -1\n")
    assert parse_args(flags).dist_vae_decode == 1
    assert parse_args([*flags, "--dist-vae-decode", "0"]).dist_vae_decode == 0
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert parse_args(flags).dist_vae_decode == 0
    assert parse_args([*flags, "--dist-vae-decode", "1"]).dist_vae_decode == 1
