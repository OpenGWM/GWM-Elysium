"""Check mode and hardware defaults before launch and inside torchrun workers."""

import pytest

from gwm_elysium.live.options import hardware_defaults, parse_args

BASE = ["--model-dir", "base", "--checkpoint", "adapter"]
FILE = ["--mode", "quality", "--input", "in.mp4", "--output", "out.mp4", "--instruction", "Change the lighting."]


@pytest.mark.parametrize("mode, fused, crf, rope", [([], 1, 16, "sliding_local"), (FILE, 0, 10, "auto")])
@pytest.mark.parametrize(
    "profile, vram, window", [("1gpu_h200", 140, 6), ("4gpu_ada", 48, 2), ("8gpu_h200", 140, 8), ("16gpu_h200", 140, 8)]
)
def test_edit_profile_defaults(monkeypatch, mode, fused, crf, rope, profile, vram, window):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    args = parse_args([*BASE, "--profile", profile, *mode])
    hardware_defaults(args, vram)
    assert (args.width, args.height) == (1344, 768)
    assert (args.decode, args.fused, args.crf) == ("exact", fused, crf)
    assert (args.kv_window, args.refresh_chunks, args.audio) == (window, 15 if rope == "sliding_local" else 9, 1)
    assert args.rope_mode == rope


def test_rope_override_precedence(tmp_path):
    profile = tmp_path / "profile.yaml"
    profile.write_text("rope_mode: native_absolute\n")
    flags = [*BASE, "--profile", str(profile)]
    assert parse_args(flags).rope_mode == "native_absolute"
    assert parse_args([*flags, "--rope-mode", "auto"]).rope_mode == "auto"
    assert parse_args([*BASE, *FILE, "--rope-mode", "sliding_local"]).rope_mode == "sliding_local"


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


@pytest.mark.parametrize("conflict", [["--pe", "shared"], ["--offload-vlm"]])
def test_fp8_conditioner_needs_a_resident_encoder(conflict, capsys):
    assert parse_args(BASE).fp8_qwen is None
    assert parse_args([*BASE, "--fp8-qwen", "1"]).fp8_qwen == 1
    with pytest.raises(SystemExit):
        parse_args([*BASE, "--fp8-qwen", "1", *conflict])
    assert "--fp8-qwen 1 needs a resident conditioner" in capsys.readouterr().err
