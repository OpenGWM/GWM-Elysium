"""Check VAE placement before launch and inside torchrun workers."""

import pytest

from gwm_elysium.live.options import parse_args

BASE = ["--model-dir", "base", "--checkpoint", "adapter"]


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
