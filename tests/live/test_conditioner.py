"""Check conditioner precision and the vision patch projection without loading Qwen3-VL."""

from types import SimpleNamespace

import pytest
import torch

from gwm_elysium.core.qwen_features import linear_patch_embed
from gwm_elysium.live.engine.encoding import use_fp8_conditioner


@pytest.mark.parametrize(
    "requested, gib, expected", [(None, 48, True), (1, 48, True), (None, 140, False), (0, 140, False), (1, 140, True)]
)
def test_fp8_conditioner_follows_memory_unless_requested(requested, gib, expected):
    assert use_fp8_conditioner(requested, gib * 2**30) is expected


def test_small_gpu_rejects_bf16_conditioner():
    with pytest.raises(ValueError, match="FP8 conditioner"):
        use_fp8_conditioner(0, 48 * 2**30)


class PatchEmbed(torch.nn.Module):
    def __init__(self, stride=(2, 16, 16)):
        super().__init__()
        self.proj = torch.nn.Conv3d(3, 32, (2, 16, 16), stride=stride)

    def forward(self, pixels):
        return self.proj(pixels.view(-1, 3, 2, 16, 16)).view(-1, 32)


def encoder(embed):
    return SimpleNamespace(model=SimpleNamespace(visual=SimpleNamespace(patch_embed=embed)))


@torch.no_grad()
def test_linear_patch_embed_matches_conv3d():
    embed, pixels = PatchEmbed(), torch.randn(12, 3 * 2 * 16 * 16)
    expected = embed(pixels)
    linear_patch_embed(encoder(embed), version="2.9.1+cu128")
    assert "forward" in vars(embed)
    torch.testing.assert_close(embed(pixels), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("version, stride", [("2.8.0", (2, 16, 16)), ("2.10.0", (2, 16, 16)), ("2.9.1", (2, 8, 8))])
def test_linear_patch_embed_keeps_other_convolutions(version, stride):
    embed = PatchEmbed(stride)
    linear_patch_embed(encoder(embed), version=version)
    assert "forward" not in vars(embed)
