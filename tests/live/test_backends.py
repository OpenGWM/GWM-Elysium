"""CPU checks for live kernel selection, attention visibility and VAE fallback."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from gwm_elysium.core.ar.vae_fast import GraphDecode, cast_vae, fuse_decoder, fuse_encoder
from gwm_elysium.models import attention_utils
from gwm_elysium.models.compilation import CompiledOp
from gwm_elysium.models.video_decoder import MiniMaxH3VideoViTDecoder3d
from gwm_elysium.models.video_encoder import MiniMaxH3VideoCausalConv3d, MiniMaxH3VideoEncoder3d


def test_ada_uses_fa2_even_when_hopper_extension_is_present(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(attention_utils, "optional_backend", lambda name: name)
    assert attention_utils.flash_backends.__wrapped__(torch.device("cuda:0")) == (None, "flash_attn")


def test_hopper_decoder_and_dit_use_different_kernels(monkeypatch):
    fa2 = SimpleNamespace(flash_attn_func=lambda q, *args, **kwargs: q + 2)
    fa3 = SimpleNamespace(flash_attn_func=lambda q, *args, **kwargs: (q + 3, None))
    monkeypatch.setattr(attention_utils, "flash_backends", lambda device: (fa3, fa2))
    half = torch.zeros((1, 1, 1, 1), dtype=torch.float16)
    bf = half.bfloat16()
    assert attention_utils.attention(half, half, half).item() == 2
    assert attention_utils.attention(bf, bf, bf).item() == 3
    assert attention_utils.attention(bf, bf, bf, fa_version=2).item() == 2
    assert attention_utils.attention(bf, bf, bf, attention_type="SDPA").item() == 0


def test_sdpa_aligns_ragged_windows_and_preserves_additive_bias():
    q = torch.zeros(2, 3, 2, 1)
    k = torch.zeros(2, 5, 1, 1)
    v = torch.arange(1.0, 6.0).reshape(1, 5, 1, 1).expand_as(k)
    bias = torch.tensor([[0, 2.0, 1, -torch.inf, 0], [0, -torch.inf, 0, 0, 0]])
    out = attention_utils.attention(
        q,
        k,
        v,
        q_lens=torch.tensor([2, 3]),
        k_lens=torch.tensor([4, 2]),
        attn_mask=bias,
        causal=True,
        window_size=(1, -1),
    )
    # First sequence is aligned to key 2. The first row of the second has no visible key.
    weighted = torch.softmax(bias[0, 1:3], dim=0) @ torch.tensor([2.0, 3.0])
    expected = torch.tensor([[weighted, 3.0, 0.0], [0.0, 1.0, 1.0]])
    torch.testing.assert_close(out, expected[:, :, None, None].expand_as(out))


def test_compiler_failure_retries_eager_once_and_keeps_oom_visible(monkeypatch):
    monkeypatch.delenv("GWM_COMPILE", raising=False)
    compiler = Mock(return_value=Mock(side_effect=RuntimeError("missing compiler")))
    monkeypatch.setattr(torch, "compile", compiler)
    op = CompiledOp(abs)
    with pytest.warns(UserWarning, match="missing compiler"):
        assert op(-2) == 2
    assert op(-3) == 3
    compiler.assert_called_once()

    compiler.side_effect = torch.OutOfMemoryError()
    with pytest.raises(torch.OutOfMemoryError):
        CompiledOp(abs)(-2)
    monkeypatch.setenv("GWM_COMPILE", "off")
    assert CompiledOp(abs)(-2) == 2


@torch.no_grad()
def test_fused_vae_without_compiler_matches_codec(monkeypatch):
    monkeypatch.setattr(torch, "compile", Mock(side_effect=AssertionError("disabled")))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        encoder = MiniMaxH3VideoEncoder3d(
            out_channels=4,
            block_out_channels=(4,),
            layers_per_block=1,
            norm_num_groups=2,
        )
        decoder = MiniMaxH3VideoViTDecoder3d(
            in_channels=4,
            patch_size=2,
            patch_size_t=1,
            num_layers=1,
            num_attention_heads=2,
            attention_head_dim=8,
        )
        for name, parameter in decoder.named_parameters():
            if name.endswith(("scale1", "scale2")):
                parameter.fill_(0.5)
        video = torch.randn(1, 3, 3, 6, 8)
    vae = SimpleNamespace(encoder=encoder, decoder=decoder)
    latent = encoder(video)
    decoded = decoder(latent)
    fuse_encoder(vae, compile_ops=False)
    fuse_decoder(vae, compile_ops=False)
    torch.testing.assert_close(encoder(video), latent)
    torch.testing.assert_close(decoder(latent), decoded)


def test_eager_quality_encoder_limits_convolution_indexing():
    layer = MiniMaxH3VideoCausalConv3d(3, 4, 3)
    cast_vae(layer)
    assert layer.max_conv_elements == 2**31 - 1


def test_codec_replay_bounds_shared_pool_and_returns_independent_frames(monkeypatch):
    codec = GraphDecode(torch.neg, max_entries=2)
    released = []

    def capture(window):
        static, out = window.clone(), window.clone()
        graph = SimpleNamespace(
            replay=lambda: out.copy_(codec.decode(static)), reset=lambda: released.append(static.shape)
        )
        return graph, static, out

    monkeypatch.setattr(codec, "capture", capture)
    first = codec(torch.ones(1))
    codec(torch.zeros(1))
    torch.testing.assert_close(first, -torch.ones(1))
    codec(torch.ones(2))
    codec(torch.ones(3))
    assert list(codec.graphs) == [(3,)]
    assert released == [(1,), (2,)]
    codec.clear()
    assert released == [(1,), (2,), (3,)]
