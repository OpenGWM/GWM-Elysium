"""Exercise the live attention layouts without loading CUDA extensions."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from gwm_elysium.core.ar.vae_fast import cast_vae, fuse_decoder
from gwm_elysium.live.engine.dit_backends import Runtime
from gwm_elysium.live.engine.dit_layers import DiTLayers
from gwm_elysium.models import attention_utils, minimax_h3_fused_ops
from gwm_elysium.models.transformer_layers import MiniMaxH3TokenRefiner
from gwm_elysium.models.video_decoder import MiniMaxH3VideoTransformerBlock


@pytest.mark.parametrize("backend", ["fa3", "fa2_kvcache", "fa2_eager"])
@torch.no_grad()
def test_refiner_packs_history_and_dit_keeps_its_negotiated_kernel(monkeypatch, backend):
    def packed(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs):
        assert q.shape == (3, 2, 8) and k.shape == v.shape == (7, 2, 8)
        assert (max_seqlen_q, max_seqlen_k) == (3, 7)
        assert cu_seqlens_q.tolist() == [0, 3] and cu_seqlens_k.tolist() == [0, 7]
        assert cu_seqlens_q.dtype == cu_seqlens_k.dtype == torch.int32
        return (q, None) if backend == "fa3" else q

    flash = SimpleNamespace(
        flash_attn_func=Mock(side_effect=lambda q, *a, **kw: q),
        flash_attn_varlen_func=Mock(side_effect=packed),
    )
    modules = (flash, None) if backend == "fa3" else (None, flash)
    monkeypatch.setattr(attention_utils, "flash_backends", lambda device: modules)
    refiner = MiniMaxH3TokenRefiner(16, 2, 8, 32, 1, 1e-5, 1e-5, 1e-5).bfloat16()
    model = SimpleNamespace(token_refiner=refiner, transformer_blocks=refiner.refiner_blocks)
    runtime = Runtime(backend, 140, False, minimax_h3_fused_ops.ENABLED, False)
    layers = DiTLayers(model, None, torch.device("cpu"), 0, [0], None, runtime)
    x = torch.randn(1, 3, 16, dtype=torch.bfloat16)
    history = torch.randn(4, 16, dtype=x.dtype)
    refined, _ = layers.refine(x, [[(history, history)]])
    assert refined.shape == x.shape
    flash.flash_attn_varlen_func.assert_called_once()

    keys = torch.randn(7, 16, dtype=x.dtype)
    q = x.view(1, 3, 2, 8)
    torch.testing.assert_close(layers.attend(q, keys, keys), q)
    assert flash.flash_attn_func.call_count == int(backend != "fa2_eager")


@torch.no_grad()
def test_fused_decoder_packs_each_fp16_tile_separately(monkeypatch):
    def packed(q, k, v, cu_seqlens_q, cu_seqlens_k, **kwargs):
        assert q.dtype == torch.float16 and q.shape == (15, 2, 8)
        assert cu_seqlens_q.tolist() == cu_seqlens_k.tolist() == [0, 5, 10, 15]
        return q

    fa2 = SimpleNamespace(flash_attn_varlen_func=Mock(side_effect=packed))
    monkeypatch.setattr(attention_utils, "flash_backends", lambda device: (object(), fa2))
    block = cast_vae(MiniMaxH3VideoTransformerBlock(16, 2, 8))
    vae = SimpleNamespace(decoder=SimpleNamespace(transformer_blocks=[block]))
    x = torch.randn(3, 5, 16, dtype=torch.float16)
    rotary = (torch.ones(1, 5, 1, 8), torch.zeros(1, 5, 1, 8))
    with torch.autocast("cpu", dtype=torch.float16):
        block(x, rotary)
        fa2.flash_attn_varlen_func.assert_not_called()
        fuse_decoder(vae, compile_ops=False)
        assert block(x, rotary).shape == x.shape
    fa2.flash_attn_varlen_func.assert_called_once()
