"""Check the distinction between an optional backend and a required live kernel."""

from types import SimpleNamespace

import pytest
import torch

from gwm_elysium.live import check
from gwm_elysium.models import attention_utils


def test_importable_fa3_without_kv_cache(monkeypatch, capsys):
    gpu = SimpleNamespace(name="Hopper", major=9, minor=0, total_memory=140 * 2**30)
    fa3 = SimpleNamespace(flash_attn_func=lambda *args: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: gpu)
    monkeypatch.setattr(attention_utils, "flash_backends", lambda device: (fa3, None))
    monkeypatch.setattr(check, "check_models", lambda *args: None)
    monkeypatch.setattr(check, "check_codecs", lambda: None)

    args = ["--model-dir", "base", "--checkpoint", "adapter"]
    assert check.main(args) == 0
    assert "Live DiT graphs" in capsys.readouterr().out
    assert check.main([*args, "--require-fa3"]) == 1
    assert "KV-cache support" in capsys.readouterr().out


def test_fa2_dense_survives_missing_kv_kernel(monkeypatch):
    from gwm_elysium.live.engine.dit_backends import probe_attention

    fa2 = SimpleNamespace(
        flash_attn_func=lambda q, *args, **kwargs: q,
        flash_attn_varlen_func=lambda q, **kwargs: q,
    )
    monkeypatch.setattr(attention_utils, "flash_backends", lambda device: (None, fa2))
    assert probe_attention(torch.device("cpu")) == "fa2_eager"

    def cached(q, k, v, *, cache_seqlens, causal, num_splits):
        return q

    fa2.flash_attn_with_kvcache = cached
    assert probe_attention(torch.device("cpu")) == "fa2_kvcache"


def test_hot_edit_capacity_is_agreed_before_transfer(monkeypatch):
    from gwm_elysium.live.engine import dit_worker

    capacities = [None, 4096, 4096]

    def receive(slots, slot, group):
        slots[:] = capacities

    monkeypatch.setattr(dit_worker.dist, "get_world_size", lambda group: len(capacities))
    monkeypatch.setattr(dit_worker.dist, "all_gather_object", receive)
    group = object()
    with pytest.raises(dit_worker.RecoverableEditError):
        dit_worker.check_edit(group, 4097)
    dit_worker.check_edit(group, 4096)
    capacities[1] = 8192
    with pytest.raises(RuntimeError, match="Inconsistent"):
        dit_worker.check_edit(group, 4096)


def test_live_preflight_checks_ada_capacity_and_real_fp8_support(monkeypatch, capsys):
    from gwm_elysium.live.engine import dit_backends

    gpu = SimpleNamespace(name="Ada", major=8, minor=9, total_memory=48 * 2**30)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
    monkeypatch.setattr(dit_backends, "probe_attention", lambda device: "fa2_kvcache")
    monkeypatch.setattr(dit_backends, "probe_fp8_scaled_mm", lambda device: True)
    check.check_gpus(4, 1, False)
    assert "Live DiT graphs: supported" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="90 GiB"):
        check.check_gpus(1, 1, False)
    monkeypatch.setattr(dit_backends, "probe_fp8_scaled_mm", lambda device: device.index != 3)
    with pytest.raises(RuntimeError, match="FP8"):
        check.check_gpus(4, 1, False)
