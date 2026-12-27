"""Exercise CUDA graph lifetimes without requiring a CUDA runtime."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from gwm_elysium.core.ar.vae_fast import GraphDecode
from gwm_elysium.live.engine import av_host
from gwm_elysium.live.engine.av_dit import AVOmniDiT
from gwm_elysium.live.engine.encoding import LiveEncoder
from gwm_elysium.live.engine.lowlat_opts import TargetGraphCache
from gwm_elysium.live.engine.taehv import TAEHV


@pytest.fixture
def events(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(f"sync {device}"))
    monkeypatch.setattr(av_host.dist, "init_process_group", Mock())
    monkeypatch.setattr(av_host.dist, "new_group", Mock())
    monkeypatch.setattr(av_host.dist, "destroy_process_group", lambda: calls.append("destroy"))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("WORLD_SIZE", "4")
    return calls


def codec(events, name, device):
    graph = SimpleNamespace(reset=lambda: events.append(name))
    decoder = GraphDecode(torch.neg)
    decoder.stream = Mock(device=device)
    decoder.graphs[(1,)] = (graph, None, None)
    return decoder


def test_worker_frees_collectives_before_destroying_groups(monkeypatch, events):
    monkeypatch.setenv("RANK", "2")
    device = torch.device("cuda:2")
    cache = TargetGraphCache(1, 1, 16, torch.float16, device)
    cache.capture_stream = Mock(device=device)
    cache.entries[1, 0, 4] = SimpleNamespace(graph=SimpleNamespace(reset=lambda: events.append("dit")))
    worker = AVOmniDiT.__new__(AVOmniDiT)
    worker.session = None
    worker.sampler = Mock(cache=cache)
    worker.tile_graph = codec(events, "tile", device)
    monkeypatch.setattr(av_host, "AVOmniDiT", Mock(return_value=worker))
    monkeypatch.setattr(av_host, "dit_worker_loop", Mock(side_effect=RuntimeError("render failed")))

    worker.end_session()
    assert cache.entries  # Captures survive a session switch.
    with pytest.raises(RuntimeError, match="render failed"):
        av_host.main(None)
    assert events == ["sync cuda:2", "dit", "sync cuda:2", "tile", "destroy"]
    assert not cache.entries and cache.capture_stream is None
    assert not worker.tile_graph.graphs and worker.tile_graph.stream is None


def test_local_quality_job_releases_inline_dit_after_last_frame(monkeypatch, events):
    monkeypatch.setenv("WORLD_SIZE", "1")
    args = SimpleNamespace(mode="quality", prewarm_graphs=False)
    host = Mock(args=args, taeh3=None, window_decode=None)
    host.stop_active.side_effect = lambda timeout: events.append("stop")
    worker = Mock(close=lambda: events.append("dit"))
    monkeypatch.setattr(av_host, "AVOmniDiT", Mock(return_value=worker))
    monkeypatch.setattr(av_host, "AVOmniHost", Mock(return_value=host))
    monkeypatch.setattr("gwm_elysium.live.quality.run_quality_job", lambda *_: events.append("render"))

    av_host.main(args)
    assert events == ["render", "stop", "dit"]


def test_host_frees_both_devices_after_failed_warmup(monkeypatch, events):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(av_host.dist, "broadcast", lambda *a, **kw: events.append("notify"))
    args = SimpleNamespace(prewarm_graphs=True, offload_vlm=False)
    host = Mock(args=args, use_graphs=True)
    host.warmup.side_effect = RuntimeError("warmup failed")
    host.stop_active.side_effect = lambda timeout: events.append("stop")
    host.transport.shutdown_workers.side_effect = lambda: events.append("shutdown")
    encoder = LiveEncoder.__new__(LiveEncoder)
    encoder._v2v_pool = Mock()
    encoder.v2v_enc_graph = codec(events, "encode", torch.device("cuda:0"))
    host.encoder = encoder
    host.window_decode = codec(events, "decode", torch.device("cuda:1"))
    with torch.device("meta"):
        host.taeh3 = TAEHV(None)
    host.taeh3._stream_cg_stream = Mock(device=torch.device("cuda:1"))
    host.taeh3._stream_cg_cache[0] = {"graph": Mock(reset=lambda: events.append("tae"))}
    monkeypatch.setattr(av_host, "AVOmniHost", Mock(return_value=host))

    with pytest.raises(RuntimeError, match="warmup failed"):
        av_host.main(args)
    encoder._v2v_pool.shutdown.assert_called_once_with(wait=True)
    assert events == [
        "stop",
        "sync cuda:0",
        "encode",
        "sync cuda:1",
        "decode",
        "sync cuda:1",
        "tae",
        "shutdown",
        "notify",
        "destroy",
    ]
    assert not host.taeh3._stream_cg_cache
