"""Exercise the timing client with a real fragmented stream and deterministic session state."""

from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosedOK

from gwm_elysium.live import benchmark
from gwm_elysium.live.engine.audio_stream import AVFmp4Sink


@pytest.mark.parametrize("host", ["127.0.0.1", "LOCALHOST", "[::1]"])
def test_only_loopback_http_bypasses_proxy(host, monkeypatch):
    monkeypatch.setattr(benchmark.DIRECT_HTTP, "open", lambda *a, **kw: BytesIO(b'"direct"'))
    monkeypatch.setattr(benchmark, "urlopen", lambda *a, **kw: BytesIO(b'"default"'))
    assert benchmark.api(f"http://{host}:8000/api/session", {}) == "direct"
    assert benchmark.api(f"http://{host}:8000/api/stats/demo") == "direct"
    assert benchmark.api("https://localhost.example.org/api/session", {}) == "default"


def test_live_benchmark_measures_applied_edit_and_decodes_fragments(monkeypatch, tmp_path):
    mux = AVFmp4Sink(64, 64, with_audio=True)
    for _ in range(5):
        mux.push_chunk(np.zeros((17, 64, 64, 3), np.uint8), np.zeros((2, 22667), np.float32))
    mux.close()
    data, _, _ = mux.read_from(0)
    split = data.index(b"mdat") + 5
    messages = iter(["mime", data[:split], data[split:]])

    def receive(timeout):
        message = next(messages, None)
        if message is None:
            raise ConnectionClosedOK(None, None)
        return message

    socket = SimpleNamespace(recv=receive)
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **kw: nullcontext(socket))
    history = [{"period_ms": t, "is_flush": i == 4} for i, t in enumerate([0, 900, 400, 500, 10])]
    progress = iter([(2, "day"), (3, "day"), (4, "night"), (5, "night")])

    def api(url, body=None):
        if url.endswith("/session"):
            return {"sid": "test", "pe": {"mode": "qwen4"}}
        if url.endswith("/edit/test"):
            assert body == {"instruction": "night"}
            return {"compiled_prompt": "night", "pe": None}
        chunks, prompt = next(progress)
        return {
            "error": None,
            "chunks_done": chunks,
            "done": chunks == 5,
            "meta": {"active_prompt": prompt, "audio_enabled": True},
            "history": history[:chunks],
        }

    monkeypatch.setattr(benchmark, "api", api)
    path = tmp_path / "stream.mp4"
    result = benchmark.run(
        "http://localhost", {"max_chunks": 5}, edit={"instruction": "night"}, edit_after=2, output=path
    )
    assert path.read_bytes() == data
    assert result["first_frame_ms"] >= 0 and result["edit_applied_ms"] > 0
    assert result["period_ms"] == {"p50": 450, "p95": 495}
    assert result["video_frames"] == 85 and result["audio_samples"] > 0
    with pytest.raises(ValueError, match="expected 102"):
        benchmark.media_info(data, 6, True)
