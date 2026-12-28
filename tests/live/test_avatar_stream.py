"""The streamed and recorded versions of an avatar turn share one media clock."""

from io import BytesIO
from queue import Queue
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest

from gwm_elysium.live.engine.audio_stream import target_chunk_audio_samples
from gwm_elysium.live.engine.decoding import mux
from gwm_elysium.live.engine.playback import output_stream
from gwm_elysium.live.engine.session import LiveAVSession


def test_avatar_render_stages_keep_their_threads_across_clips(monkeypatch):
    from gwm_elysium.live.engine import av_host
    from gwm_elysium.live.engine.decoding import decode

    args = SimpleNamespace(mode="avatar", prewarm_graphs=False, ws_ping_interval=0, host="localhost", port=8000)
    host = Mock(args=args, worker_pools={}, taeh3=None, window_decode=None)
    seen = []

    def render(session, host):
        seen.append(current_thread())

    def run_app(app, **kwargs):
        assert set(host.worker_pools) == {render, decode, mux}
        for key in ("first", "second"):
            session = LiveAVSession(key, 64, 64, 12, 3, "taeh3", True, "avatar", None, "Hello", [], 42, 8)
            session.worker_pools = host.worker_pools
            assert session.start_worker(render, host).wait(timeout=5)

    monkeypatch.setenv("AVATAR_CHAT_BASE_URL", "http://127.0.0.1:8001/v1")
    monkeypatch.setattr(av_host, "run_session", render)
    monkeypatch.setattr("uvicorn.run", run_app)
    av_host.serve(host)
    assert seen[0] is seen[1] and not seen[0].is_alive()


@pytest.mark.parametrize("mode", ["exact", "taeh3"])
def test_four_second_turn_streams_before_flush_and_cuts_the_last_group(mode):
    session = LiveAVSession(
        sid="answer",
        width=64,
        height=64,
        video_shift=12,
        audio_shift=3,
        decode_mode=mode,
        audio_enabled=True,
        source_mode="avatar",
        sample_path=None,
        prompt="Hello",
        refs=[],
        seed=42,
        kv_window=8,
        max_chunks=6,
        output_frames=96,
    )
    packets = Queue()
    with output_stream(session) as sink:
        writer = session.start_worker(mux, packets, sink)
        for i in range(session.max_chunks):
            frames = np.zeros((17, 64, 64, 3), np.uint8)
            pcm = np.zeros((2, target_chunk_audio_samples(i)), np.float32)
            tail = mode == "exact" and i == session.max_chunks - 1
            packets.put((frames, pcm, {"global_chunk": i}, 0, 0, tail))
            if i == 0:
                assert sink.wait_mime(timeout=5)
                assert b"mdat" in sink.read_from(0)[0]
        packets.put(None)
        assert writer.wait(timeout=5)
    assert session.error is None
    assert sum(map(len, session.recorded_rgb)) == 96
    assert sum(part.shape[1] for part in session.recorded_pcm) == 128000
    data, _, closed = sink.read_from(0)
    assert closed
    with av.open(BytesIO(data), mode="r") as clip:
        assert len(list(clip.decode(video=0))) == 96
    with av.open(BytesIO(data), mode="r") as clip:
        assert sum(frame.samples for frame in clip.decode(audio=0)) == 128000
