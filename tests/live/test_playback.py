"""Check the live clock at history cuts and the finite file boundary without a GPU."""

import queue
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest
import torch
from PIL import Image

from gwm_elysium.live.engine.audio_stream import target_chunk_audio_samples
from gwm_elysium.live.engine.decoding import WindowDecoder, mux
from gwm_elysium.live.engine.dit_worker import RecoverableEditError
from gwm_elysium.live.engine.encoding import LiveEncoder
from gwm_elysium.live.engine.inputs import sample_chunks
from gwm_elysium.live.engine.playback import apply_edit, begin, output_stream, render
from gwm_elysium.live.engine.recording import write_av_mp4
from gwm_elysium.live.engine.session import LiveAVSession
from gwm_elysium.pe.live import format_live_edit


@pytest.fixture
def session():
    return LiveAVSession(
        sid="test",
        width=64,
        height=64,
        video_shift=12,
        audio_shift=3,
        decode_mode="exact",
        audio_enabled=True,
        source_mode="webcam",
        sample_path=None,
        prompt=format_live_edit("Turn the walls green.", [])["compiled_prompt"],
        refs=[],
        seed=42,
        kv_window=4,
        refresh_chunks=3,
    )


def test_quality_feeds_the_entire_file_once_and_trims_only_the_last_chunk(session, tmp_path):
    # Beyond the previous 240-frame sample loop and not divisible by 17.
    frames = np.full((241, 64, 64, 3), 42, dtype=np.uint8)
    frames[-1] = 220
    source = write_av_mp4(tmp_path / "source.mp4", frames)
    target = tmp_path / "edited.mp4"
    session.source_mode = "file"
    session.quality = True
    session.pace_sample = False
    session.sample_path = str(source)
    session.save_mp4_path = str(target)

    packets = queue.Queue(2)
    with output_stream(session) as sink:
        writer = session.start_worker(mux, packets, sink)
        for index, (batch, _) in enumerate(sample_chunks(session)):
            pcm = np.zeros((2, target_chunk_audio_samples(index)), np.float32)
            packets.put((batch, pcm, {"global_chunk": index}, 0, 0, False), timeout=5)
        packets.put(None, timeout=5)
        assert writer.wait(timeout=5)
    assert session.error is None
    assert not session.recorded_rgb and not session.recorded_pcm
    assert session.meta["input_frames"] == session.meta["saved_mp4_frames"] == 241
    assert session.meta["saved_mp4_audio_samples"] == round(241 * 32000 / 24)
    with av.open(str(target)) as clip:
        output = list(clip.decode(video=0))
        assert len(output) == 241 and output[-1].to_ndarray(format="rgb24").mean() > 200


def test_official_whitespace_reaches_encoder_and_rejected_edit_keeps_history(session):
    encoder = Mock()
    encoder.images.return_value = (None, None, None)
    encoder.prompt.return_value = (torch.empty(3, 1), torch.zeros(3, dtype=torch.long))
    host = SimpleNamespace(encoder=encoder, transport=Mock(), rope_mode="native_absolute", vae_spatial_ratio=16)
    begin(host, session)
    original = session.prompt
    encoder.prompt.assert_called_once_with(original, refs=None)
    host.transport.update_global.side_effect = RecoverableEditError("over capacity")
    edit = {"prompt": "new", "refs": [{"image": 1}], "revision": 3, "clear_hist": True}
    session.accepted_refs = edit["refs"]
    assert apply_edit(host, session, edit, False, 100, 1) == (False, False)
    assert session.prompt == original and session.accepted_refs == session.refs == []
    assert session.applied_revision == 0
    host.transport.reset_hist.assert_not_called()
    host.transport.update_global.side_effect = None
    assert apply_edit(host, session, edit, False, 100, 1) == (True, False)
    assert session.prompt == "new" and session.applied_revision == 3
    assert "last_edit_error" not in session.meta


@pytest.mark.parametrize("rope_mode", ["native_absolute", "sliding_local"])
def test_cut_retimes_prefetched_text_and_preserves_the_global_clock(session, monkeypatch, rope_mode):
    host = SimpleNamespace(dev="cpu", rope_mode=rope_mode, encoder=Mock(), transport=Mock())
    host.encoder.video_features.side_effect = lambda frames, t: (t, None, 1)
    history = []

    def step(chunk, seed, video_shift, audio_shift, timestamp, tags, source, *, audio_enabled, steps):
        assert steps == (8 if not history else 4)
        history.append((chunk, seed, timestamp, source))
        if len(history) == 1:
            session.pending_refresh = True
        return torch.empty(5, 96), None

    host.transport.step = step
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    prepared, decoded = queue.Queue(), queue.Queue()
    for index in range(5):
        t = index % 3 if rope_mode == "native_absolute" else index
        prepared.put((None, index, t, (t, None, index, 0, 0), 0))
    prepared.put(None)
    render(host, session, {"lat_h": 2, "lat_w": 2, "target_t0": 100}, prepared, decoded, None)
    native = rope_mode == "native_absolute"
    local_clock = [0, 0, 1, 2, 0]
    for index, expected in enumerate(local_clock):
        assert history[index] == (expected, session.seed + index * 1009, expected if native else index, index)
        meta = decoded.get_nowait()[-1]
        assert meta["hard_cut_video"] == meta["hard_cut_audio"] == (index == 1)
        assert meta["reset_tae"] == (index in (1, 4))


def test_window_cut_isolates_lookahead_and_overlap():
    vae = SimpleNamespace(tokens_chunk_size=5, token_overlap=2, frame_overlap=1, decode=lambda x: x)
    decoder = WindowDecoder(vae)
    first = torch.ones(1, 1, 5, 1, 1)
    assert decoder.push(first) is None
    assert torch.all(decoder.flush() == 1)
    decoder.reset()
    assert decoder.push(-first) is None
    assert torch.all(decoder.flush() == -1)


def test_shared_qwen_releases_generation_layers_after_failed_rewrite():
    encoder = object.__new__(LiveEncoder)
    features = list(range(50))
    language = SimpleNamespace(layers=features)
    encoder.qwen = SimpleNamespace(model=SimpleNamespace(language_model=language))
    encoder.full_layers = list(range(64))
    with pytest.raises(ValueError, match="bad reply"), encoder.full_qwen():
        assert language.layers is encoder.full_layers
        raise ValueError("bad reply")
    assert language.layers is features


def test_sample_prefetch_hides_future_frames_from_planner(session, tmp_path, monkeypatch):
    from gwm_elysium.live.requests import Frame

    source = np.repeat(np.array([30, 100, 220], dtype=np.uint8), 17)
    frames = np.broadcast_to(source[:, None, None, None], (51, 64, 64, 3))
    session.sample_path = str(write_av_mp4(tmp_path / "source.mp4", frames))
    session.source_mode = "sample"
    session.pace_sample = False
    chunks = sample_chunks(session)
    prepared = queue.Queue()
    for index in range(2):
        batch, stamp = next(chunks)
        prepared.put((batch, index, index, (None, None, None, 0, 0), stamp))
    prepared.put(None)
    chunks.close()

    current = Frame()
    visible = []

    def step(*args, **kwargs):
        frame = current.current_frame(session)
        visible.append(None if frame is None else np.asarray(frame).mean())
        return torch.empty(5, 96), None

    host = SimpleNamespace(dev="cpu", rope_mode="native_absolute", transport=SimpleNamespace(step=step))
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    render(host, session, {"lat_h": 2, "lat_w": 2, "target_t0": 100}, prepared, queue.Queue(), None)
    assert visible == [None, pytest.approx(30, abs=3)]
    assert np.asarray(current.current_frame(session)).mean() == pytest.approx(100, abs=3)


def test_portrait_uses_one_static_prefix_and_never_waits_for_camera(session, monkeypatch):
    session.source_mode = "avatar"
    session.prompt = "A woman waves."
    session.first_frame = np.zeros((64, 96, 3), dtype=np.uint8)
    session.refs = [{"pil": Image.new("RGB", (32, 32), "red")}]
    session.max_chunks = 6
    host = SimpleNamespace(
        encoder=Mock(), transport=Mock(), dev="cpu", rope_mode="native_absolute", vae_spatial_ratio=16
    )
    host.encoder.portrait.side_effect = lambda *args: LiveEncoder.portrait(host.encoder, *args)
    host.encoder.encode_reference.return_value = torch.zeros(1, 96), torch.zeros(1, 2)
    host.encoder.prompt.return_value = torch.zeros(3, 8), torch.ones(3, dtype=torch.long)
    host.transport.step.return_value = torch.zeros(20, 96), None
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    meta = begin(host, session)
    references = host.encoder.prompt.call_args.kwargs["refs"]
    assert [ref.image.size for ref in references] == [(64, 64), (512, 512)]
    assert meta["target_t0"] == 5
    assert meta["g_pos"][:, 0].tolist() == [0, 1, 2, 3, 4]

    render(host, session, meta, None, queue.Queue(), None)
    host.encoder.video.assert_not_called()
    calls = host.transport.step.call_args_list
    assert [call.args[0] for call in calls] == list(range(6))
    assert all(call.args[4:] == (None, None, None) and call.kwargs["steps"] == 4 for call in calls)
