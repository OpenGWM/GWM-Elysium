"""Exercise the file and WebSocket muxers with real H.264/AAC packets on CPU."""

from io import BytesIO
from types import SimpleNamespace

import av
import numpy as np
import pytest

from gwm_elysium.live.engine.audio_stream import AVFmp4Sink, target_chunk_audio_samples
from gwm_elysium.live.engine.recording import quality_recording, write_av_mp4


@pytest.fixture
def session(tmp_path):
    return SimpleNamespace(
        save_mp4_path=tmp_path / "render.mp4",
        width=64,
        height=64,
        crf=10,
        audio_enabled=True,
        stop=False,
        error=None,
        meta={},
    )


@pytest.mark.parametrize(("count", "audio"), [(1, True), (18, True), (34, True), (52, True), (21, False)])
def test_quality_keeps_physical_frame_and_sample_counts(session, count, audio):
    session.audio_enabled = audio
    with quality_recording(session) as sink:
        for index, start in enumerate(range(0, count, 17)):
            if start + 17 > count:
                session.meta["input_frames"] = count
            pcm = np.zeros((2, target_chunk_audio_samples(index)), np.float32) if audio else None
            sink.push_chunk(np.zeros((17, 64, 64, 3), np.uint8), stereo_pcm=pcm)
        # For an exact multiple of 17 the feeder sees EOF after delivering the last group.
        session.meta["input_frames"] = count
        assert not session.save_mp4_path.exists()
    samples = round(count * 32000 / 24) if audio else 0
    assert session.meta["saved_mp4_frames"] == count
    assert session.meta["saved_mp4_audio_samples"] == samples
    with av.open(str(session.save_mp4_path)) as clip:
        assert clip.streams.video[0].codec_context.colorspace == 1
        assert len(list(clip.decode(video=0))) == count
        assert bool(clip.streams.audio) == audio
        if audio:
            stream = clip.streams.audio[0]
            assert stream.time_base is not None and stream.time_base.denominator == 32000
            assert stream.duration == samples


def test_interrupted_quality_run_keeps_previous_output(session):
    path = session.save_mp4_path
    path.write_bytes(b"previous")
    session.meta["input_frames"] = 17
    frames = np.zeros((17, 64, 64, 3), np.uint8)
    pcm = np.zeros((2, target_chunk_audio_samples(0)), np.float32)
    with pytest.raises(ValueError, match="stereo samples"), quality_recording(session) as sink:
        sink.push_chunk(frames, pcm[:, :-1])
    with pytest.raises(RuntimeError, match="worker failure"), quality_recording(session) as sink:
        sink.push_chunk(frames, pcm)
        raise RuntimeError("worker failure")
    with quality_recording(session) as sink:
        sink.push_chunk(frames, pcm)
        session.stop = True
    assert path.read_bytes() == b"previous"
    assert list(path.parent.iterdir()) == [path]


def test_live_download_keeps_partial_aac_packet(session):
    frames = np.zeros((17, 64, 64, 3), np.uint8)
    pcm = np.zeros((2, target_chunk_audio_samples(0)), np.float32)
    write_av_mp4(session.save_mp4_path, frames, pcm)
    with av.open(str(session.save_mp4_path)) as clip:
        assert clip.streams.audio[0].duration == pcm.shape[1]


def test_late_reader_restarts_at_keyframe_and_drains_trailer():
    sink = AVFmp4Sink(64, 64, max_ring_bytes=4096, max_read_bytes=1024)
    rng = np.random.default_rng(17)
    for index in range(4):
        frames = rng.integers(0, 256, (17, 64, 64, 3), dtype=np.uint8)
        sink.push_chunk(frames, np.zeros((2, target_chunk_audio_samples(index)), np.float32))
    sink.close()
    with pytest.raises(RuntimeError, match="mid-fragment"):
        sink.read_from(len(sink.init) + 1)

    offset, closed = 0, False
    result = BytesIO()
    while not closed:
        data, offset, closed = sink.read_from(offset)
        assert 0 < len(data) <= 1024
        result.write(data)
    assert offset == sink.tell()
    result.seek(0)
    with av.open(result, mode="r") as clip:
        frames = list(clip.decode(video=0))
        assert frames[0].key_frame
        assert len(frames) == 17
