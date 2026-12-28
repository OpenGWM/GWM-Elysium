"""Aligned source windows and shared H.264/AAC output for batch and live inference."""

from fractions import Fraction
from math import lcm
from pathlib import Path

import av
import numpy as np
import torch

from gwm_elysium.pipeline.constants import MINIMAX_H3_FPS as VIDEO_FPS

AUDIO_SAMPLE_RATE = 32000


def pad_video_tail(frames: list[np.ndarray] | np.ndarray, length: int) -> np.ndarray:
    """Fill the last model input block by holding the final source frame."""
    padded = np.empty((length, *frames[0].shape), dtype=frames[0].dtype)
    padded[: len(frames)] = frames
    padded[len(frames) :] = frames[-1]
    return padded


def target_total_audio_samples(frames: int, fps: int = VIDEO_FPS, sr: int = AUDIO_SAMPLE_RATE) -> int:
    """Round the absolute timestamp so that successive chunks never accumulate drift."""
    return round(frames * sr / fps)


def read_video(path, start, frames, *, frame_transform=None):
    """Decode a physical window on the 24 fps clock, transforming each selected frame before storing it."""
    try:
        return _decode_window(path, start, frames, seek=True, frame_transform=frame_transform)
    except av.error.InvalidDataError:
        # A clip with a single keyframe at t=0 can seek onto a non-key packet.
        return _decode_window(path, start, frames, seek=False, frame_transform=frame_transform)


def _decode_window(path, start, frames, seek, *, frame_transform=None):
    desired = start + np.arange(frames, dtype=np.float64) / 24
    selected, times = [], []
    resized = None
    with av.open(path) as container:
        stream = container.streams.video[0]
        if abs(float(stream.average_rate) - 24) > 0.5:
            raise ValueError(f"{path}: expected 24 fps")
        origin = float((stream.start_time or 0) * stream.time_base)
        if seek:
            container.seek(int((start + origin) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"{path}: timestamps required for aligned sampling")
            timestamp = float(frame.pts * frame.time_base) - origin
            i = len(times)
            if timestamp < desired[i] - 0.5 / 24:
                continue
            if abs(timestamp - desired[i]) > 0.55 / 24:
                raise ValueError(f"{path}: a frame is missing near {desired[i]:.4f}s")
            if frame_transform is None:
                selected.append(frame.to_ndarray(format="rgb24"))
            else:
                pixels = frame_transform(frame.to_ndarray(format="rgb24"))
                if resized is None:
                    resized = np.empty((frames, *pixels.shape), dtype=pixels.dtype)
                resized[i] = pixels
            times.append(timestamp)
            if len(times) == frames:
                break
    if len(times) != frames:
        raise ValueError(f"{path}: requested {frames} frames at {start}s, decoded {len(times)}")
    return (np.stack(selected) if resized is None else resized), times


def add_video_track(container, width, height, rate, options):
    stream = container.add_stream("libx264", rate=rate)
    codec = stream.codec_context
    codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
    codec.options = options
    return stream


def add_h264_stream(container, width, height, rate=24, **options):
    """Keep offline output deterministic across runs and host core counts."""
    stream = add_video_track(container, width, height, rate, {"x264-params": "mbtree=0", **options})
    stream.codec_context.thread_count = 8
    return stream


def add_stereo_track(container, rate, *, bit_rate=None):
    stream = container.add_stream("aac", rate=rate)
    stream.codec_context.layout = "stereo"
    if bit_rate is not None:
        stream.codec_context.bit_rate = bit_rate
        stream.time_base = Fraction(1, rate)
    return stream


def mux_pcm(container, stream, samples, rate, pts):
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples, dtype=np.float32), format="fltp", layout="stereo")
    frame.sample_rate, frame.pts, frame.time_base = rate, pts, Fraction(1, rate)
    container.mux(stream.encode(frame))


def mux_frames(container, stream, frames, start=0):
    for index, array in enumerate(frames, start):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(array), format="rgb24")
        frame.pts = index
        container.mux(stream.encode(frame))


def save_video(chunks, path, shape, *, audio=None, sample_rate=AUDIO_SAMPLE_RATE):
    """Mux 24 fps RGB blocks as they arrive and discard padding from the final block."""
    path = Path(path)
    if audio is not None and (
        not isinstance(audio, torch.Tensor)
        or not audio.is_floating_point()
        or audio.ndim != 2
        or audio.shape[0] != 2
        or audio.shape[1] == 0
    ):
        raise ValueError("Expected a nonempty floating-point [2, samples] stereo soundtrack")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count, height, width = shape
    # The default millisecond timebase rounds AAC tails that end between milliseconds.
    options = {}
    if audio is not None and frame_count * 1000 % VIDEO_FPS:
        options["movie_timescale"] = str(lcm(VIDEO_FPS, sample_rate))
    with av.open(str(path), "w", options=options) as container:
        video_stream = add_h264_stream(container, width, height)
        soundtrack = (add_stereo_track(container, sample_rate), audio) if audio is not None else None
        written = 0
        for frames in chunks:
            frames = frames[: frame_count - written]
            mux_frames(container, video_stream, frames, written)
            written += len(frames)
            if written == frame_count:
                break
        if written != frame_count:
            raise ValueError(f"Decoded {written} of {frame_count} requested frames")
        container.mux(video_stream.encode())
        if soundtrack is not None:
            stream, waveform = soundtrack
            samples = waveform.detach().float().clamp(-1, 1).cpu().numpy()
            mux_pcm(container, stream, samples, sample_rate, 0)
            container.mux(stream.encode())
