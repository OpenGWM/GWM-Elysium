"""Shared BT.709 and AAC encoding for browser streams, downloads and finite edits."""

from contextlib import contextmanager
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import numpy as np

from gwm_elysium.core.media_io import AUDIO_SAMPLE_RATE, add_stereo_track, add_video_track, mux_pcm

VIDEO_FPS = 24


def target_total_audio_samples(frames: int, fps: int = VIDEO_FPS, sr: int = AUDIO_SAMPLE_RATE) -> int:
    """Round the absolute timestamp so that successive chunks never accumulate drift."""
    return round(frames * sr / fps)


class AVTracks:
    """Feed H.264 and stereo AAC incrementally, with independent integer timestamps."""

    def __init__(self, container, width, height, fps, sr, video_options, audio_bitrate, *, input_meta=None):
        self.container = container
        self.fps, self.sr = fps, sr
        self.input_meta = input_meta
        self.frames = self.samples = 0
        self.video = add_video_track(container, width, height, fps, video_options)
        # Match the explicit RGB-to-YUV conversion in both the bitstream and the container.
        codec = self.video.codec_context
        codec.colorspace = codec.color_primaries = codec.color_trc = codec.color_range = 1
        self.audio = add_stereo_track(container, sr, bit_rate=audio_bitrate) if audio_bitrate else None

    def push_chunk(self, rgb_frames: np.ndarray, stereo_pcm: np.ndarray | None = None) -> float:
        start = perf_counter()
        # The feeder announces the physical length before it yields a padded tail.
        if self.input_meta is not None:
            total = self.input_meta.get("input_frames")
            if total is not None:
                rgb_frames = rgb_frames[: max(0, total - self.frames)]
            if self.audio is not None:
                end = target_total_audio_samples(self.frames + len(rgb_frames), self.fps, self.sr)
                needed = end - self.samples
                if (
                    stereo_pcm is None
                    or stereo_pcm.ndim != 2
                    or stereo_pcm.shape[0] != 2
                    or stereo_pcm.shape[1] < needed
                ):
                    raise ValueError(f"Expected {needed} stereo samples at sample {self.samples}")
                stereo_pcm = stereo_pcm[:, :needed]

        for pixels in rgb_frames:
            rgb = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")
            frame = rgb.reformat(format="yuv420p", dst_colorspace="itu709")
            frame.pts = self.frames
            self.container.mux(self.video.encode(frame))
            self.frames += 1

        if self.audio is not None and stereo_pcm is not None and stereo_pcm.size:
            # PyAV's AAC encoder buffers partial packets. Pass the exact tail without zero padding.
            mux_pcm(self.container, self.audio, np.clip(stereo_pcm, -1, 1), self.sr, self.samples)
            self.samples += stereo_pcm.shape[1]
        return (perf_counter() - start) * 1000

    def flush(self):
        self.container.mux(self.video.encode())
        if self.audio is not None:
            self.container.mux(self.audio.encode())


@contextmanager
def archive(path, width, height, fps, sr, with_audio, crf, *, session=None):
    """Keep the destination untouched until the last packet and all session work succeed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"movflags": "+faststart", "movie_timescale": str(lcm(fps, sr))}
    video = {"preset": "fast", "crf": str(crf)}
    if session is not None:
        video.update(preset="medium", profile="high")
    bitrate = 192000 if crf <= 12 else 160000
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "output.mp4"
        with av.open(str(staged), mode="w", format="mp4", options=options) as container:
            tracks = AVTracks(
                container,
                width,
                height,
                fps,
                sr,
                video,
                bitrate if with_audio else None,
                input_meta=session.meta if session is not None else None,
            )
            yield tracks
            if tracks.frames:
                tracks.flush()
        if session is not None:
            if session.stop or session.error:
                return
            if tracks.frames != session.meta.get("input_frames"):
                raise ValueError(f"Incomplete quality recording after {tracks.frames} frames")
        if not tracks.frames:
            raise ValueError("Cannot save an empty video")
        staged.replace(path)
        if session is not None:
            session.meta.update(saved_mp4_frames=tracks.frames, saved_mp4_audio_samples=tracks.samples)


def quality_recording(session):
    """Open a constant-memory archive whose final frame count comes from the file feeder."""
    return archive(
        session.save_mp4_path,
        session.width,
        session.height,
        VIDEO_FPS,
        AUDIO_SAMPLE_RATE,
        session.audio_enabled,
        session.crf,
        session=session,
    )


def write_av_mp4(
    path: str | Path,
    rgb_frames: np.ndarray,
    stereo_pcm: np.ndarray | None = None,
    fps: int = VIDEO_FPS,
    sr: int = AUDIO_SAMPLE_RATE,
    crf: int = 16,
) -> Path:
    """Save a snapshot of an interactive session."""
    height, width = rgb_frames.shape[1:3]
    with_audio = stereo_pcm is not None and stereo_pcm.size > 0
    with archive(path, width, height, fps, sr, with_audio, crf) as tracks:
        tracks.push_chunk(rgb_frames, stereo_pcm)
    return Path(path)
