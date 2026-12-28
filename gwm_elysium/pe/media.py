"""Bounded-memory image and video preparation using Pillow and FFmpeg via PyAV."""

import base64
import io
from bisect import bisect_left
from itertools import pairwise
from pathlib import Path

import av
from PIL import Image, ImageOps


def encode_jpeg(rgb: Image.Image, quality: int) -> str:
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def jpeg_data_url(image: Image.Image, max_side: int) -> str:
    rgb = image.convert("RGB")
    rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return encode_jpeg(rgb, quality=88)


def encode_image_data_url(path: Path, max_side: int = 1024) -> str:
    with Image.open(path) as image:
        return jpeg_data_url(ImageOps.exif_transpose(image), max_side)


def _sample_indices(times: list[float], count: int) -> list[int]:
    last = len(times) - 1
    indices = [0]
    for i in range(1, count - 1):
        target = times[-1] * i / (count - 1)
        hi = min(last, bisect_left(times, target))
        lo = max(0, hi - 1)
        indices.append(min((lo, hi), key=lambda j: abs(times[j] - target)))
    return indices + [last]


def extract_video_frames(path: Path, num_frames: int = 6) -> list[tuple[float, str]]:
    """Sample presentation time, including true endpoints even for VFR or short clips."""
    if num_frames < 2:
        raise ValueError("At least two frames are required for both endpoints")
    # Scan only timestamps first. Container duration and advertised frame count
    # can disagree with the actual last decodable frame.
    with av.open(str(path)) as video:
        if not video.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        fps = float(stream.average_rate or 24)
        pts = [frame.time for frame in video.decode(stream)]
    if not pts:
        raise ValueError(f"No decodable frames in {path}")
    times = [t for t in pts if t is not None]
    if len(times) != len(pts) or any(a >= b for a, b in pairwise(times)):
        times = [i / fps for i in range(len(pts))]
    else:
        times = [t - times[0] for t in times]
    indices = _sample_indices(times, num_frames)
    wanted = set(indices)
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        frames = {
            i: jpeg_data_url(frame.to_image(), 768) for i, frame in enumerate(video.decode(stream)) if i in wanted
        }
    return [(times[i], frames[i]) for i in indices]
