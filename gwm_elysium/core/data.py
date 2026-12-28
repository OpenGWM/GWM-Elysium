"""Decode the ordered source and reference media for one inference request."""

import math

import av
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import center_crop, resize

from .event_windows import event_budget, event_windows
from .media_io import VIDEO_FPS, pad_video_tail, read_video
from .tasks import TASKS

__all__ = ["inference_bucket", "load_sample", "resize_frames"]


def probe(path):
    """Read dimensions and duration without decoding audio or video."""
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"{path}: no video stream")
        stream = container.streams.video[0]
        rate = float(stream.average_rate)
        if abs(rate - 24) > 0.5:
            raise ValueError(f"{path}: expected 24 fps, got {rate}")
        duration = float(stream.duration * stream.time_base) if stream.duration else container.duration / av.time_base
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"{path}: missing or invalid duration")
        return {"duration": duration, "ratio": stream.codec_context.width / stream.codec_context.height}


def _paths(value):
    if not value:
        return ()
    return (value,) if isinstance(value, str) else value


def _metadata(sample):
    paths = (p for key in ("event_clips", "src_video", "control_video") for p in _paths(sample[key]))
    return {path: probe(path) for path in dict.fromkeys(paths)}


def inference_bucket(sample, frames, height, width, processing=None):
    """Limit event requests to the chunks covered by their input clips."""
    if sample["event_clips"]:
        chunk = (processing or {}).get("text_event_chunk_latent_frames")
        if not chunk:
            raise ValueError("Clip lists require text_event_chunk_latent_frames")
        frames = event_budget(sample, _metadata(sample), frames, chunk)
    return [frames, height, width]


def _shrink(frame, short_side):
    """Match H3's integer short-side resize without upscaling small inputs."""
    height, width = frame.shape[:2]
    shorter = min(height, width)
    if shorter < short_side:
        return frame
    size = (width * short_side // shorter, height * short_side // shorter)
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)


def resize_frames(frames, height, width, short_side=None):
    """Resize in float32, center crop and round to RGB bytes once."""
    if short_side:
        frames = [_shrink(frame, short_side) for frame in frames]
    pixels = torch.from_numpy(np.array(frames, copy=True)).permute(0, 3, 1, 2).float() / 255.0
    h, w = pixels.shape[-2:]
    size = (height, int(w * height / h)) if height / h > width / w else (int(h * width / w), width)
    mode = InterpolationMode.BILINEAR
    resized = resize(pixels, list(size), interpolation=mode)
    cropped = center_crop(resized, [height, width])
    rgb = (cropped.permute(0, 2, 3, 1) * 255.0).numpy()
    return np.ascontiguousarray(np.rint(rgb).clip(0, 255).astype(np.uint8))


def _decode(paths, windows, bucket, short_side):
    if not paths:
        return None
    frames, height, width = bucket
    paths = _paths(paths)
    clips = []
    for index, start, count in windows:
        pixels, _ = read_video(paths[index], start, count)
        clips.append(resize_frames(pixels, height, width, short_side))
    missing = frames - sum(map(len, clips))
    if missing > 0:
        clips[-1] = pad_video_tail(clips[-1], len(clips[-1]) + missing)
    return clips[0] if len(clips) == 1 else np.concatenate(clips)


def _read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_sample(sample, bucket, processing=None):
    """Build the single-example batch consumed by the video and text encoders."""
    frames, height, width = bucket
    task = TASKS[sample["task_id"]]
    processing = processing or {}
    if frames < 5 or (frames - 5) % 17:
        raise ValueError("Video requests require a 17n+5 frame budget")
    if height % 32 or width % 32:
        raise ValueError("Height and width must be multiples of 32")
    if sample["src_video"] and frames < 22:
        raise ValueError("Source video conditioning requires at least 22 frames")

    metadata = _metadata(sample)
    sources = _paths(sample["src_video"])
    ratios = [info["ratio"] for path, info in metadata.items() if path not in sources]
    if ratios and max(ratios) / min(ratios) > 1.01:
        raise ValueError("Timeline and control clips must share aspect ratio")

    events = {"text_events": (), "clip_frames": None, "event_segments": None, "event_of_chunk": None}
    if sample["event_clips"]:
        windows, events = event_windows(sample, metadata, frames, processing["text_event_chunk_latent_frames"])
    else:
        start = sample["start_time"]
        count = sample.get("output_frames") or frames
        if any(start + count / VIDEO_FPS > info["duration"] + 1e-3 for info in metadata.values()):
            raise ValueError("Selected time window is not covered by all paired videos")
        windows = [(0, start, count)]

    short_side = processing.get("video_sample_size") if processing.get("video_resolution_mode") != "area" else None
    images = []
    for path in sample["src_images"]:
        image = _read_image(path)
        if metadata:
            ratio = next(iter(metadata.values()))["ratio"]
            if abs((image.shape[1] / image.shape[0]) / ratio - 1) > 0.01:
                raise ValueError("Aligned source image and paired videos must share aspect ratio")
        images.append(resize_frames([image], height, width, short_side)[0])

    return {
        "task_id": task.task_id,
        "text": sample["text"],
        "bucket": tuple(bucket),
        "source_video_pixels": _decode(sample["src_video"], windows, bucket, short_side),
        "control_pixel_values": _decode(sample["control_video"], windows, bucket, short_side),
        "src_pixel_values": images,
        "ref_pixel_values": [_read_image(path) for path in sample["ref_images"]],
        **events,
    }
