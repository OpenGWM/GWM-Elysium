"""Camera and file input on the same chunk clock."""

import queue
import time

import av
import cv2
import numpy as np
import torch

from .audio_stream import (
    CHUNK_PIXEL_FRAMES,
    VIDEO_FPS,
)
from .session import LiveAVSession, put


def resize_cover(rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w == tw and h == th:
        return rgb
    scale = max(tw / float(w), th / float(h))
    nw, nh = max(tw, round(w * scale)), max(th, round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    y0 = max(0, (nh - th) // 2)
    x0 = max(0, (nw - tw) // 2)
    return np.ascontiguousarray(resized[y0 : y0 + th, x0 : x0 + tw])


def sample_chunks(sess: LiveAVSession):
    """Read a file once for quality output, or repeat the whole sample for live use."""
    start = time.perf_counter()
    index = 0
    batch = []
    while not sess.stop:
        first = index
        with av.open(str(sess.sample_path)) as clip:
            for frame in clip.decode(video=0):
                if sess.stop:
                    return
                if sess.pace_sample:
                    delay = start + index / VIDEO_FPS - time.perf_counter()
                    if delay > 0 and sess.cancel_ev.wait(delay):
                        return
                rgb = resize_cover(frame.to_ndarray(format="rgb24"), sess.width, sess.height)
                sess.latest_in_frame = rgb
                batch.append(rgb)
                index += 1
                if len(batch) == CHUNK_PIXEL_FRAMES:
                    yield np.stack(batch), time.time()
                    batch.clear()
        if first == index:
            raise ValueError(f"No decodable frames in {sess.sample_path}")
        if sess.source_mode == "file":
            sess.meta["input_frames"] = index
            if batch:
                # Pad only the model input. The recorder trims RGB and PCM on the same clock.
                batch.extend([batch[-1]] * (CHUNK_PIXEL_FRAMES - len(batch)))
                yield np.stack(batch), time.time()
            return


def webcam_chunks(sess: LiveAVSession):
    """Sample the nearest camera frame at each of 17 evenly spaced instants."""
    duration = CHUNK_PIXEL_FRAMES / VIDEO_FPS
    offsets = (np.arange(CHUNK_PIXEL_FRAMES) + 0.5) / VIDEO_FPS
    frames = sess.in_queue
    start = last = None
    last_received = time.time()
    while not sess.stop:
        now = time.time()
        batch = None
        with sess.in_lock:
            if start is None and frames:
                last, start = frames[0]
            if start is not None:
                # Skip stale backlog when inference runs slower than capture.
                oldest = now - duration * 1.35
                if start < oldest and frames:
                    before = len(frames)
                    while len(frames) > 1 and frames[0][1] < oldest:
                        last, _ = frames.popleft()
                    if before - len(frames) >= 4:
                        sess.in_dropped_groups += 1
                    start = oldest
                end = start + duration
                full = len(frames) >= CHUNK_PIXEL_FRAMES and frames[CHUNK_PIXEL_FRAMES - 1][1] >= end - 0.04
                if full or now >= end:
                    batch = []
                    while frames and frames[0][1] <= end + 0.015:
                        batch.append(frames.popleft())
                    if not batch and frames:
                        batch.append(frames.popleft())
        if batch is None:
            if start is None and now - last_received > 30:
                return
            sess.cancel_ev.wait(0.004)
            continue
        if batch:
            last, stamp = batch[-1]
            last_received = stamp
            times = np.array([t for _, t in batch])
            indices = np.abs(times[None, :] - (start + offsets)[:, None]).argmin(axis=1)
            yield np.stack([batch[i][0] for i in indices]), stamp
        elif now - last_received > 15:
            return
        elif last is not None:
            yield np.repeat(last[None, ...], CHUNK_PIXEL_FRAMES, axis=0), now
        start = end


@torch.no_grad()
def prefetch(sess: LiveAVSession, encoder, output: queue.Queue, rope_mode: str):
    torch.cuda.set_device(encoder.dev)
    chunks = webcam_chunks if sess.source_mode == "webcam" else sample_chunks
    for index, (frames, stamp) in enumerate(chunks(sess)):
        if sess.stop:
            return
        local = index - sess.history_start
        timestamp = local % sess.refresh_chunks if rope_mode == "native_absolute" else index
        encoded = encoder.video(frames, index, sess.seed, ts_chunk=timestamp)
        if not put(output, (frames, timestamp, encoded, stamp), sess.cancel_ev):
            return
        if sess.max_chunks and index + 1 >= sess.max_chunks:
            break
    put(output, None, sess.cancel_ev)
