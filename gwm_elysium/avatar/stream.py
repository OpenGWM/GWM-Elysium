"""Run one portrait clip on the shared AR renderer and send fragments as they arrive."""

import asyncio
import math
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from gwm_elysium.live.engine.audio_stream import CHUNK_PIXEL_FRAMES, VIDEO_FPS
from gwm_elysium.live.engine.session import LiveAVSession, log

CLIP_FRAMES = 4 * VIDEO_FPS
ANCHOR_FRAMES = 15 * VIDEO_FPS


@dataclass
class Shot:
    session: LiveAVSession
    line: str
    turn: str | None
    anchor_age: int
    finished: bool = False

    @property
    def key(self):
        return self.session.sid

    def age_at(self, elapsed_ms: int | None = None) -> int:
        frames = self.session.output_frames
        if elapsed_ms is not None:
            frames = min(frames, elapsed_ms * VIDEO_FPS // 1000)
        return self.anchor_age + frames

    def frame(self, elapsed_ms: int | None = None):
        # Cut on the most recent displayed four-frame boundary.
        with self.session.record_lock:
            chunks = self.session.recorded_rgb
            if not chunks:
                return None
            if elapsed_ms is None:
                return Image.fromarray(chunks[-1][-1])
            index = max(0, elapsed_ms * VIDEO_FPS // 1000 // 4 * 4)
            for chunk in chunks:
                if index < len(chunk):
                    return Image.fromarray(chunk[index])
                index -= len(chunk)
            return Image.fromarray(chunks[-1][-1])


def make_shot(host, key, prompt, line, turn, stage, anchor_age, previous: Shot | None):
    args = host.args
    if previous:
        anchor_age = previous.age_at()
    if anchor_age >= ANCHOR_FRAMES:
        log(f"Avatar {key} refreshing identity after {anchor_age} frames")
        first, anchor_age = stage.identity, 0
    else:
        first = previous.frame() if previous else stage.frame
    # Listening can end at the refresh boundary. Never trim a spoken line.
    frames = CLIP_FRAMES if line else min(CLIP_FRAMES, ANCHOR_FRAMES - anchor_age)
    session = LiveAVSession(
        sid=key,
        width=args.width,
        height=args.height,
        video_shift=args.video_shift,
        audio_shift=args.audio_shift,
        decode_mode=args.decode,
        audio_enabled=True,
        source_mode="avatar",
        sample_path=None,
        prompt=prompt,
        refs=[{"pil": image} for image in stage.references],
        first_frame=np.array(first.convert("RGB")),
        seed=args.seed,
        kv_window=args.kv_window,
        refresh_chunks=args.refresh_chunks,
        max_chunks=math.ceil(frames / CHUNK_PIXEL_FRAMES),
        output_frames=frames,
        crf=args.crf,
    )
    return Shot(session, line, turn, anchor_age)


async def fragments(session):
    await asyncio.to_thread(session.ready.wait)
    sink = session.sink
    offset = 0
    if sink is not None:
        # PyAV can publish the init box before the encoder reports its profile.
        while not sink.closed and not sink.mime:
            await asyncio.to_thread(sink.wait_mime, 0.5)
        while True:
            data, offset, closed = await asyncio.to_thread(sink.read_from, offset)
            if data and sink.mime:
                yield sink.mime, data
            if closed:
                break
    await asyncio.to_thread(session.done_ev.wait)
    if session.error:
        raise RuntimeError(session.error)


async def stream_shot(ws, host, lock, shot):
    session = shot.session
    async with lock:
        start = time.monotonic()
        started = False
        try:
            await asyncio.to_thread(host.start_session, session)
            async for mime, data in fragments(session):
                if not started:
                    started = True
                    kind = "speak" if shot.line else "idle"
                    await ws.send_json({"type": "start", "id": shot.key, "kind": kind, "text": shot.line, "mime": mime})
                    log(f"Avatar {shot.key} first fragment {time.monotonic() - start:.3f}s")
                await ws.send_bytes(data)
            await ws.send_json({"type": "end", "id": shot.key})
        finally:
            session.request_stop()
