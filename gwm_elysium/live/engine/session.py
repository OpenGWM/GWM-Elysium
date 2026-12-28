"""Session state, timed cues and bounded delivery between workers."""

import collections
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gwm_elysium.core.checkpoint import SGF_STEPS
from gwm_elysium.pe.captions import is_compiled_prompt
from gwm_elysium.pe.live import format_live_edit

from .audio_stream import (
    AUDIO_SAMPLE_RATE,
    CHUNK_PIXEL_FRAMES,
    VIDEO_FPS,
    AVFmp4Sink,
)
from .dit_worker import CHUNK_LAT
from .recording import write_av_mp4

logger = logging.getLogger(__name__)


def log(*args) -> None:
    print(f"[av-host {time.strftime('%H:%M:%S')}]", *args, flush=True)


def put(q: queue.Queue, item: Any, cancel_ev: threading.Event, timeout: float = 0.2) -> bool:
    while not cancel_ev.is_set():
        try:
            q.put(item, timeout=timeout)
            return True
        except queue.Full:
            continue
    return False


def take(q: queue.Queue, cancel_ev: threading.Event, timeout: float = 0.2):
    while not cancel_ev.is_set():
        try:
            return True, q.get(timeout=timeout)
        except queue.Empty:
            continue
    return False, None


def drain(q, cancel):
    """Finish queued output when stopping, without waiting for another producer."""
    while True:
        ok, item = take(q, cancel)
        if not ok:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
        if item is None:
            break
        yield item


def cue_schedule(cues, max_chunks: int, refs: list[dict], *, require_compiled: bool):
    """Validate all cues up front. Later cues bind to the references active at playback."""
    from gwm_elysium.harness import first_chunk

    schedule = {}
    opening = None
    previous = 0
    for cue in cues:
        if not isinstance(cue, dict) or set(cue) != {"at_ms", "prompt"}:
            raise ValueError("Each cue requires exactly at_ms and prompt")
        at, prompt = cue["at_ms"], cue["prompt"]
        chunk = first_chunk(at, CHUNK_LAT)
        if at < previous or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected nonempty cue prompts in chronological order")
        if max_chunks and chunk >= max_chunks:
            raise ValueError(f"No chunk remains for the cue at {at} ms")
        if require_compiled and not is_compiled_prompt(prompt):
            raise ValueError("This server requires precompiled cues")
        plan = format_live_edit(prompt, refs)
        if chunk == 0:
            opening = plan
        previous = at
        schedule[chunk] = prompt
    return schedule, opening


@dataclass
class LiveAVSession:
    """Inputs, pending edits and recorded output for one generation."""

    sid: str
    width: int
    height: int
    video_shift: float
    audio_shift: float
    decode_mode: str
    audio_enabled: bool
    source_mode: str
    sample_path: str | None
    prompt: str
    refs: list[dict]
    seed: int
    kv_window: int
    max_chunks: int = 0
    pace_sample: bool = True
    refresh_chunks: int = 9
    save_mp4_path: str | None = None
    quality: bool = False
    passthrough: bool = False
    crf: int = 16
    cues: dict[int, str] = field(default_factory=dict)
    first_frame: np.ndarray | None = None
    output_frames: int = 0

    def __post_init__(self):
        self.ready = threading.Event()
        self.done_ev = threading.Event()
        self.worker_pools: dict = {}
        self.cancel_ev = threading.Event()
        self.error: str | None = None
        self.in_lock = threading.Lock()
        self.in_queue: collections.deque[tuple[np.ndarray, float]] = collections.deque()
        self.in_dropped_groups = 0
        self.latest_in_frame: np.ndarray | None = None
        self.edit_lock = threading.Lock()
        self.edit_revision = 0
        self.edit_arrival_seq = 0
        self.last_accepted_arrival_seq = 0
        self.accepted_refs = list(self.refs)
        self.applied_revision = 0
        self.g_text_slot: int | None = None
        self.pending_edit: dict | None = None
        self.pending_refresh = False

        self.sink: AVFmp4Sink | None = None
        self.record_lock = threading.Lock()
        self.record_truncated = False
        self.recorded_rgb: list[np.ndarray] = []
        self.recorded_pcm: list[np.ndarray] = []
        self.record_max_chunks = 180  # Two minutes for download.
        self.chunks_done = 0
        self.generation_start = 0
        self.history_start = 0
        self.epoch = 0
        self.chunk_stats: list[dict[str, Any]] = []
        self.meta: dict[str, Any] = {
            "sid": self.sid,
            "width": self.width,
            "height": self.height,
            "decode_mode": self.decode_mode,
            "audio_enabled": self.audio_enabled,
            "source_mode": self.source_mode,
            "active_prompt": self.prompt,
            "steps": SGF_STEPS,
            "kv_window": self.kv_window,
            "refresh_chunks": self.refresh_chunks,
        }

    def save(self, path):
        with self.record_lock:
            frames = self.recorded_rgb.copy()
            pcm = self.recorded_pcm.copy()
        audio = np.concatenate(pcm, axis=1) if pcm else None
        write_av_mp4(path, np.concatenate(frames), audio, VIDEO_FPS, AUDIO_SAMPLE_RATE, crf=self.crf)

    def ingest(self, rgb: np.ndarray, *, webcam=False):
        with self.in_lock:
            if webcam:
                while len(self.in_queue) >= 2 * CHUNK_PIXEL_FRAMES:
                    for _ in range(CHUNK_PIXEL_FRAMES):
                        self.in_queue.popleft()
                    self.in_dropped_groups += 1
            self.in_queue.append((rgb, time.time()))
            self.latest_in_frame = rgb

    def take_edit(self, global_chunk: int):
        """Consume the edit and independent refresh for this output chunk exactly once."""
        with self.edit_lock:
            edit, self.pending_edit = self.pending_edit, None
            refresh, self.pending_refresh = self.pending_refresh, False
            cue = self.cues.pop(global_chunk, None)
        if edit is None and cue is not None:
            try:
                edit = {"prompt": format_live_edit(cue, self.refs)["compiled_prompt"]}
            except ValueError as exc:
                # A manual edit may have changed the reference set since startup.
                self.meta["last_edit_error"] = f"Skipped cue at frame {global_chunk * CHUNK_PIXEL_FRAMES}: {exc}"
        return edit, refresh

    @property
    def stop(self):
        return self.cancel_ev.is_set()

    def request_stop(self) -> None:
        self.cancel_ev.set()

    def start_worker(self, target, *args, done=None):
        """Relay worker failures to the session owner and release blocked producers."""
        finished = done if done is not None else threading.Event()

        def run():
            try:
                target(self, *args)
            except Exception as exc:
                logger.exception("Session %s failed in %s", self.sid, target.__name__)
                self.error = self.error or str(exc) or type(exc).__name__
                self.request_stop()
                self.ready.set()
            finally:
                finished.set()

        pool = self.worker_pools.get(target)
        if pool is None:
            threading.Thread(target=run, name=target.__name__, daemon=True).start()
        else:
            pool.submit(run)
        return finished
