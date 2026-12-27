"""Stream portrait clips from a self-hosted four-step Ref2VA adapter."""

import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from gwm_elysium.core.checkpoint import SGF_STEPS
from gwm_elysium.pe.media import encode_image_data_url

from .session import Clip


@dataclass(frozen=True)
class TurboRenderer:
    """The first frame carries motion, while the portrait anchors identity."""

    url: str
    timeout: float = 180

    def __call__(self, clip: Clip, *, on_chunk: Callable[[bytes], None] | None = None) -> Path:
        duration, remainder = divmod(clip.duration_ms, 1000)
        short_edge = min(clip.width, clip.height)
        if remainder or duration < 1 or short_edge not in (480, 768):
            raise ValueError("Turbo requires whole seconds and a short edge of 480 or 768 pixels")
        if clip.output.resolve() in (clip.portrait.resolve(), clip.first_frame.resolve()):
            raise ValueError("Choose a video output separate from the portrait and first frame")

        portrait = encode_image_data_url(clip.portrait, max_side=2048)
        frame = (
            portrait if clip.first_frame == clip.portrait else encode_image_data_url(clip.first_frame, max_side=2048)
        )
        payload = {
            "image_url": frame,
            "ref_image_url": portrait,
            "prompt": clip.prompt,
            "duration": duration,
            "resolution": f"{short_edge}p",
            "steps": SGF_STEPS,
            "audio": True,
            "stream": True,
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        if key := os.getenv("AVATAR_TURBO_API_KEY"):
            request.add_unredirected_header("Authorization", f"Bearer {key}")

        clip.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=clip.output.parent) as work:
            staged = Path(work) / "clip.mp4"
            with urllib.request.urlopen(request, timeout=self.timeout) as response, staged.open("wb") as target:
                if response.headers.get_content_type() not in ("video/mp4", "application/octet-stream"):
                    raise ValueError("The Turbo endpoint must stream MP4 video")
                while chunk := response.read1(64 * 1024):
                    target.write(chunk)
                    if on_chunk:
                        on_chunk(chunk)
            with av.open(str(staged)) as media:
                if not media.streams.video or not media.streams.audio:
                    raise ValueError("Missing video or audio track in the Turbo response")
            staged.replace(clip.output)
        return clip.output
