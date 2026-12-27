"""Check independent identity and continuation frames on the wire."""

import io
import json
from email.message import Message
from urllib.request import Request

import numpy as np
import pytest
from PIL import Image

from gwm_elysium.avatar.session import Clip
from gwm_elysium.avatar.turbo import TurboRenderer
from gwm_elysium.live.engine.audio_stream import AVFmp4Sink
from gwm_elysium.pe.media import encode_image_data_url


class Response(io.BytesIO):
    def __init__(self, data, media_type):
        super().__init__(data)
        self.headers = Message()
        self.headers["Content-Type"] = media_type


def test_turbo_stream_preserves_identity_and_last_visible_frame(tmp_path, monkeypatch):
    portrait = tmp_path / "portrait.png"
    frame = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), "green").save(portrait)
    Image.new("RGB", (64, 64), "blue").save(frame)
    clip = Clip(portrait, frame, "<d>[Chinese] 你好。</d>", tmp_path / "clip.mp4")
    mux = AVFmp4Sink(64, 64, with_audio=True)
    mux.push_chunk(np.zeros((17, 64, 64, 3), np.uint8), np.zeros((2, 22667), np.float32))
    mux.close()
    data, _, _ = mux.read_from(0)
    responses = iter([Response(data, "video/mp4"), Response(b"{}", "application/json")])

    def generate(request: Request, timeout):
        assert request.get_header("Authorization") == "Bearer avatar-test"
        assert isinstance(request.data, bytes)
        assert json.loads(request.data) == {
            "ref_image_url": encode_image_data_url(portrait),
            "image_url": encode_image_data_url(frame),
            "prompt": clip.prompt,
            "steps": 4,
            "stream": True,
            "audio": True,
            "duration": 4,
            "resolution": "480p",
        }
        return next(responses)

    monkeypatch.setenv("AVATAR_TURBO_API_KEY", "avatar-test")
    monkeypatch.setattr("urllib.request.urlopen", generate)
    renderer = TurboRenderer("https://example.invalid/generate")
    chunks = []
    assert renderer(clip, on_chunk=chunks.append) == clip.output
    assert clip.output.read_bytes() == b"".join(chunks) == data
    with pytest.raises(ValueError, match="MP4"):
        renderer(clip)
    assert clip.output.read_bytes() == data
