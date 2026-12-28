"""Live wire contracts with local stand-ins for the model workers."""

from io import BytesIO

import av
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from gwm_elysium.live.api import create_app
from gwm_elysium.live.engine.audio_stream import AVFmp4Sink
from gwm_elysium.pe.captions import live_instruction


def test_sample_mode_uses_packaged_video_when_no_name_is_given(live_host):
    live_host.args.assets_dir = None
    with TestClient(create_app(live_host)) as client:
        config = client.get("/api/config").json()
        assert config["demo_assets"] == ["sample_dance.mp4", "sample_webcam.mp4"]
        sid = client.post("/api/session", json={"source_mode": "sample"}).raise_for_status().json()["sid"]
        assert live_host.sessions[sid].sample_path.endswith("sample_webcam.mp4")
        for name in config["demo_assets"]:
            with av.open(BytesIO(client.get(f"/demo_assets/{name}").content), mode="r") as video:
                assert next(video.decode(video=0)).width > 0


def test_packaged_presets_replay_with_their_reference_images(live_host):
    with TestClient(create_app(live_host)) as client:
        cards = client.get("/static/demo_assets/presets.json").json()
        assert len(cards) == len({card["id"] for card in cards}) == 227
        assert sum(card["category"] == "person" for card in cards) == 50
        images = {ref["demo_name"] for card in cards for ref in card["refs"]}
        assert len(images) == 56
        for name in images:
            client.get("/static/demo_assets/" + name).raise_for_status()

        for card in cards:
            body = {
                "instruction": card["instruction_en"],
                "refs": [dict(ref, packaged=True) for ref in card["refs"]],
                "compiled_prompt": card.get("compiled_prompt", ""),
            }
            plan = client.post("/api/pe/compile", json=body).raise_for_status().json()
            if body["compiled_prompt"]:
                assert plan["compiled_prompt"] == card["compiled_prompt"]
            else:
                assert live_instruction(plan["compiled_prompt"]) == card["instruction_en"]


def test_resolution_limit_and_reference_snapshot(live_host, tmp_path):
    Image.new("RGB", (16, 16)).save(tmp_path / "coat.png")
    ref = {"demo_name": "coat.png", "type": "object", "source_target": "the green coat"}
    edit = {"instruction": "Change the jacket.", "refs": [ref]}
    with TestClient(create_app(live_host)) as client:
        assert client.post("/api/session", json={"kv_window": 8}).status_code == 422
        assert client.post("/api/session", json={"decode_mode": "taeh3"}).status_code == 422
        assert client.post("/api/pe/compile", json={**edit, "refs": [ref] * 5}).status_code == 422
        sid = client.post("/api/session", json={"instruction": "Keep the scene."}).json()["sid"]
        session = live_host.sessions[sid]
        assert session.kv_window == 4
        url = f"/api/edit/{sid}"
        first = client.post(url, json=edit).json()
        assert first["revision"] == 1 and "the green coat" in first["compiled_prompt"]
        # The next edit arrives before the first one is consumed by the worker.
        second = client.post(url, json={**edit, "refs": []}).json()
        assert second["revision"] == 2 and second["compiled_prompt"] == first["compiled_prompt"]
        assert client.post(url, json={**edit, "clear_refs": True}).status_code == 422
        assert client.post(url, json={"instruction": "Too long " * 500}).status_code == 422
        assert session.take_edit(1)[0]["revision"] == 2
        final = client.post(url, json={"instruction": "Clear the scene.", "clear_refs": True}).json()
        assert final["revision"] == 3 and final["pe"]["effective_backend"] == "template"
        assert session.take_edit(2)[0]["refs"] == []


def test_websocket_drains_audio_video_before_reporting_failure(live_host):
    with TestClient(create_app(live_host)) as client:
        sid = client.post("/api/session", json={"instruction": "Keep the scene."}).json()["sid"]
        session = live_host.sessions[sid]
        session.sink = AVFmp4Sink(64, 64, max_read_bytes=1024)
        session.sink.push_chunk(np.zeros((17, 64, 64, 3), dtype=np.uint8))
        session.sink.close()
        session.error = "worker failed"
        payload = BytesIO()
        with client.websocket_connect(f"/ws/video/{sid}") as socket:
            assert "mp4a.40.2" in socket.receive_json()["mime"]
            while (event := socket.receive())["type"] == "websocket.send":
                payload.write(event["bytes"])
            assert event["code"] == 1011
        payload.seek(0)
        with av.open(payload, mode="r") as clip:
            assert clip.streams.audio[0].codec_context.sample_rate == 32000
            assert len(list(clip.decode(video=0))) == 17


def test_webcam_accepts_one_jpeg_source(live_host):
    import threading

    jpeg = BytesIO()
    Image.new("RGB", (16, 9), "red").save(jpeg, format="JPEG")
    with TestClient(create_app(live_host)) as client:
        sid = client.post("/api/session", json={"instruction": "Keep the scene."}).json()["sid"]
        session = live_host.sessions[sid]
        received = threading.Event()
        ingest = session.ingest

        def capture(frame, *, webcam):
            ingest(frame, webcam=webcam)
            received.set()

        session.ingest = capture
        with client.websocket_connect(f"/ws/v2v_in/{sid}") as source:
            with client.websocket_connect(f"/ws/v2v_in/{sid}") as duplicate:
                assert duplicate.receive()["code"] == 1008
            source.send_bytes(jpeg.getvalue())
            assert received.wait(2)
            frame, timestamp = session.in_queue[0]
            assert frame.shape == (session.height, session.width, 3)
            assert timestamp > 0 and frame[0, 0, 0] >= 250
