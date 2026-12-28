"""Live edits arriving while camera frames are being collected."""

from queue import Queue
from unittest.mock import Mock

import torch
from fastapi.testclient import TestClient

from gwm_elysium.live.api import create_app
from gwm_elysium.live.engine.playback import render


def test_edit_during_input_wait_takes_effect_on_the_following_chunk(live_host, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    live_host.encoder = Mock()
    live_host.encoder.images.return_value = (None, [], [])
    live_host.encoder.prompt.return_value = (None, None)
    live_host.encoder.video_features.return_value = (0, None, 1)
    live_host.transport = Mock()
    live_host.transport.step_v2v.return_value = (torch.empty(5, 96), None)

    with TestClient(create_app(live_host)) as client:
        opening = {"instruction": "Daylight.", "cues": [{"at_ms": 700, "prompt": "Sunset."}], "max_chunks": 4}
        sid = client.post("/api/session", json=opening).raise_for_status().json()["sid"]
        session = live_host.sessions[sid]
        prompts = []

        def receive(*, timeout):
            index = len(prompts)
            prompts.append(session.prompt)
            if index == 1:
                edit = {"instruction": "Moonlight.", "clear_hist": True}
                client.post(f"/api/edit/{sid}", json=edit).raise_for_status()
            # Chunk 2 is already prefetched at the old timestamp when the edit commits.
            timestamp = (0, 1, 2, 1)[index]
            return index, timestamp, (timestamp, None, index, 0, 0), 0

        prepared = Mock()
        prepared.get.side_effect = receive
        decoded = Queue()
        render(live_host, session, {"lat_h": 2, "lat_w": 2, "target_t0": 100}, prepared, decoded, None)

    assert "Daylight." in prompts[0] and "Sunset." in prompts[1]
    assert "Moonlight." in prompts[2] and prompts[2] == prompts[3]
    live_host.encoder.video_features.assert_called_once_with(2, 0)
    live_host.encoder.video.assert_not_called()
    steps = live_host.transport.step_v2v.call_args_list
    for index, (local, step) in enumerate(zip((0, 1, 0, 1), steps, strict=True)):
        chunk, seed, _, _, timestamp, _, source = step.args
        assert chunk == timestamp == local
        assert source == index and seed == session.seed + index * 1009
        assert decoded.get_nowait()[-1]["hard_cut_video"] == (index == 2)
