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
    live_host.transport.step.return_value = (torch.empty(5, 96), None)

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
            return index, index, timestamp, (timestamp, None, index, 0, 0), 0

        prepared = Mock()
        prepared.get.side_effect = receive
        decoded = Queue()
        render(live_host, session, {"lat_h": 2, "lat_w": 2, "target_t0": 100}, prepared, decoded, None)

    assert "Daylight." in prompts[0] and "Sunset." in prompts[1]
    assert "Moonlight." in prompts[2] and prompts[2] == prompts[3]
    live_host.encoder.video_features.assert_called_once_with(2, 0)
    live_host.encoder.video.assert_not_called()
    steps = live_host.transport.step.call_args_list
    for index, (local, step) in enumerate(zip((0, 1, 0, 1), steps, strict=True)):
        chunk, seed, _, _, timestamp, _, source = step.args
        assert chunk == timestamp == local
        assert source == index and seed == session.seed + index * 1009
        assert decoded.get_nowait()[-1]["hard_cut_video"] == (index == 2)


def test_preset_restart_stack_and_restore_share_one_output_clock(live_host, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    live_host.rope_mode = "sliding_local"
    live_host.encoder = Mock()
    live_host.encoder.images.return_value = (None, [], [])
    live_host.encoder.prompt.return_value = (None, None)
    live_host.encoder.video.side_effect = lambda frames, index, seed, ts_chunk: (ts_chunk, None, index, 0, 0)
    live_host.transport = Mock()
    live_host.transport.step.return_value = (torch.empty(5, 96), None)

    with TestClient(create_app(live_host)) as client:
        sid = client.post("/api/session", json={"instruction": "Daylight."}).json()["sid"]
        sess = live_host.sessions[sid]
        edits = [
            {"instruction": "Red jacket.", "restart": True},
            {"instruction": "Red jacket and snow."},
            {"passthrough": True},
            {"instruction": "Moonlight."},
        ]
        frames = iter(range(5))

        def receive(*, timeout):
            i = next(frames, None)
            if i is None:
                return None
            if i < len(edits):
                client.post(f"/api/edit/{sid}", json=edits[i]).raise_for_status()
            return i, i, i, (i, None, i, 0, 0), 0

        decoded = Queue()
        prepared = Mock()
        prepared.get.side_effect = receive
        render(live_host, sess, {"lat_h": 2, "lat_w": 2, "target_t0": 100}, prepared, decoded, None)

    calls = live_host.transport.step.call_args_list
    assert [call.kwargs["steps"] for call in calls] == [8, 8, 4, 8]
    for call, index in zip(calls, (0, 0, 1, 0), strict=True):
        assert call.args[0] == call.args[4] == call.args[6] == index
        assert call.args[1] == sess.seed + index * 1009
    output = [decoded.get_nowait() for _ in range(5)]
    assert [item[-1]["global_chunk"] for item in output] == list(range(5))
    assert output[3][0] == 3 and output[3][-1]["passthrough"]
    assert sess.applied_revision == 4
