"""Run the real live session API and chunk arbitration with an idle CPU worker."""

import asyncio

import httpx


def test_timed_edits_and_manual_priority(live_host):
    from gwm_elysium.live.api import create_app

    sessions = live_host.sessions
    app = create_app(live_host)

    async def exercise():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            cues = [
                {"at_ms": 0, "prompt": "A yellow wall."},
                {"at_ms": 708, "prompt": "A red wall."},
                {"at_ms": 709, "prompt": "A green wall."},
                {"at_ms": 1000, "prompt": "A blue wall."},
                {"at_ms": 1600, "prompt": "A stone wall."},
            ]
            payload = {"cues": cues, "instruction": "Ignored", "refresh_chunks": 3}
            response = await client.post("/api/session", json=payload)
            assert response.status_code == 200
            sid = response.json()["sid"]
            session = sessions[sid]
            assert response.json()["meta"]["cue_frames"] == [0, 17, 34, 51]
            assert "yellow wall" in session.prompt and "red wall" not in session.prompt
            assert session.take_edit(0) == (None, False)
            edit, refresh = session.take_edit(1)
            assert "red wall" in edit["prompt"] and "blue wall" not in edit["prompt"] and not refresh
            assert session.take_edit(1) == (None, False)
            assert "green wall" not in session.cues[2] and "blue wall" in session.cues[2]
            result = await client.post(f"/api/edit/{sid}", json={"instruction": "Manual", "clear_hist": True})
            assert result.status_code == 200
            edit, refresh = session.take_edit(2)
            assert "Manual" in edit["prompt"] and edit["clear_hist"] and not refresh
            assert session.take_edit(2) == (None, False)
            await client.post(f"/api/refresh_hist/{sid}")
            # The global index reaches 3 while the local KV clock restarts.
            edit, refresh = session.take_edit(3)
            assert refresh and "stone wall" in edit["prompt"]
            assert session.take_edit(4) == (None, False)

            for invalid in (
                None,
                {},
                list(reversed(cues)),
                [{"at_ms": True, "prompt": "X"}],
                [{"at_ms": 1000, "prompt": "subject_definitions:\nmalformed\nedit_instruction:\nX"}],
                [{"at_ms": 1, "prompt": " "}],
                [{"at_ms": 1, "prompt": "summary: embedded section"}],
                [{"at_ms": 1, "prompt": "X", "unknown": 0}],
            ):
                rejected = await client.post("/api/session", json={"cues": invalid})
                assert rejected.status_code == 422
            late = await client.post("/api/session", json={"max_chunks": 3, "cues": cues})
            assert late.status_code == 422 and len(sessions) == 1

    asyncio.run(exercise())


def test_stale_compiled_cue_is_skipped_after_a_reference_change(live_host, tmp_path):
    from unittest.mock import Mock

    from fastapi.testclient import TestClient
    from PIL import Image

    from gwm_elysium.live.api import create_app
    from gwm_elysium.live.engine.playback import apply_edit
    from gwm_elysium.pe.live import format_live_edit

    Image.new("RGB", (16, 16), "red").save(tmp_path / "coat.jpg")
    compiled = format_live_edit("Make the coat blue.", [])["compiled_prompt"]
    cues = [{"at_ms": 1000, "prompt": compiled}, {"at_ms": 2000, "prompt": "Keep the coat and add rain."}]
    live_host.encoder = Mock()
    live_host.encoder.images.return_value = (None, [], [])
    live_host.encoder.prompt.return_value = (None, None)
    live_host.transport = Mock()
    with TestClient(create_app(live_host)) as client:
        sid = client.post("/api/session", json={"cues": cues}).json()["sid"]
        session = live_host.sessions[sid]
        assert session.cues[2] == compiled
        manual = {"instruction": "Match the coat.", "refs": [{"demo_name": "coat.jpg"}]}
        response = client.post(f"/api/edit/{sid}", json=manual)
        assert response.status_code == 200
        apply_edit(live_host, session, *session.take_edit(1), 100, 1)
        session.pending_refresh = True
        assert session.take_edit(2) == (None, True)
        assert session.prompt == response.json()["compiled_prompt"]
        assert not session.stop and session.error is None
        stats = client.get(f"/api/stats/{sid}").json()
        assert "Skipped cue at frame 34" in stats["meta"]["last_edit_error"]
        apply_edit(live_host, session, *session.take_edit(3), 100, 3)
        assert "add rain" in session.prompt and "<Picture 1>" in session.prompt
        assert "last_edit_error" not in session.meta
