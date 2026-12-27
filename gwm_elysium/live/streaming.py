"""JPEG camera uplink, fragmented MP4 playback and downloadable recordings."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .engine.inputs import resize_cover


def decode_frame(data: bytes, width: int, height: int):
    if not data or len(data) > 4 * 1024 * 1024:
        return None
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return resize_cover(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), width, height)


def attach_streams(app: FastAPI, sessions):
    uplinks: set[str] = set()

    @app.get("/api/download/{sid}")
    def download_mp4(sid: str):
        session = sessions.get(sid)
        if session is None or not session.recorded_rgb:
            raise HTTPException(404, "No recorded frames yet")
        directory = TemporaryDirectory()
        path = Path(directory.name) / f"gwm_elysium_{sid}.mp4"
        try:
            session.save(path)
        except Exception:
            directory.cleanup()
            raise
        return FileResponse(
            path, media_type="video/mp4", filename=path.name, background=BackgroundTask(directory.cleanup)
        )

    @app.websocket("/ws/v2v_in/{sid}")
    async def camera(ws: WebSocket, sid: str):
        await ws.accept()
        session = sessions.get(sid)
        if session is None or session.stop or session.source_mode != "webcam" or sid in uplinks:
            await ws.close(code=1008)
            return
        uplinks.add(sid)
        try:
            while not session.stop:
                try:
                    data = await asyncio.wait_for(ws.receive_bytes(), timeout=1.0)
                except TimeoutError:
                    continue
                rgb = await asyncio.to_thread(decode_frame, data, session.width, session.height)
                if rgb is not None:
                    session.ingest(rgb, webcam=True)
            await ws.close()
        except WebSocketDisconnect:
            pass
        finally:
            uplinks.discard(sid)

    @app.websocket("/ws/video/{sid}")
    async def video(ws: WebSocket, sid: str):
        await ws.accept()
        session = sessions.get(sid)
        if session is None:
            await ws.close(code=1008)
            return
        try:
            while session.sink is None and not session.stop:
                await asyncio.sleep(0.05)
            sink = session.sink
            if sink is not None:
                while True:
                    mime = await asyncio.to_thread(sink.wait_mime, 0.5)
                    if mime or sink.closed:
                        break
                if mime:
                    await ws.send_json({"type": "mime", "mime": mime})
                    offset = 0
                    while True:
                        try:
                            data, offset, closed = await asyncio.to_thread(sink.read_from, offset, 0.5)
                        except RuntimeError:
                            await ws.close(code=1011, reason="Playback fell behind. Reconnect to resume.")
                            return
                        if data:
                            await ws.send_bytes(data)
                        elif closed:
                            break
            if session.error:
                await ws.close(code=1011, reason="Media stream failed")
            else:
                await ws.close()
        except WebSocketDisconnect:
            pass
