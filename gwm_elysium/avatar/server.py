"""Browser entry point for a portrait conversation on the distributed AV engine."""

import asyncio
from dataclasses import replace

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from gwm_elysium.pe.api_client import QWEN4_MODEL

from .cli import endpoint
from .stage import CARDS, WEB, Stage


def create_avatar_app(host):
    app = FastAPI(title="GWM-Elysium • Conversational avatars")
    app.mount("/static", StaticFiles(directory=WEB), name="static")
    chat = replace(endpoint("AVATAR_CHAT", QWEN4_MODEL), backend="qwen4")
    renderer = asyncio.Lock()

    @app.get("/")
    @app.get("/expo")
    def page():
        return FileResponse(WEB / "index.html")

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "gpus": host.world_size,
            "sp": host.sp,
            "fp8": host.dit_fp8_enabled,
            "attention": host.dit_attn_backend,
            "decode": host.args.decode,
            "dist_vae": host.dist_vae_decode and host.args.decode == "exact",
            "chat": chat.model,
            "pe": "local_avatar",
            "width": host.args.width,
            "height": host.args.height,
            "busy": renderer.locked(),
        }

    @app.websocket("/ws")
    async def connect(ws: WebSocket):
        from .conversation import Conversation

        await ws.accept()
        selection = await ws.receive_json()
        avatar = selection.get("avatar")
        if selection.get("type") != "start" or avatar not in CARDS:
            await ws.close(code=1008)
            return
        session = Conversation(ws, host, renderer, chat, Stage(avatar))
        try:
            await session.start()
            while True:
                await session.receive(await ws.receive_json())
        except WebSocketDisconnect:
            pass
        finally:
            await session.stop()

    return app
