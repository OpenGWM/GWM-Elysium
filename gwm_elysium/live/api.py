"""Browser controls for live editing, prompt previews and timed cues."""

import asyncio
import uuid
from pathlib import Path

import torch

from gwm_elysium.core.checkpoint import SGF_STEPS

from .engine.audio_stream import CHUNK_PIXEL_FRAMES
from .engine.dit_schedule import FIRST_CHUNK_STEPS
from .engine.session import LiveAVSession, cue_schedule


def aligned(size: int) -> int:
    return max(256, min(1344, size // 32 * 32))


def resolutions(host, default_size: tuple[int, int]):
    sizes = [(832, 480), (1344, 768)]
    if not (host.is_low_vram_ada and host.ddev == host.dev and host.dev_total_gb < 52):
        sizes.insert(1, (1024, 576))
    if default_size not in sizes:
        sizes.append(default_size)
    return [
        {
            "label": f"{width}×{height} ({height}p)",
            "width": width,
            "height": height,
            "max_kv_window": host.max_kv_window_for(width, height),
        }
        for width, height in sizes
    ]


def create_app(host):
    from fastapi import Body, FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import ValidationError

    from .presets import attach_preset_planner
    from .requests import PACKAGED_ASSETS, VIDEOS, Edit, Point, Prompt, SessionRequest, asset, decode_image, is_asset
    from .streaming import attach_streams

    args = host.args
    app = FastAPI(title="GWM-Elysium-v1 live editing")
    cors_origins = [o.strip() for o in args.cors_origins.split(",") if o.strip()]
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    web = PACKAGED_ASSETS.parent
    app.mount("/static", StaticFiles(directory=web), name="static")
    attach_streams(app, host.sessions)
    attach_preset_planner(app, host.pe)
    demo_dir = Path(args.assets_dir).resolve() if args.assets_dir else PACKAGED_ASSETS
    width, height = aligned(args.width), aligned(args.height)
    decoder = "exact" if args.decode == "taeh3" and host.taeh3 is None else args.decode

    def session_for(sid: str) -> LiveAVSession:
        session = host.sessions.get(sid)
        if session is None:
            raise HTTPException(404, "Session not found")
        return session

    @app.get("/")
    def index():
        return FileResponse(web / "index.html")

    @app.get("/demo_assets/{name}")
    def demo_asset(name: str):
        return FileResponse(asset(demo_dir, name, VIDEOS))

    def capabilities():
        return {
            "instance_id": host.instance_id,
            "default_decode": decoder,
            "default_audio_enabled": bool(args.audio) and host.audio_capable,
            "audio_capable": host.audio_capable,
            "dist_vae_decode": host.dist_vae_decode,
            "taeh3_available": host.taeh3 is not None,
            "taeh3_encode": bool(args.taeh3_encode),
            "pe_mode": host.pe.cfg.mode,
            "pe_model": host.pe.model,
            "pe_vlm_available": host.pe.model is not None,
            "require_pe": args.require_pe,
            "checkpoint_name": Path(args.checkpoint).name,
            "rope_mode": host.rope_mode,
            "is_low_vram_ada": host.is_low_vram_ada,
        }

    @app.get("/api/health")
    def health():
        # Querying worker GPUs here would create extra CUDA contexts.
        vram = []
        for device in dict.fromkeys((host.dev, host.ddev)):
            free, total = torch.cuda.mem_get_info(device)
            vram.append(
                {
                    "gpu": device.index,
                    "used_gib": round((total - free) / 2**30, 2),
                    "total_gib": round(total / 2**30, 2),
                }
            )
        return {
            "ok": True,
            "sp": host.sp,
            "gpus": host.world_size,
            "world_size": host.world_size,
            "topology": host.topology_name,
            "vram_total_gib": round(host.dev_total_gb, 1),
            "device_name": host.device_name,
            "fp8_enabled": host.dit_fp8_enabled,
            "attention_backend": host.dit_attn_backend,
            "vram": vram,
            **capabilities(),
        }

    @app.get("/api/config")
    def get_config():
        return {
            "default_width": width,
            "default_height": height,
            "steps": SGF_STEPS,
            "default_steps": SGF_STEPS,
            "first_chunk_steps": FIRST_CHUNK_STEPS,
            "valid_steps": [SGF_STEPS],
            **capabilities(),
            "default_kv_window": args.kv_window,
            "max_kv_window": host.max_kv_window_for(width, height),
            "default_refresh_chunks": args.refresh_chunks,
            "demo_assets": sorted(p.name for p in demo_dir.glob("*") if is_asset(p, VIDEOS)),
            "valid_video_shifts": host.valid_video_shifts,
            "valid_audio_shifts": host.valid_audio_shifts,
            "resolutions": resolutions(host, (width, height)),
        }

    @app.post("/api/pe/compile")
    def pe_compile(body: Prompt):
        session = session_for(body.sid) if body.sid else None
        return body.compile(host, body.load_refs(demo_dir), session=session, strict=args.require_pe)

    @app.post("/api/pe/identify_point")
    def pe_identify_point(body: Point):
        frame = body.current_frame(session_for(body.sid) if body.sid else None)
        if frame is None:
            raise HTTPException(400, "Pass frame_b64 or a session with a visible frame")
        return host.pe.identify_point(frame, body.nx, body.ny)

    @app.post("/api/pe/describe_ref")
    def pe_describe_ref(image_b64: str = Body(embed=True)):
        return host.pe.describe_reference(decode_image(image_b64))

    @app.post("/api/session")
    def create_session(body: SessionRequest):
        video_shift = args.video_shift if body.video_shift is None else body.video_shift
        audio_shift = args.audio_shift if body.audio_shift is None else body.audio_shift
        if video_shift not in host.valid_video_shifts or audio_shift not in host.valid_audio_shifts:
            raise HTTPException(422, "Select video and audio shifts from /api/config")
        w, h = aligned(body.width or width), aligned(body.height or height)
        decode_mode = body.decode_mode or decoder
        if decode_mode == "taeh3" and host.taeh3 is None:
            raise HTTPException(422, "TAEH3 decoding requires --taeh3-model")
        kv_window = body.kv_window or min(args.kv_window, host.max_kv_window_for(w, h))
        problem = host.check_session_vram_admission(w, h, kv_window, decode_mode)
        if problem:
            raise HTTPException(422, problem)

        sample = None
        if body.source_mode == "sample":
            sample = str(asset(demo_dir, body.sample_name or "sample_webcam.mp4", VIDEOS))
        save_path = body.save_path(args.allow_save_dir)
        if sample and save_path and Path(save_path) == Path(sample).resolve():
            raise HTTPException(422, "The recording would overwrite its source video")
        refs = [] if body.passthrough else body.load_refs(demo_dir)
        try:
            cues, result = cue_schedule(body.cues, body.max_chunks, refs, require_compiled=args.require_pe)
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if result is None and not body.passthrough and (body.instruction or body.compiled_prompt or args.require_pe):
            result = body.compile(
                host, refs, sample=sample, defer=body.defer_pe and not sample and not cues, strict=args.require_pe
            )

        session = LiveAVSession(
            sid=uuid.uuid4().hex[:10],
            width=w,
            height=h,
            video_shift=video_shift,
            audio_shift=audio_shift,
            decode_mode=decode_mode,
            audio_enabled=host.audio_capable
            and (bool(args.audio) if body.audio_enabled is None else body.audio_enabled),
            source_mode=body.source_mode,
            sample_path=sample,
            passthrough=body.passthrough and result is None,
            prompt=result["compiled_prompt"] if result else "",
            refs=refs,
            seed=args.seed if body.seed is None else body.seed,
            kv_window=kv_window,
            max_chunks=body.max_chunks,
            pace_sample=body.pace_sample,
            refresh_chunks=body.refresh_chunks or args.refresh_chunks,
            save_mp4_path=save_path,
            crf=args.crf,
            cues={k: v for k, v in cues.items() if k},
        )
        if cues:
            session.meta["cue_frames"] = [k * CHUNK_PIXEL_FRAMES for k in cues]
        try:
            host.start_session(session)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        if not session.ready.wait(180.0):
            session.request_stop()
            raise HTTPException(504, "Timed out starting live session")
        if session.error:
            raise HTTPException(500, session.error)
        return {"sid": session.sid, "meta": session.meta, "pe": result}

    def prepare_edit(session: LiveAVSession, body: Edit):
        if body.clear_refs and body.refs:
            raise HTTPException(422, "Cannot set and clear reference images together")
        refs = body.load_refs(demo_dir)
        if not refs and not (body.clear_refs or body.restart):
            with session.edit_lock:
                refs = list(session.accepted_refs)
        result = body.compile(host, refs, session=session, strict=args.require_pe or body.opening_pe)
        prompt = result["compiled_prompt"]
        try:
            count = host.estimate_global_prompt_tokens(prompt, refs)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if count is not None and session.g_text_slot is not None and count > session.g_text_slot:
            raise HTTPException(422, f"Prompt needs {count} tokens but this session allows {session.g_text_slot}")
        return refs, result

    @app.post("/api/edit/{sid}")
    async def edit_session(sid: str, request: Request):
        session = session_for(sid)
        # Order before reading large uploads. Only a successful edit can supersede an earlier one.
        with session.edit_lock:
            session.edit_arrival_seq += 1
            arrival = session.edit_arrival_seq
        try:
            body = Edit.model_validate_json(await request.body())
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_input=False, include_url=False)) from exc
        with session.edit_lock:
            if session.stop or host.active_sid != sid:
                raise HTTPException(409, "Session is no longer active")
            if body.opening_pe and (session.edit_revision or session.meta.get("cue_frames")):
                raise HTTPException(409, "The opening prompt has been superseded")
        if body.passthrough:
            refs, result, prompt = [], None, ""
        else:
            refs, result = await asyncio.to_thread(prepare_edit, session, body)
            prompt = result["compiled_prompt"]
        with session.edit_lock:
            if session.stop or host.active_sid != sid:
                raise HTTPException(409, "Session stopped before the edit was accepted")
            if body.base_revision is not None and (
                body.base_revision != session.applied_revision
                or body.base_revision != session.edit_revision
                or session.meta.get("cue_frames")
                or arrival != session.edit_arrival_seq
            ):
                raise HTTPException(409, "The source edit has changed.")
            superseded = arrival < session.last_accepted_arrival_seq
            if not superseded:
                session.last_accepted_arrival_seq = arrival
                session.edit_revision += 1
                session.accepted_refs = refs
                session.pending_edit = {
                    "revision": session.edit_revision,
                    "prompt": prompt,
                    "refs": refs,
                    "clear_hist": body.clear_hist or body.passthrough or body.restart,
                    "restart": body.restart,
                    "passthrough": body.passthrough,
                }
            revision = session.edit_revision
        return {"ok": True, "revision": revision, "superseded": superseded, "compiled_prompt": prompt, "pe": result}

    @app.post("/api/refresh_hist/{sid}")
    def refresh_hist(sid: str):
        session = session_for(sid)
        with session.edit_lock:
            session.pending_refresh = True
        return {"ok": True}

    @app.post("/api/stop/{sid}")
    def stop_session(sid: str):
        session = host.sessions.get(sid)
        if session is not None:
            session.request_stop()
        return {"ok": True}

    @app.get("/api/stats/{sid}")
    def session_stats(sid: str, limit: int = 60):
        session = session_for(sid)
        return {
            "sid": sid,
            "instance_id": host.instance_id,
            "done": session.done_ev.is_set(),
            "error": session.error,
            "chunks_done": session.chunks_done,
            "dropped_in_groups": session.in_dropped_groups,
            "record_truncated": session.record_truncated,
            "applied_revision": session.applied_revision,
            "meta": session.meta,
            "latest": session.chunk_stats[-1] if session.chunk_stats else None,
            "history": session.chunk_stats[-max(1, min(1000, limit)) :],
        }

    return app
