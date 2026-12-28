"""One session owns the generation loop and all DiT collectives."""

import queue
import time
from contextlib import closing

import torch

from gwm_elysium.core.checkpoint import SGF_STEPS
from gwm_elysium.pe.live import format_live_edit

from .audio_stream import (
    AUDIO_SAMPLE_RATE,
    VIDEO_FPS,
    AVFmp4Sink,
    StreamingAudioDecoder,
)
from .decoding import WindowDecoder, decode, mux
from .dit_schedule import FIRST_CHUNK_STEPS
from .dit_worker import CHUNK_LAT, RecoverableEditError
from .inputs import prefetch
from .positions import image_positions, session_metadata
from .recording import quality_recording
from .session import LiveAVSession, log, put, take


def begin(host, sess):
    generator = None
    if sess.first_frame is not None:
        from gwm_elysium.core.preparation import request_generator

        generator = request_generator(sess.seed)
        img_rows, ref_fgs, qwen_refs = host.encoder.portrait(sess, generator)
    else:
        img_rows, ref_fgs, qwen_refs = host.encoder.images(sess.refs, sess.seed)
    if not sess.prompt.strip():
        instruction = (
            "Apply the supplied visual reference faithfully while preserving unedited regions and motion."
            if sess.refs
            else "Preserve the original scene, person, clothing, lighting, and natural motion."
        )
        sess.prompt = sess.meta["active_prompt"] = format_live_edit(instruction, sess.refs)["compiled_prompt"]
    g_emb, tags = host.encoder.prompt(sess.prompt, refs=qwen_refs)
    meta = session_metadata(sess, host.vae_spatial_ratio, tags, ref_fgs, sliding=host.rope_mode == "sliding_local")
    sess.g_text_slot = sess.meta["g_text_slot"] = meta["g_text_slot"]
    if generator is not None:
        meta.update(noise_state=generator.get_state(), max_chunks=sess.max_chunks)
    host.transport.start(meta, g_emb, img_rows)

    return meta


def apply_edit(host, sess, edit, refresh, target_t0, dit_chunk, global_chunk=0):
    rollover = dit_chunk >= sess.refresh_chunks and (not sess.quality or host.rope_mode == "native_absolute")
    cut = refresh or bool(edit and edit.get("clear_hist"))
    if edit and edit.get("passthrough"):
        host.transport.reset_hist()
        sess.passthrough = True
        sess.prompt = sess.meta["active_prompt"] = ""
        sess.refs = []
        sess.applied_revision = sess.meta["revision"] = edit["revision"]
        sess.meta.pop("last_edit_error", None)
        return True, False
    if edit is not None:
        cut = cut or sess.passthrough
        refs = edit.get("refs", sess.refs)
        rows, grids, references = host.encoder.images(refs, sess.seed)
        text, tags = host.encoder.prompt(edit["prompt"], refs=references)
        try:
            host.transport.update_global(
                text, tags, rows, image_positions(grids, target_t0), clear_hist=cut or rollover
            )
        except RecoverableEditError as exc:
            sess.meta["last_edit_error"] = str(exc)
            with sess.edit_lock:
                if sess.pending_edit is None:
                    sess.accepted_refs = list(sess.refs)
            cut = refresh
        else:
            if sess.passthrough or edit.get("restart"):
                sess.generation_start = global_chunk
            sess.passthrough = False
            sess.prompt = sess.meta["active_prompt"] = edit["prompt"]
            sess.refs = list(refs)
            sess.applied_revision = edit.get("revision", sess.applied_revision)
            sess.meta["revision"] = sess.applied_revision
            sess.meta.pop("last_edit_error", None)
            return cut, rollover
    if cut or rollover:
        host.transport.reset_hist()
    return cut, rollover


def flush_tiles(host, sess, decoder, dec_q):
    """Finish the previous lookahead before a cut or end of source."""
    start = time.perf_counter()
    tail = decoder.flush()
    if tail is not None:
        ready = torch.cuda.current_stream(host.dev).record_event()
        meta = {"dist_vid_ms": (time.perf_counter() - start) * 1000, "is_flush": True}
        put(dec_q, (tail.detach(), None, ready, meta), sess.cancel_ev)
    decoder.reset()


def video_condition(host, item, seed, generation, dit_chunk):
    """Re-encode a prefetched chunk only if an edit changed its noise or clock."""
    frames, prepared_generation, timestamp, encoded, _ = item
    desired = dit_chunk if host.rope_mode == "native_absolute" else generation
    if encoded is None or prepared_generation != generation:
        return host.encoder.video(frames, generation, seed, ts_chunk=desired)
    if timestamp == desired:
        return encoded
    _, _, rows, q_ms, v_ms = encoded
    text, tags, elapsed = host.encoder.video_features(frames, desired)
    return text, tags, rows, q_ms + elapsed, v_ms


def render(host, sess, meta, prep_q, dec_q, distributed):
    from gwm_elysium.pipeline.latents import unpatchify_video_tokens

    lat_h, lat_w = meta["lat_h"], meta["lat_w"]
    if distributed:
        lat_std = torch.tensor(host.vae_config.latents_std, device=host.dev).view(1, -1, 1, 1, 1)
        lat_mean = torch.tensor(host.vae_config.latents_mean, device=host.dev).view(1, -1, 1, 1, 1)
    global_chunk = 0
    dit_chunk = 0
    t_prev_dit = time.perf_counter()

    while not sess.stop and (not sess.max_chunks or global_chunk < sess.max_chunks):
        if sess.first_frame is not None:
            cut = rollover = hard_cut_audio = False
            generation = global_chunk
            frames = t_emb = t_tags = src_rows = None
            q_ms = v_ms = 0.0
            t_last_in = time.time()
            steps = SGF_STEPS
        else:
            # Commit this chunk's controls before waiting for input. Later edits belong to the next chunk.
            edit, refresh = sess.take_edit(global_chunk)
            cut, rollover = apply_edit(host, sess, edit, refresh, meta["target_t0"], dit_chunk, global_chunk)
            # Three chunks contain an integral number of audio ticks.
            hard_cut_audio = cut or (rollover and dit_chunk % 3 != 0)
            if cut or rollover:
                sess.history_start = global_chunk
                dit_chunk = 0

            ok, item = take(prep_q, sess.cancel_ev)
            if not ok or item is None or sess.stop:
                break
            frames, t_last_in = item[0], item[-1]
            if sess.passthrough:
                if distributed and cut:
                    flush_tiles(host, sess, distributed, dec_q)
                raw = {"global_chunk": global_chunk, "t_last_in": t_last_in, "hard_cut_video": cut, "passthrough": True}
                if not put(dec_q, (frames, None, None, raw), sess.cancel_ev):
                    break
                if sess.source_mode == "sample":
                    sess.latest_in_frame = frames[-1].copy()
                global_chunk += 1
                t_prev_dit = time.perf_counter()
                continue
            # Preset restarts rewind both noise streams without rewinding playback or timed cues.
            generation = global_chunk - sess.generation_start
            t_emb, t_tags, src_rows, q_ms, v_ms = video_condition(host, item, sess.seed, generation, dit_chunk)
            steps = FIRST_CHUNK_STEPS if generation == 0 and not sess.quality else SGF_STEPS
        t_d0 = time.perf_counter()
        vid_rows, aud_rows = host.transport.step(
            dit_chunk,
            sess.seed + generation * 1009,
            sess.video_shift,
            sess.audio_shift,
            t_emb,
            t_tags,
            src_rows,
            audio_enabled=sess.audio_enabled,
            steps=steps,
        )
        dit_ms = (time.perf_counter() - t_d0) * 1000.0
        now_c = time.perf_counter()
        dit_period_ms = (now_c - t_prev_dit) * 1000.0
        t_prev_dit = now_c

        z5 = unpatchify_video_tokens(vid_rows.float(), CHUNK_LAT, lat_h, lat_w, 24, (1, 2, 2))
        cmeta = {
            "global_chunk": global_chunk,
            "dit_chunk": dit_chunk,
            "steps": steps,
            "dit_ms": dit_ms,
            "qwen_ms": q_ms,
            "vae_enc_ms": v_ms,
            "dit_period_ms": dit_period_ms,
            "t_last_in": t_last_in,
            "reset_tae": cut or rollover,
            "hard_cut_video": cut,
            "hard_cut_audio": hard_cut_audio,
            "is_flush": False,
        }

        payload = z5
        if distributed:
            if cut:
                flush_tiles(host, sess, distributed, dec_q)
            start = time.perf_counter()
            payload = distributed.push(z5.float() * lat_std + lat_mean)
            cmeta["dist_vid_ms"] = (time.perf_counter() - start) * 1000.0 if payload is not None else 0.0
        ready_ev = torch.cuda.current_stream(host.dev).record_event()
        if not put(dec_q, (payload, aud_rows, ready_ev, cmeta), sess.cancel_ev):
            break
        if sess.source_mode == "sample" and frames is not None:
            # Prefetch may already hold future chunks. Expose only the last committed source frame.
            sess.latest_in_frame = frames[-1].copy()
        global_chunk += 1
        dit_chunk += 1

    # Sharded decoding must run on the same thread as DiT collectives.
    if distributed and not sess.stop:
        flush_tiles(host, sess, distributed, dec_q)


def output_stream(sess):
    if sess.quality:
        return quality_recording(sess)
    sess.sink = AVFmp4Sink(
        sess.width, sess.height, fps=VIDEO_FPS, audio_sr=AUDIO_SAMPLE_RATE, with_audio=sess.audio_enabled
    )
    return closing(sess.sink)


def run_workers(sess, host, sink, meta, start):
    dec_q, mux_q, prep_q = queue.Queue(2), queue.Queue(2), queue.Queue(1)
    workers = []
    sharded = host.dist_vae_decode and sess.decode_mode != "taeh3"
    if sess.decode_mode == "taeh3":
        from .taehv import StreamingTAEH3Decoder

        video = StreamingTAEH3Decoder(host.taeh3, use_cuda_graph=host._taeh3_graph)
    else:
        window = host.transport.vae_decode_window if sharded else host.window_decode
        video = WindowDecoder(host.vae_dec, window)
    audio = StreamingAudioDecoder(host.audio_vae, host.ddev, strict=sess.quality)
    try:
        workers.append(sess.start_worker(mux, mux_q, sink))
        workers.append(sess.start_worker(decode, host, video, audio, dec_q, mux_q, sharded))
        sess.meta.update(start_s=round(time.perf_counter() - start, 2), dist_vae_decode=sharded)
        sess.ready.set()
        if sess.first_frame is None:
            workers.append(sess.start_worker(prefetch, host.encoder, prep_q, host.rope_mode))
        render(host, sess, meta, prep_q, dec_q, video if sharded else None)
    except Exception:
        sess.request_stop()
        raise
    finally:
        put(dec_q, None, sess.cancel_ev)
        for finished in reversed(workers):
            finished.wait()


@torch.no_grad()
def run_session(sess: LiveAVSession, host):
    torch.cuda.set_device(host.dev)
    host.transport.collect_peak_vram(reset=True)
    start = time.perf_counter()
    sess.meta["vae_enc_tiled"] = host.encoder.set_tiling(sess.width, sess.height)
    try:
        with output_stream(sess) as sink:
            meta = begin(host, sess)
            try:
                run_workers(sess, host, sink, meta, start)
                allocs, resvs = host.transport.collect_peak_vram()
                sess.meta.update(peak_vram_alloc_gib=allocs, peak_vram_reserved_gib=resvs)
            finally:
                host.transport.end_session(sess.epoch)
        if not sess.quality and sess.save_mp4_path and sess.recorded_rgb:
            sess.save(sess.save_mp4_path)
    finally:
        sess.request_stop()
        log(f"Session {sess.sid} finished after {sess.chunks_done} chunks")
