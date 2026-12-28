"""Decode synchronized video and stereo audio, then publish complete chunks."""

import collections
import queue
import time
from contextlib import nullcontext

import numpy as np
import torch

from gwm_elysium.core.media_io import target_total_audio_samples

from .audio_stream import (
    AUDIO_CHANNELS,
    CHUNK_PIXEL_FRAMES,
    StreamingAudioDecoder,
    audio_chunk_span,
    target_chunk_audio_samples,
)
from .session import LiveAVSession, drain, put


class WindowDecoder:
    """Decode each chunk with lookahead from the next one, padding only at a cut or end."""

    def __init__(self, vae, window_decode=None):
        self.vae = vae
        self.decode = window_decode or vae.decode
        self.span = vae.tokens_chunk_size + vae.token_overlap
        self.reset()

    def reset(self):
        self.pending = None
        self.overlap = None

    def _decode(self, window):
        missing = self.span - window.shape[2]
        if missing:
            window = torch.cat((window, window[:, :, -1:].expand(-1, -1, missing, -1, -1)), dim=2)
        frames = self.decode(window)
        n = self.vae.frame_overlap
        own, next_overlap = frames[:, :, :-n], frames[:, :, -n:]
        if self.overlap is not None:
            own = self.vae.blend(self.overlap, own, n, dim=-3)
        self.overlap = next_overlap.clone()
        return own

    def push(self, chunk):
        previous, self.pending = self.pending, chunk
        if previous is not None:
            return self._decode(torch.cat([previous, chunk[:, :, : self.vae.token_overlap]], dim=2))

    def flush(self):
        previous, self.pending = self.pending, None
        if previous is not None:
            return self._decode(previous)


def mux(sess: LiveAVSession, mux_q: queue.Queue, sink):
    t_prev_done = None
    frames_sent = 0
    for item in drain(mux_q, sess.cancel_ev):
        fr_u8, pcm_out, cmeta, vid_ms, aud_ms, is_flush = item
        # The final 17-frame group may extend beyond the requested clip.
        if sess.output_frames:
            if frames_sent >= sess.output_frames:
                continue
            fr_u8 = fr_u8[: sess.output_frames - frames_sent]
            end = frames_sent + len(fr_u8)
            if pcm_out is not None:
                pcm_out = pcm_out[:, : target_total_audio_samples(end) - target_total_audio_samples(frames_sent)]
            frames_sent = end

        rms_db = -96.0
        if pcm_out is not None and pcm_out.size > 0:
            rms = float(np.sqrt(np.mean(pcm_out.astype(np.float64) ** 2)))
            rms_db = round(20.0 * np.log10(max(rms, 1e-5)), 1)

        mux_ms = sink.push_chunk(fr_u8, stereo_pcm=pcm_out)

        if not sess.quality:
            with sess.record_lock:
                if len(sess.recorded_rgb) < sess.record_max_chunks:
                    sess.recorded_rgb.append(fr_u8)
                    if pcm_out is not None:
                        sess.recorded_pcm.append(pcm_out)
                else:
                    sess.record_truncated = True

        now_end = time.perf_counter()
        period_ms = 0.0 if (t_prev_done is None or is_flush) else (now_end - t_prev_done) * 1000.0
        if not is_flush:
            t_prev_done = now_end

        t_wall = time.time()
        e2e_ms = round((t_wall - cmeta["t_last_in"]) * 1000.0, 1) if "t_last_in" in cmeta else 0.0
        n_chunks_out = max(1, fr_u8.shape[0] // CHUNK_PIXEL_FRAMES)
        stat = {
            "chunk": cmeta.get("global_chunk", sess.chunks_done),
            "steps": cmeta.get("steps", 0),
            "dit_ms": round(cmeta.get("dit_ms", 0.0), 1),
            "qwen_ms": round(cmeta.get("qwen_ms", 0.0), 1),
            "vae_enc_ms": round(cmeta.get("vae_enc_ms", 0.0), 1),
            "vid_dec_ms": round(vid_ms, 1),
            "aud_dec_ms": round(aud_ms, 1),
            "mux_ms": round(mux_ms, 1),
            "period_ms": round(period_ms, 1),
            "dit_period_ms": round(cmeta.get("dit_period_ms", 0.0), 1),
            "e2e_ms": e2e_ms,
            "audio_rms_db": rms_db,
            "is_flush": bool(is_flush),
        }
        sess.chunks_done += n_chunks_out
        sess.chunk_stats.append(stat)
        if len(sess.chunk_stats) > 1000:
            sess.chunk_stats.pop(0)


@torch.no_grad()
def decode(
    sess: LiveAVSession,
    host,
    vid_dec,
    aud_dec: StreamingAudioDecoder,
    dec_q: queue.Queue,
    mux_q: queue.Queue,
    pre_decoded_video: bool = False,
) -> None:
    from gwm_elysium.pipeline.constants import MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD

    torch.cuda.set_device(host.ddev)
    std = torch.tensor(host.vae_config.latents_std, device=host.ddev).view(1, -1, 1, 1, 1)
    mean = torch.tensor(host.vae_config.latents_mean, device=host.ddev).view(1, -1, 1, 1, 1)
    p_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=host.ddev).view(1, 3, 1, 1, 1)
    p_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=host.ddev).view(1, 3, 1, 1, 1)

    # Hold audio until the corresponding frames leave the lookahead window.
    pending_chunks: collections.deque[tuple[dict, np.ndarray | None, float]] = collections.deque()

    def handoff_frames(px_tensor: torch.Tensor, is_tae: bool, vid_ms: float, is_flush: bool = False) -> None:
        # Run pixel denorm, uint8 cast, and pinned D2H strictly on host.dec_stream
        with torch.cuda.device(host.ddev), torch.cuda.stream(host.dec_stream):
            px_local = px_tensor.to(host.ddev) if px_tensor.device != host.ddev else px_tensor
            if not is_tae:
                px_local = (px_local.float() * p_std + p_mean).clamp_(0, 1)
            fr_tchw = px_local[0].permute(1, 0, 2, 3)
            gpu_u8 = (fr_tchw.permute(0, 2, 3, 1) * 255.0).round().to(torch.uint8).contiguous()
            fr_u8 = host._d2h_ring.copy_from_gpu(gpu_u8, host.dec_stream)

        n_chunks_out = max(1, fr_u8.shape[0] // CHUNK_PIXEL_FRAMES)
        pcm_parts = []
        aud_ms_used = 0.0
        matched_cmeta: dict = {"global_chunk": sess.chunks_done}
        for k_out in range(n_chunks_out):
            if pending_chunks:
                cm, p_arr, a_ms = pending_chunks.popleft()
                if k_out == n_chunks_out - 1:
                    matched_cmeta = cm
                if p_arr is not None:
                    pcm_parts.append(p_arr)
                aud_ms_used += a_ms
        pcm_out = np.concatenate(pcm_parts, axis=1) if (sess.audio_enabled and pcm_parts) else None
        put(mux_q, (fr_u8, pcm_out, matched_cmeta, vid_ms, aud_ms_used, is_flush), sess.cancel_ev)

    def finish_window(decoder):
        t_v0 = time.perf_counter()
        gpu_guard = host.gpu_lock if host.local_dit is not None else nullcontext()
        with gpu_guard, host.vae_dec_lock, torch.cuda.device(host.ddev), torch.cuda.stream(host.dec_stream):
            with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                px_tail = decoder.flush()
            if px_tail is not None:
                host.dec_stream.synchronize()
        if px_tail is not None:
            vid_ms = (time.perf_counter() - t_v0) * 1000.0
            handoff_frames(px_tail, False, vid_ms, is_flush=True)
        decoder.reset()

    try:
        for item in drain(dec_q, sess.cancel_ev):
            payload_vid, aud_rows, ready_ev, cmeta = item
            is_flush_item = bool(cmeta.get("is_flush", False))

            if cmeta.get("hard_cut_video") and not pre_decoded_video and isinstance(vid_dec, WindowDecoder):
                finish_window(vid_dec)

            if cmeta.get("passthrough"):
                # Unedited source frames share the same output clock as generated chunks.
                pcm = None
                if sess.audio_enabled:
                    samples = target_chunk_audio_samples(cmeta["global_chunk"])
                    pcm = np.zeros((AUDIO_CHANNELS, samples), dtype=np.float32)
                    if cmeta["hard_cut_video"]:
                        aud_dec.reset()
                put(mux_q, (payload_vid, pcm, cmeta, 0.0, 0.0, False), sess.cancel_ev)
                continue

            # Serialize local GPU access only when DiT shares this device.
            gpu_guard = host.gpu_lock if host.local_dit is not None else nullcontext()
            with gpu_guard:
                if not is_flush_item:
                    t_a0 = time.perf_counter()
                    if sess.audio_enabled:
                        first, last = audio_chunk_span(cmeta["dit_chunk"])
                        if aud_rows is None or len(aud_rows) != 2 * (last - first):
                            raise ValueError(f"Missing stereo rows at chunk {cmeta['global_chunk']}")
                        if cmeta.get("hard_cut_audio"):
                            aud_dec.hard_cut_reset()
                        with torch.cuda.device(host.ddev), torch.cuda.stream(host.audio_stream):
                            if ready_ev is not None:
                                host.audio_stream.wait_event(ready_ev)
                                if aud_rows.device == host.ddev:
                                    aud_rows.record_stream(host.audio_stream)
                            pcm = aud_dec.decode_chunk(aud_rows, chunk_idx=cmeta["global_chunk"])
                            host.audio_stream.synchronize()
                        aud_ms = (time.perf_counter() - t_a0) * 1000.0
                        pending_chunks.append((cmeta, pcm, aud_ms))
                    else:
                        pending_chunks.append((cmeta, None, 0.0))

                if pre_decoded_video:
                    # The session owner has gathered and stitched the tiles.
                    px = payload_vid
                    is_tae = False
                    vid_ms = float(cmeta.get("dist_vid_ms", 0.0))
                    if px is not None and ready_ev is not None:
                        host.dec_stream.wait_event(ready_ev)
                        if px.device == host.ddev:
                            px.record_stream(host.dec_stream)
                else:
                    t_v0 = time.perf_counter()
                    is_tae = getattr(vid_dec, "is_taeh3", False)
                    if cmeta.get("reset_tae") and is_tae and host.taeh3 is not None:
                        from .taehv import StreamingTAEH3Decoder

                        vid_dec = StreamingTAEH3Decoder(host.taeh3, use_cuda_graph=host._taeh3_graph)
                    with host.vae_dec_lock, torch.cuda.device(host.ddev), torch.cuda.stream(host.dec_stream):
                        if ready_ev is not None:
                            host.dec_stream.wait_event(ready_ev)
                            if payload_vid is not None and payload_vid.device == host.ddev:
                                payload_vid.record_stream(host.dec_stream)
                        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                            if is_tae:
                                px = vid_dec.push(payload_vid.to(host.ddev))
                            else:
                                px = vid_dec.push(payload_vid.to(host.ddev).float() * std + mean)
                        if px is not None:
                            host.dec_stream.synchronize()
                    vid_ms = (time.perf_counter() - t_v0) * 1000.0 if px is not None else 0.0

            if px is not None:
                handoff_frames(px, is_tae, vid_ms, is_flush=is_flush_item)

        if not pre_decoded_video and isinstance(vid_dec, WindowDecoder):
            finish_window(vid_dec)
        if pending_chunks and not sess.stop:
            raise RuntimeError("Video decoder ended before all audio was delivered")

    finally:
        put(mux_q, None, sess.cancel_ev)
