"""Sample-aligned live audio decoding and a bounded fMP4 stream for the browser."""

from __future__ import annotations

import threading

import av
import numpy as np
import torch

from gwm_elysium.core.ar.temporal_geometry import H3_PIXEL_FRAMES_PER_CODEC_CHUNK as CHUNK_PIXEL_FRAMES
from gwm_elysium.core.media_io import AUDIO_SAMPLE_RATE, VIDEO_FPS, target_total_audio_samples

from .fragments import FragmentBuffer
from .recording import AVTracks

AUDIO_CHANNELS = 2
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_SAMPLES_PER_LATENT = AUDIO_SAMPLE_RATE // AUDIO_LATENTS_PER_SECOND


def audio_chunk_span(chunk_idx: int) -> tuple[int, int]:
    """Round each 17-frame boundary up to the next 40 Hz tick."""
    ticks = CHUNK_PIXEL_FRAMES * AUDIO_LATENTS_PER_SECOND
    start = chunk_idx * ticks
    return (start + VIDEO_FPS - 1) // VIDEO_FPS, (start + ticks + VIDEO_FPS - 1) // VIDEO_FPS


def target_chunk_audio_samples(global_chunk_idx: int) -> int:
    """Difference of rounded output timestamps, independent of local KV resets."""
    start = global_chunk_idx * CHUNK_PIXEL_FRAMES
    return target_total_audio_samples(start + CHUNK_PIXEL_FRAMES) - target_total_audio_samples(start)


class StreamingAudioDecoder:
    """Keep the VAE left context and carry surplus PCM to the next video chunk.

    The 29/28/28 latent cycle produces 23200/22400/22400 samples. Consuming
    22667/22666/22667 keeps the cumulative output aligned to 17-frame groups.
    """

    def __init__(
        self,
        audio_vae,
        device: torch.device | str,
        left_ctx_latents: int = 8,
        crossfade_samples: int = 320,
        *,
        strict: bool = False,
    ):
        self.strict = strict
        self.vae = audio_vae
        self.device = torch.device(device)
        self.left_ctx = int(left_ctx_latents)
        self.xfade = int(crossfade_samples)
        self.mean = torch.tensor(audio_vae.config.latents_mean, device=self.device, dtype=torch.float32).view(1, -1, 1)
        self.std = torch.tensor(audio_vae.config.latents_std, device=self.device, dtype=torch.float32).view(1, -1, 1)
        self.reset()

    def reset(self) -> None:
        """Full reset between sessions."""
        self._prev_latents = None
        self._pcm_fifo = np.zeros((AUDIO_CHANNELS, 0), dtype=np.float32)
        self._hard_cut_tail = None

    def hard_cut_reset(self) -> None:
        """Reset decoder state on an abrupt mid-cycle cut while saving a short crossfade tail."""
        tail = self._pcm_fifo[:, : self.xfade]
        self.reset()
        if tail.shape[1]:
            self._hard_cut_tail = tail.copy()

    @property
    def fifo_samples(self) -> int:
        return int(self._pcm_fifo.shape[1])

    @torch.no_grad()
    def decode_chunk(self, audio_rows: torch.Tensor, chunk_idx: int) -> np.ndarray:
        """Decode one chunk's (2*nA, 32) audio rows -> float32 (2, N_samples) in [-1, 1]."""
        rows = audio_rows.to(device=self.device, dtype=torch.float32)
        cur_lat = rows.unflatten(0, (AUDIO_CHANNELS, -1)).transpose(1, 2).contiguous()
        if self._prev_latents is not None and self.left_ctx > 0:
            n_ctx = int(self._prev_latents.shape[2])
            inp = torch.cat([self._prev_latents, cur_lat], dim=2)
        else:
            n_ctx = 0
            inp = cur_lat

        if self.left_ctx > 0:
            self._prev_latents = inp[:, :, -self.left_ctx :].detach().clone()

        wav_t = self.vae.decode(inp * self.std + self.mean)[:, 0]
        start_samp = n_ctx * AUDIO_SAMPLES_PER_LATENT
        new_pcm = wav_t[:, start_samp:].cpu().numpy().astype(np.float32, copy=False)

        # Use a raised cosine only on the first chunk after a hard cut.
        if self._hard_cut_tail is not None:
            count = min(self._hard_cut_tail.shape[1], new_pcm.shape[1])
            if count > 1:
                fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, count, dtype=np.float32)))
                new_pcm = new_pcm.copy()
                new_pcm[:, :count] = self._hard_cut_tail[:, :count] * (1 - fade) + new_pcm[:, :count] * fade
            self._hard_cut_tail = None

        self._pcm_fifo = np.concatenate([self._pcm_fifo, new_pcm], axis=1)
        want = target_chunk_audio_samples(chunk_idx)
        if self._pcm_fifo.shape[1] >= want:
            pcm = self._pcm_fifo[:, :want].copy()
            self._pcm_fifo = self._pcm_fifo[:, want:]
        elif self.strict:
            raise ValueError(f"Audio decoder returned {self.fifo_samples} of {want} samples for chunk {chunk_idx}")
        else:
            # Maintain the output clock even if the audio decoder returns a short packet.
            short = want - self._pcm_fifo.shape[1]
            pcm = np.pad(self._pcm_fifo, ((0, 0), (0, short)), mode="constant")
            self._pcm_fifo = np.zeros((AUDIO_CHANNELS, 0), dtype=np.float32)

        return np.clip(pcm, -1.0, 1.0).astype(np.float32, copy=False)


def avc_codec(extradata: bytes | None) -> str:
    """Read H.264 profile, constraints and level from avcC or the Annex B SPS."""
    if extradata and len(extradata) >= 4:
        if extradata[0] == 1:
            return f"avc1.{extradata[1:4].hex().upper()}"
        for nal in extradata.split(b"\x00\x00\x01"):
            if len(nal) >= 4 and nal[0] & 0x1F == 7:
                return f"avc1.{nal[1:4].hex().upper()}"
    return "avc1.42C01F"


class AVFmp4Sink(FragmentBuffer):
    """Serialize H.264/AAC encoding independently of the fragment readers."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = VIDEO_FPS,
        crf: int = 21,
        gop: int = CHUNK_PIXEL_FRAMES,
        with_audio: bool = True,
        audio_sr: int = AUDIO_SAMPLE_RATE,
        max_ring_bytes: int = 32 * 1024 * 1024,
        max_read_bytes: int = 4 * 1024 * 1024,
    ):
        super().__init__(max_ring_bytes, max_read_bytes)
        self.encode_lock = threading.Lock()
        self.mime: str | None = None
        self.container = av.open(
            self,
            mode="w",
            format="mp4",
            options={
                "movflags": "frag_keyframe+empty_moov+default_base_moof+delay_moov",
                "frag_duration": "100000",
                "flush_packets": "1",
            },
        )
        options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "crf": str(crf),
            "g": str(gop),
            "keyint_min": str(gop),
            "bf": "0",
            "sc_threshold": "0",
            "x264-params": "bframes=0:rc-lookahead=0:sync-lookahead=0",
        }
        self.tracks = AVTracks(self.container, width, height, fps, audio_sr, options, 128000 if with_audio else None)

    def wait_mime(self, timeout: float = 15.0) -> str | None:
        with self.cond:
            self.cond.wait_for(lambda: self.mime is not None or self.closed, timeout)
            return self.mime

    def push_chunk(self, rgb_frames: np.ndarray, stereo_pcm: np.ndarray | None = None) -> float:
        """Mux one group of frames, reporting elapsed milliseconds."""
        with self.encode_lock:
            if self.closed:
                return 0.0
            tracks = self.tracks
            if tracks.audio is not None and stereo_pcm is None:
                end = target_total_audio_samples(tracks.frames + len(rgb_frames), tracks.fps, tracks.sr)
                stereo_pcm = np.zeros((2, end - tracks.samples), dtype=np.float32)
            elapsed = tracks.push_chunk(rgb_frames, stereo_pcm)
            if self.mime is None:
                avc = avc_codec(tracks.video.codec_context.extradata)
                codecs = f"{avc}, mp4a.40.2" if tracks.audio is not None else avc
                with self.cond:
                    self.mime = f'video/mp4; codecs="{codecs}"'
                    self.cond.notify_all()
            return elapsed

    def close(self) -> None:
        with self.encode_lock:
            if self.closed:
                return
            try:
                with self.container:
                    self.tracks.flush()
            finally:
                # PyAV writes back into this sink. Break the cycle so codec threads exit with the clip.
                del self.tracks, self.container
                with self.cond:
                    self.closed = True
                    self.cond.notify_all()
