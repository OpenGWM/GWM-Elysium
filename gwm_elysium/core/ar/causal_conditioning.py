"""Build Qwen rows and decode video on the same causal chunk clock."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from copy import copy

import torch

from gwm_elysium.pipeline.constants import MINIMAX_H3_FPS

from ..checkpoint import VIDEO_CONDITIONING_VERSION
from .temporal_geometry import (
    H3_LATENT_FRAMES_PER_CODEC_CHUNK,
    H3_PIXEL_FRAMES_PER_CODEC_CHUNK,
    H3_TEMPORAL_COMPRESSION_RATIO,
    chunk_pixel_range,
    h3_pixel_frames_for_latents,
)

__all__ = [
    "VIDEO_CONDITIONING_VERSION",
    "decode_causal_ar_chunks",
    "encode_causal_ar_prompt_with_events",
    "suffix_prompt_tokens",
    "validate_h3_causal_codec",
]


def validate_h3_causal_codec(vae) -> None:
    """The codec encodes 17n + 5 pixels, drops three latents, then AR uses whole chunks."""
    expected = (H3_PIXEL_FRAMES_PER_CODEC_CHUNK, 3, H3_TEMPORAL_COMPRESSION_RATIO, H3_LATENT_FRAMES_PER_CODEC_CHUNK)
    actual = (vae.config.clip_length, vae.config.token_drop, vae.temporal_compression_ratio, vae.tokens_chunk_size)
    if actual != expected:
        raise ValueError(
            f"Expected H3 (clip length, token drop, temporal ratio, tokens per clip) {expected}, got {actual}"
        )


def suffix_prompt_tokens(tokenize, prompt, suffix):
    """Keep the released token stream when possible, splitting only across a BPE merge."""
    base, combined = list(tokenize(prompt)), list(tokenize(prompt + suffix))
    if len(combined) <= len(base) or combined[: len(base)] != base:
        combined = base + list(tokenize(suffix))
    if len(combined) == len(base):
        raise ValueError("A suffix event must add at least one Qwen token")
    return combined, len(base)


def encode_text_event(encode_text, prompt, references, global_rows, index, text, *, encoding, tokenize):
    """Encode each event independently so no event sees a future instruction."""
    event = f"## Event {index + 1}\n{text.strip()}"
    if encoding == "standalone":
        embeddings, tags = encode_text(event, None)
    else:
        suffix = "\n\n" + event
        embeddings, tags = encode_text(prompt, references, prompt_suffix=suffix)
        tokens, prefix = suffix_prompt_tokens(tokenize, prompt, suffix)
        if embeddings.shape[1] - global_rows != len(tokens) - prefix:
            raise ValueError("Qwen returned a different number of event rows than the tokenizer")
        embeddings, tags = embeddings[:, global_rows:], tags[global_rows:]
    return embeddings, torch.as_tensor(tags, dtype=torch.long, device="cpu")


def _chunk_references(references, start, stop, video_only):
    """Slice only the current interval and preserve the original reference order."""
    for ref in references:
        if ref.kind == "video":
            clip = copy(ref)
            clip.frames = ref.frames[start:stop]
            yield clip
        elif not video_only:
            yield ref


def encode_causal_ar_prompt_with_events(
    encode: Callable,
    prompt: str,
    references: Sequence | None,
    *,
    num_chunks: int,
    chunk_latent_frames: int,
    chunk_presentation: str,
    text_events: Sequence[str],
    text_event_encoding: str,
    tokenize: Callable,
):
    """Pack global rows, isolated video intervals and the independent event suffixes.

    Global rows use -1 for both IDs. Chunk rows can only read their own video
    interval. With timed prompts, keep all text out of these intervals.
    """
    refs = references or ()
    images = [ref for ref in refs if ref.kind == "image"]
    videos = [ref for ref in refs if ref.kind == "video"]
    video_only = chunk_presentation == "video_only"
    if videos and text_events and not video_only:
        raise ValueError("Timed prompts with video references require video_only conditioning")
    required = h3_pixel_frames_for_latents(num_chunks * chunk_latent_frames)
    if any(ref.fps != MINIMAX_H3_FPS or len(ref.frames) < required for ref in videos):
        raise ValueError(f"Expected at least {required} reference frames at {MINIMAX_H3_FPS} fps")

    encoded, tags, chunk_ids, event_ids = [], [], [], []

    def append(features, tokens, *, chunk=-1, event=-1):
        encoded.append(features)
        tags.append(tokens)
        chunk_ids.append(torch.full_like(tokens, chunk))
        event_ids.append(torch.full_like(tokens, event))

    append(*encode(prompt, images or None))
    for chunk in range(num_chunks if videos else 0):
        start, stop = chunk_pixel_range(chunk, chunk_latent_frames)
        block = encode(
            prompt,
            list(_chunk_references(refs, start, stop, video_only)),
            video_timestamp_offset=start / MINIMAX_H3_FPS,
            allow_short_video=chunk_latent_frames != H3_LATENT_FRAMES_PER_CODEC_CHUNK,
            include_prompt=not video_only,
        )
        append(*block, chunk=chunk)

    for index, text in enumerate(text_events):
        event = encode_text_event(
            encode,
            prompt,
            images or None,
            encoded[0].shape[1],
            index,
            text,
            encoding=text_event_encoding,
            tokenize=tokenize,
        )
        append(*event, event=index)

    return torch.cat(encoded, dim=1), torch.cat(tags), torch.cat(chunk_ids), torch.cat(event_ids)


@torch.no_grad()
def decode_causal_ar_chunks(
    vae,
    latents: torch.Tensor,
    *,
    chunk_latent_frames: int = H3_LATENT_FRAMES_PER_CODEC_CHUNK,
) -> Iterator[torch.Tensor]:
    """Yield each decoded chunk once so long videos need no full RGB buffer."""
    frames = latents.shape[2]
    validate_h3_causal_codec(vae)
    if not frames or frames % chunk_latent_frames:
        raise ValueError(f"Expected complete AR chunks of {chunk_latent_frames} latent frames")
    for chunk in range(frames // chunk_latent_frames):
        yield decode_causal_ar_chunk(vae, latents, chunk, chunk_latent_frames)


@torch.no_grad()
def decode_causal_ar_chunk(vae, latents: torch.Tensor, chunk: int, chunk_latent_frames: int) -> torch.Tensor:
    """Pixels of AR chunk ``chunk`` from the latent prefix that ends with it (``latents`` may run longer)."""
    chunk_start = chunk * chunk_latent_frames
    stop = chunk_start + chunk_latent_frames
    start = max(0, chunk_start // H3_LATENT_FRAMES_PER_CODEC_CHUNK - 1) * H3_LATENT_FRAMES_PER_CODEC_CHUNK
    native_prefix = latents[:, :, start:stop]
    # Native _decode has no complete decoder group for lengths 1/2.
    # Repeat only the last *available* latent, using the same end-pad
    # convention as H3, and crop to the requested prefix afterwards.
    if native_prefix.shape[2] < 3:
        native_prefix = torch.cat(
            [
                native_prefix,
                native_prefix[:, :, -1:].repeat(1, 1, 5 - native_prefix.shape[2], 1, 1),
            ],
            dim=2,
        )
    pixels = vae.decode(native_prefix)
    expected_frames = h3_pixel_frames_for_latents(native_prefix.shape[2])
    if pixels.ndim != 5 or pixels.shape[2] != expected_frames:
        raise ValueError("Native H3 decoder violated the causal latent/pixel prefix geometry")
    pixel_start, pixel_stop = chunk_pixel_range(chunk, chunk_latent_frames)
    offset = h3_pixel_frames_for_latents(start)
    return pixels[:, :, pixel_start - offset : pixel_stop - offset].contiguous()
