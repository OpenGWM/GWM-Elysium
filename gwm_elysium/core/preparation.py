"""Prepare visual references and prompt rows for a causal AV request."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from gwm_elysium.core.ar.causal_conditioning import (
    encode_causal_ar_prompt_with_events,
    validate_h3_causal_codec,
)
from gwm_elysium.core.ar.layout import ReferenceBlock, build_omni_ar_layout
from gwm_elysium.core.ar.native import PreparedOmniInputs
from gwm_elysium.core.ar.temporal_geometry import aligned_latent_frames
from gwm_elysium.core.checkpoint import InferenceConfig
from gwm_elysium.core.encoders import build_references, encode_pixels, encode_prompt, place_text_encoder
from gwm_elysium.core.tasks import TASKS
from gwm_elysium.pipeline.latents import audio_latent_num_frames, ref2va_condition_rows, video_latent_num_frames
from gwm_elysium.pipeline.minimax_h3_packing import build_ref2va_packed_sequence
from gwm_elysium.pipeline.references import MiniMaxH3Reference


@dataclass(frozen=True)
class DocumentGeometry:
    target_shape: tuple[int, int, int, int, int]
    raw_frames: int
    audio_latents: int
    references: list[MiniMaxH3Reference]
    roles: list[str]
    temporal: bool


def document_geometry(batch, config, vae):
    """Use only complete latent chunks from the native 17n + 5 frame window."""
    frames, height, width = batch["bucket"]
    raw_frames = video_latent_num_frames(frames)
    latent_frames = aligned_latent_frames(raw_frames, config.chunk_latent_frames)
    if not latent_frames:
        raise ValueError(f"Video window contains no complete {config.chunk_latent_frames}-latent chunk")
    references, roles = build_references(batch, config)
    temporal = any(ref.kind == "video" for ref in references)
    if temporal:
        validate_h3_causal_codec(vae)
    ratio = vae.spatial_compression_ratio
    shape = (1, len(vae.config.latents_mean), latent_frames, height // ratio, width // ratio)
    audio_latents = audio_latent_num_frames(frames) if TASKS[batch["task_id"]].audio else 0
    return DocumentGeometry(shape, raw_frames, audio_latents, references, roles, temporal)


def prompt_rows(batch, config, geometry, encode, tokenizer):
    events = tuple(batch.get("text_events") or ())
    refs = geometry.references or None
    if not events and not geometry.temporal:
        prompt, tags = encode(batch["text"], references=refs)
        empty = torch.empty(0, dtype=torch.long)
        return prompt, tags, empty, empty

    def tokenize(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    return encode_causal_ar_prompt_with_events(
        encode,
        batch["text"],
        refs,
        num_chunks=geometry.target_shape[2] // config.chunk_latent_frames,
        chunk_latent_frames=config.chunk_latent_frames,
        chunk_presentation=config.qwen_chunk_presentation,
        text_events=events,
        text_event_encoding=config.text_event_encoding,
        tokenize=tokenize,
    )


def encode_references(vae, geometry, device, *, native_precision):
    """Keep image latents intact and trim video latents to the same window as the target."""
    frames, height, width = geometry.target_shape[2:]
    latents = []
    for reference in geometry.references:
        pixels = np.asarray(reference.image)[None] if reference.kind == "image" else reference.frames
        latent = encode_pixels(vae, pixels, device, native_precision=native_precision)
        if reference.kind == "video":
            if latent.shape[2:] != (geometry.raw_frames, height, width):
                raise ValueError("Source or control video does not match the target latent geometry")
            latent = latent[:, :, :frames].contiguous()
        latents.append(latent)
    return latents


def request_generator(seed):
    """Seed the CPU stream shared by reference augmentations and SGF target draws."""
    return torch.Generator().manual_seed((seed * 1_000_003**2) % (2**63 - 1))


@torch.no_grad()
def prepare_omni_inputs(
    transformer,
    vae,
    text_encoder,
    tokenizer,
    processor,
    scheduler,
    batch,
    config: InferenceConfig,
    seed,
    device,
    weight_dtype,
    *,
    resident=False,
):
    """Pack one sample and return its generator for the subsequent denoising draws."""
    task = TASKS[batch["task_id"]]
    patch_size = tuple(transformer.config.patch_size)
    geometry = document_geometry(batch, config, vae)
    shape = geometry.target_shape
    # Keep the checkpoint's per-request seed mapping and draw reference noise first.
    generator = request_generator(seed)

    def encode(text, references, **options):
        return encode_prompt(
            text_encoder,
            tokenizer,
            processor,
            text,
            references=references,
            device=device,
            dtype=weight_dtype,
            **options,
        )

    if not resident:
        place_text_encoder(text_encoder, device, config)
    prompt, tags, chunk_ids, event_ids = prompt_rows(batch, config, geometry, encode, tokenizer)
    if not resident:
        text_encoder.to("cpu")
        torch.cuda.empty_cache()

    offload_vae = bool(geometry.references) and not resident
    if offload_vae:
        vae.to(device)
    conditions = encode_references(vae, geometry, device, native_precision=task.text_events)
    if offload_vae:
        vae.to("cpu")
        torch.cuda.empty_cache()

    base = build_ref2va_packed_sequence(
        tags, geometry.references, conditions, *shape[2:], geometry.audio_latents, patch_size
    )
    ar = build_omni_ar_layout(
        base,
        shape[2],
        config.chunk_latent_frames,
        config.window_chunks,
        task.task_id,
        target_latent_shape=shape[2:],
        patch_size=patch_size,
        reference_blocks=tuple(
            ReferenceBlock(role, tuple(z.shape[2:]), patch_size)
            for role, z in zip(geometry.roles, conditions, strict=True)
        ),
        qwen_chunk_ids=tuple(chunk_ids.tolist()),
        qwen_event_ids=tuple(event_ids.tolist()),
        event_of_chunk=tuple(batch.get("event_of_chunk") or ()),
    )
    if ar.sequence_length > config.max_packed_tokens:
        raise ValueError("Packed sequence exceeds max_packed_tokens")
    if base.num_condition_video_rows > config.max_reference_tokens:
        raise ValueError("Reference prefix exceeds max_reference_tokens")
    if conditions:
        rows = ref2va_condition_rows(scheduler, conditions, patch_size, generator=generator, device=device)
    else:
        rows = torch.empty((0, shape[1] * math.prod(patch_size)), dtype=torch.float32, device=device)
    prepared = PreparedOmniInputs(prompt, rows, ar, shape, patch_size, transformer.config.audio_in_channels, text_t=0.0)
    return prepared, generator
