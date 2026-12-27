"""Qwen prompt presentations and VAE reference encoding."""

import inspect

import numpy as np
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image

from gwm_elysium.core.ar.causal_conditioning import suffix_prompt_tokens
from gwm_elysium.core.media_io import AUDIO_SAMPLE_RATE
from gwm_elysium.core.presentation import (
    build_ref2va_presentation,
    gather_ref2va_vision_features,
    mm_token_type_ids,
)
from gwm_elysium.core.qwen_features import offload_scope, place_feature_only_qwen, selected_qwen_feature
from gwm_elysium.core.tasks import TASKS
from gwm_elysium.models.minimax_h3_vae_audio import AutoencoderKLMiniMaxH3Audio
from gwm_elysium.pipeline.constants import (
    MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    MINIMAX_H3_TEXT_TAG,
)
from gwm_elysium.pipeline.references import (
    MiniMaxH3ImageReference,
    MiniMaxH3VideoReference,
    check_ref2va_references,
    normalize_reference_image,
)


def _prepare_prompt_inputs(
    text_encoder,
    tokenizer,
    processor,
    prompt,
    references=None,
    device=None,
    video_timestamp_offset=0.0,
    allow_short_video=False,
    include_prompt=True,
    *,
    prompt_suffix=None,
):
    if include_prompt and not prompt.strip():
        raise ValueError("A prompt is required when encoding text")

    def tokenize(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    vision_inputs = {}
    if references:
        vision_inputs, image_token_counts, video_block_token_counts, video_block_timestamps = (
            gather_ref2va_vision_features(processor, references, allow_short_video=allow_short_video)
        )
        if video_timestamp_offset:
            video_block_timestamps = [
                [timestamp + video_timestamp_offset for timestamp in block] for block in video_block_timestamps
            ]
        token_ids, token_tags = build_ref2va_presentation(
            tokenizer,
            references,
            image_token_counts,
            video_block_token_counts,
            video_block_timestamps,
            prompt,
            include_prompt=include_prompt and prompt_suffix is None,
        )
    else:
        token_ids = tokenize(prompt) if prompt_suffix is None else []
        token_tags = [MINIMAX_H3_TEXT_TAG] * len(token_ids)
    if prompt_suffix is not None:
        ids, _ = suffix_prompt_tokens(tokenize, prompt, prompt_suffix)
        token_ids.extend(ids)
        token_tags.extend([MINIMAX_H3_TEXT_TAG] * len(ids))

    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    encoder_kwargs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    for values, grid in (("pixel_values", "image_grid_thw"), ("pixel_values_videos", "video_grid_thw")):
        if values in vision_inputs:
            encoder_kwargs[values] = vision_inputs[values].to(device, text_encoder.dtype)
            encoder_kwargs[grid] = vision_inputs[grid].to(device)
    if "mm_token_type_ids" in inspect.signature(text_encoder.model.forward).parameters:
        encoder_kwargs["mm_token_type_ids"] = torch.tensor(
            [mm_token_type_ids(tokenizer, token_ids)], dtype=torch.long, device=device
        )
    return encoder_kwargs, token_tags


def encode_prompt(
    text_encoder,
    tokenizer,
    processor,
    prompt,
    references=None,
    device=None,
    dtype=None,
    video_timestamp_offset=0.0,
    allow_short_video=False,
    include_prompt=True,
    *,
    prompt_suffix=None,
):
    """Encode the unchanged Ref2VA presentation at Qwen hidden_states[50]."""
    inputs, tags = _prepare_prompt_inputs(
        text_encoder,
        tokenizer,
        processor,
        prompt,
        references,
        device,
        video_timestamp_offset,
        allow_short_video,
        include_prompt,
        prompt_suffix=prompt_suffix,
    )
    with offload_scope(text_encoder):
        features = selected_qwen_feature(text_encoder, inputs)
    return features.to(device=device, dtype=dtype), torch.tensor(tags, dtype=torch.long)


def build_references(batch, config):
    """Bind each visual input to its role once, in the order used for packing."""
    references = []
    roles = []
    for key, role in (("source_video_pixels", "source_video"), ("control_pixel_values", "control_video")):
        frames = batch[key]
        if frames is None:
            continue
        if tuple(frames.shape[:3]) != tuple(batch["bucket"]):
            raise ValueError(f"{key} must match the target time window and canvas")
        references.append(MiniMaxH3VideoReference(frames=frames))
        roles.append(role)

    task = TASKS[batch["task_id"]]
    keep_anchor = task.first_frame and config.first_frame_reference_geometry == "target"
    for key, role in (("src_pixel_values", "source_image"), ("ref_pixel_values", "reference_image")):
        for pixels in batch[key]:
            image = Image.fromarray(pixels)
            if role == "source_image" and keep_anchor:
                if tuple(pixels.shape[:2]) != tuple(batch["bucket"][1:]):
                    raise ValueError("First-frame reference must share the target canvas")
            else:
                image = normalize_reference_image(image, config.ref_image_short_edge, config.ref_image_max_pixels)
            references.append(MiniMaxH3ImageReference(image=image))
            roles.append(role)

    check_ref2va_references(references)
    return references, roles


def place_vae_encoder(vae, device):
    """Keep only encoding weights resident during grouped reference encoding."""
    vae.to("cpu")
    vae.encoder.to(device)
    vae.quant_conv.to(device)


def place_text_encoder(text_encoder, device, config):
    if config.qwen_feature_only:
        place_feature_only_qwen(text_encoder, device)
    else:
        text_encoder.to(device)


@torch.no_grad()
def encode_moments(vae, pixels, device, *, native_precision=False):
    r"""VAE posterior moments of uint8 `(F, H, W, C)` frames (what `latents_from_moments` samples)."""
    # `np.asarray(PIL.Image)` is read-only; `from_numpy` warns on that, so require a writable contiguous array
    # (a copy only when the input is not already one).
    pixels = np.require(pixels, requirements=["C", "W"])
    # Copy uint8 to the device before the float conversion: the same values and strides, without converting
    # ~0.5 G pixels on one CPU thread while the GPU idles.
    x = torch.from_numpy(pixels).to(device).permute(3, 0, 1, 2)[None].float() / 255.0
    mean = x.new_tensor(MINIMAX_H3_PIXEL_MEAN).view(1, 3, 1, 1, 1)
    std = x.new_tensor(MINIMAX_H3_PIXEL_STD).view(1, 3, 1, 1, 1)
    # Timed edits use the encoder dtype. Other requests expect FP16.
    half = not native_precision or next(vae.encoder.parameters()).dtype == torch.float16
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda" and half):
        return vae.encode_moments((x - mean) / std)


@torch.no_grad()
def latents_from_moments(moments, vae_config):
    """Sample references with the checkpoint's fixed seed and FP16 rounding."""
    device = moments.device
    generator = torch.Generator(device=device).manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        posterior = DiagonalGaussianDistribution(moments)
        latents = posterior.sample(generator=generator).half().float()
    latents_mean = latents.new_tensor(vae_config.latents_mean).view(1, -1, 1, 1, 1)
    latents_std = latents.new_tensor(vae_config.latents_std).view(1, -1, 1, 1, 1)
    return (latents - latents_mean) / latents_std


def encode_pixels(vae, pixels, device, *, native_precision=False):
    """Encode reference frames from uint8 FHWC to normalized 1CFHW latents."""
    moments = encode_moments(vae, pixels, device, native_precision=native_precision)
    latents = latents_from_moments(moments, vae.config)
    if pixels.shape[0] == 1 and latents.shape[2] != 1:
        raise ValueError(f"The image codec produced {latents.shape[2]} latent frames for one input frame.")
    return latents


def load_frozen_audio_vae(root):
    """Load the full audio checkpoint on CPU and keep only the waveform decoder."""
    vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(root, subfolder="audio_vae", low_cpu_mem_usage=True)
    if vae.config.sampling_rate != AUDIO_SAMPLE_RATE:
        raise ValueError(f"The audio VAE runs at {vae.config.sampling_rate} Hz, expected {AUDIO_SAMPLE_RATE} Hz")
    del vae.encoder, vae.pre_block, vae.mean_proj, vae.logs_proj
    return vae.eval().requires_grad_(False)
