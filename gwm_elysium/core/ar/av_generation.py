"""Restore native channel order and decode the generated stereo soundtrack."""

import torch

from gwm_elysium.core.media_io import target_total_audio_samples
from gwm_elysium.pipeline.latents import unpack_audio_tokens


def native_soundtrack(layout, rows):
    """Reorder the covered latents from AR chunk order into two native channel blocks."""
    covered = layout.audio_chunk_bounds[-1]
    native = layout.audio_rows.to(rows.device)
    channel, latent = native // layout.audio_latents, native % layout.audio_latents
    output = rows.new_zeros((2 * covered, rows.shape[-1]))
    output[channel * covered + latent] = rows
    return output


@torch.no_grad()
def decode_ar_soundtrack(audio_vae, layout, rows, pixel_frames, device, *, resident=False):
    """Decode the covered audio latents and trim to the generated video duration."""
    latents = unpack_audio_tokens(native_soundtrack(layout, rows.float()), layout.audio_chunk_bounds[-1])
    std = latents.new_tensor(audio_vae.config.latents_std).view(1, -1, 1)
    mean = latents.new_tensor(audio_vae.config.latents_mean).view(1, -1, 1)
    if not resident:
        audio_vae.to(device)
    try:
        waveform = audio_vae.decode(latents * std + mean)[:, 0]
    finally:
        if not resident:
            audio_vae.to("cpu")
    count = target_total_audio_samples(pixel_frames, sr=audio_vae.config.sampling_rate)
    return waveform[:, :count]
