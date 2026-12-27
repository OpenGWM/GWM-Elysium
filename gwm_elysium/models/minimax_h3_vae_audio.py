# Modified from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py
# Copyright 2025 The MiniMax authors and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MiniMax-H3 waveform decoder. Each stereo channel is one item in the batch."""

import math

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import get_parameter_dtype
from diffusers.utils.accelerate_utils import apply_forward_hook
from torch import nn

from .audio_layers import (
    EncoderWeights,
    MiniMaxH3AudioBigVGANDecoder,
    ProjectionWeights,
)
from .minimax_h3_conversion import H3Model

_FP32_MODULES = ["encoder", "decoder", "pre_block", "dec_in_proj", "mean_proj", "logs_proj"]


class AutoencoderKLMiniMaxH3Audio(H3Model, ConfigMixin):
    """Decode denormalized latents at 32 kHz with the checkpoint's FP32 BigVGAN."""

    # Weight-normalized convolutions and Snake activations lose amplitude in BF16.
    _keep_in_fp32_modules = _FP32_MODULES

    @register_to_config
    def __init__(
        self,
        encoder_dim: int = 64,
        encoder_rates: tuple[int, ...] = (2, 4, 4, 5, 5),
        latent_dim: int = 2048,
        latent_channels: int = 32,
        num_attention_heads: int = 8,
        decoder_dim: int = 1024,
        decoder_rates: tuple[int, ...] = (5, 5, 2, 2, 2, 2, 2),
        decoder_kernel_sizes: tuple[int, ...] = (9, 9, 4, 4, 4, 4, 4),
        resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11),
        resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        sampling_rate: int = 32000,
        latents_mean: list[float] | None = None,
        latents_std: list[float] | None = None,
    ):
        super().__init__()

        self.hop_length = math.prod(decoder_rates)
        # Keep the full checkpoint layout until all weight names and shapes are validated.
        self.encoder = EncoderWeights(encoder_dim, encoder_rates, latent_dim)
        self.pre_block = ProjectionWeights(latent_dim, latent_channels)
        self.mean_proj = nn.Conv1d(latent_channels, latent_channels, 1)
        self.logs_proj = nn.Conv1d(latent_channels, latent_channels, 1)

        self.dec_in_proj = nn.Conv1d(latent_channels, latent_dim, 1)
        self.decoder = MiniMaxH3AudioBigVGANDecoder(
            in_channels=latent_dim,
            upsample_initial_channel=decoder_dim,
            upsample_rates=decoder_rates,
            upsample_kernel_sizes=decoder_kernel_sizes,
            resblock_kernel_sizes=resblock_kernel_sizes,
            resblock_dilation_sizes=resblock_dilation_sizes,
        )

    @classmethod
    def from_pretrained_original(cls, checkpoint_path, torch_dtype=None, device=None):
        """Load the original audio metadata and waveform model in float32."""
        from .minimax_h3_conversion import (
            assign_original_tensors,
            get_audio_vae_config,
            load_original_audio_vae_state_dict,
        )

        with torch.device("meta"):
            model = cls(**get_audio_vae_config(checkpoint_path))
        assign_original_tensors(model, load_original_audio_vae_state_dict(checkpoint_path).items())
        if device is not None:
            model.to(device)
        return model.eval()

    @apply_forward_hook
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Map [batch, channels, frames] to [batch, 1, frames × hop_length]."""
        decoder_dtype = get_parameter_dtype(self.decoder)
        with torch.autocast(device_type=latents.device.type, enabled=False):
            decoded = self.decoder(self.dec_in_proj(latents.to(decoder_dtype)))
        return decoded.float()
