# Modified from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py
# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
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

"""MiniMax-H3 video codec with temporal chunking and optional spatial tiling."""

import math

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.utils.accelerate_utils import apply_forward_hook
from torch import nn

from .minimax_h3_conversion import H3Model
from .video_decoder import MiniMaxH3VideoViTDecoder3d
from .video_encoder import MiniMaxH3VideoEncoder3d

_FP32_MODULES = ["encoder", "decoder", "quant_conv", "post_quant_conv"]


class AutoencoderKLMiniMaxH3(H3Model, ConfigMixin):
    """MiniMax-H3 codec for ImageNet-normalized RGB and per-channel video latents.

    The encoder maps 17n + 5 pixel frames to 5n + 2 latents. Spatial tiling and
    overlap weights are part of the released model's output convention.
    """

    # FP16 autocast runs over the original FP32 parameters.
    _keep_in_fp32_modules = _FP32_MODULES

    @register_to_config
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        latent_channels: int = 24,
        block_out_channels: tuple[int, ...] = (128, 256, 256, 512, 512, 1024),
        layers_per_block: int = 2,
        spatial_downsample_factors: tuple[int, ...] = (2, 2, 2, 2, 1, 1),
        temporal_downsample_factors: tuple[int, ...] = (1, 2, 2, 1, 1, 1),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
        decoder_num_layers: int = 36,
        decoder_num_attention_heads: int = 32,
        decoder_attention_head_dim: int = 64,
        decoder_num_register_tokens: int = 4,
        decoder_ffn_mult: int = 4,
        decoder_rope_theta: float = 100.0,
        decoder_rope_dim_ratio: float = 0.75,
        decoder_norm_eps: float = 1e-5,
        clip_length: int = 17,
        token_drop: int = 3,
        latents_mean: tuple[float, ...] = (0.0,) * 24,
        latents_std: tuple[float, ...] = (1.0,) * 24,
    ) -> None:
        super().__init__()

        self.spatial_compression_ratio = math.prod(spatial_downsample_factors)
        self.temporal_compression_ratio = math.prod(temporal_downsample_factors)

        self.encoder = MiniMaxH3VideoEncoder3d(
            in_channels=in_channels,
            out_channels=2 * latent_channels,
            block_out_channels=block_out_channels,
            layers_per_block=layers_per_block,
            spatial_downsample_factors=spatial_downsample_factors,
            temporal_downsample_factors=temporal_downsample_factors,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.quant_conv = nn.Conv3d(2 * latent_channels, 2 * latent_channels, kernel_size=1)
        self.post_quant_conv = nn.Conv3d(latent_channels, latent_channels, kernel_size=1)
        self.decoder = MiniMaxH3VideoViTDecoder3d(
            in_channels=latent_channels,
            out_channels=out_channels,
            patch_size=self.spatial_compression_ratio,
            patch_size_t=self.temporal_compression_ratio,
            num_layers=decoder_num_layers,
            num_attention_heads=decoder_num_attention_heads,
            attention_head_dim=decoder_attention_head_dim,
            num_register_tokens=decoder_num_register_tokens,
            ffn_mult=decoder_ffn_mult,
            rope_theta=decoder_rope_theta,
            rope_dim_ratio=decoder_rope_dim_ratio,
            norm_eps=decoder_norm_eps,
        )

        # Derived temporal-chunking geometry. `clip_length` pixel frames are encoded at a time; because
        # `clip_length` is not a multiple of `temporal_compression_ratio`, the decoder has to re-derive the
        # implicit leading pad (`frame_pre_padding`) and the overlap that `token_drop` leaves behind.
        self.frame_pre_padding = (-clip_length) % self.temporal_compression_ratio
        self.tokens_chunk_size = math.ceil(clip_length / self.temporal_compression_ratio)
        self.token_overlap = (-token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(self.token_overlap * self.temporal_compression_ratio - self.frame_pre_padding, 0)

        self.use_tiling = True
        self.batch_decode = False

    @classmethod
    def from_pretrained_original(cls, checkpoint_path, torch_dtype=None, device=None):
        """Stream original video weights into a float32 model, including latent statistics."""
        from .minimax_h3_conversion import (
            MINIMAX_H3_VIDEO_VAE_CONFIG,
            assign_original_tensors,
            iter_original_video_vae_tensors,
            read_original_video_vae_wrapper_config,
        )

        wrapper_config = read_original_video_vae_wrapper_config(checkpoint_path)
        with torch.device("meta"):
            model = cls(
                **MINIMAX_H3_VIDEO_VAE_CONFIG,
                latents_mean=tuple(wrapper_config["latents_mean"]),
                latents_std=tuple(wrapper_config["latents_std"]),
            )
        # The decoder's rotary frequencies are a float32 constant of the config rather than a checkpoint weight, and
        # the meta build left the buffer as a meta tensor: recompute it on the CPU.
        model.decoder.rope.inv_freq = model.decoder.rope._compute_inv_freq()
        assign_original_tensors(model, iter_original_video_vae_tensors(checkpoint_path))
        if device is not None:
            model.to(device)
        return model.eval()

    def tile_axis(self, length: int, tile_size: int = 256, min_overlap: int = 64):
        """Distribute surplus overlap in whole latent strides."""
        if tile_size >= length:
            return [0], length, []

        if not 0 <= min_overlap < tile_size:
            raise ValueError("Tile overlap must be nonnegative and smaller than the tile")
        num_tiles = math.ceil((length - min_overlap) / (tile_size - min_overlap))

        overlaps = [min_overlap] * (num_tiles - 1)
        remaining = tile_size * num_tiles - sum(overlaps) - length
        for i in range(remaining // self.spatial_compression_ratio):
            overlaps[i % (num_tiles - 1)] += self.spatial_compression_ratio

        tile_start_indices = [0]
        for i in range(num_tiles - 1):
            tile_start_indices.append(tile_start_indices[-1] + tile_size - overlaps[i])
        return tile_start_indices, tile_size, overlaps

    def blend(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        if not blend_extent:
            return b
        positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a = (1 - positions / blend_extent).view(shape)
        weight_b = (positions / blend_extent).view(shape)

        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)
        blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b

        if blend_extent == b.shape[dim]:
            return blended
        slice_rest = [slice(None)] * b.ndim
        slice_rest[dim] = slice(blend_extent, None)
        return torch.cat([blended, b[tuple(slice_rest)]], dim=dim)

    def tiles(self, values, scale):
        """Slice in row-major order using the same pixel grid for encoding and decoding."""
        ys, height, y_overlaps = self.tile_axis(values.shape[-2] * scale)
        xs, width, x_overlaps = self.tile_axis(values.shape[-1] * scale)
        parts = [
            values[..., y // scale : (y + height) // scale, x // scale : (x + width) // scale] for y in ys for x in xs
        ]
        return parts, y_overlaps, x_overlaps

    def stitch_tiles(self, tiles, height_overlaps, width_overlaps):
        columns = len(width_overlaps) + 1
        tiles = [tiles[i : i + columns] for i in range(0, len(tiles), columns)]
        result_rows = []
        for i, row in enumerate(tiles):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend(tiles[i - 1][j], tile, height_overlaps[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(row[j - 1], tile, width_overlaps[j - 1], dim=-1)
                if i < len(tiles) - 1 and height_overlaps[i]:
                    tile = tile[..., : -height_overlaps[i], :]
                if j < len(row) - 1 and width_overlaps[j]:
                    tile = tile[..., :, : -width_overlaps[j]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    @apply_forward_hook
    def encode_clip(self, x: torch.Tensor) -> torch.Tensor:
        """Encode one clip or keyframe. Convert pixel overlaps to latent units."""
        if not self.use_tiling:
            return self.quant_conv(self.encoder(x))
        tiles, ys, xs = self.tiles(x, 1)
        moments = [self.quant_conv(self.encoder(tile)) for tile in tiles]
        ratio = self.spatial_compression_ratio
        return self.stitch_tiles(moments, [y // ratio for y in ys], [x // ratio for x in xs])

    def decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        """The live decoder can process all equal-sized tiles in a single batch."""
        tiles, ys, xs = self.tiles(z, self.spatial_compression_ratio)
        if self.batch_decode:
            pixels = self.decoder(self.post_quant_conv(torch.cat(tiles))).split(z.shape[0])
        else:
            pixels = [self.decoder(self.post_quant_conv(tile)) for tile in tiles]
        return self.stitch_tiles(pixels, ys, xs)

    @apply_forward_hook
    def encode_moments(self, x: torch.Tensor) -> torch.Tensor:
        """Return posterior parameters. A single keyframe uses the spatial encoder alone."""
        clip_length = self.config["clip_length"]
        num_frames = x.shape[2]
        if num_frames == 1:
            return self.encode_clip(x)
        if num_frames % clip_length != 0:
            pad_frames = x[:, :, -1:].repeat(1, 1, (-num_frames) % clip_length, 1, 1)
            x = torch.cat([x, pad_frames], dim=2)

        moments = torch.cat(
            [
                self.encode_clip(x[:, :, i * clip_length : (i + 1) * clip_length])
                for i in range(x.shape[2] // clip_length)
            ],
            dim=2,
        )
        if self.config["token_drop"] > 0:
            moments = moments[:, :, : -self.config["token_drop"]]
        return moments

    @apply_forward_hook
    def decode(self, z: torch.Tensor, *, decode_clip=None) -> torch.Tensor:
        """Blend overlapping chunks and crop the repetitions used to pad the last one."""
        decode_clip = decode_clip or self.decode_clip
        tokens_chunk_size = self.tokens_chunk_size
        token_drop = self.config["token_drop"]
        temporal_ratio = self.temporal_compression_ratio
        chunk_num_frames = tokens_chunk_size * temporal_ratio

        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

        decoded_chunks = []
        overlap = None
        for i in range(num_chunks):
            start = i * tokens_chunk_size
            clip = decode_clip(z[:, :, start : start + tokens_chunk_size + self.token_overlap])
            for j in range(int(token_drop > 0) + 1):
                frame_start = j * chunk_num_frames
                chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
                chunk = chunk[:, :, self.frame_pre_padding :]
                if j == 0:
                    if overlap is not None:
                        chunk = self.blend(overlap, chunk, self.frame_overlap, dim=-3)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)

        dec = torch.cat(decoded_chunks, dim=2)

        # `pad_tokens` repeated latent frames produced trailing pixel frames that were never requested. A chunk's
        # last latent frame only covers `clip_length % temporal_ratio` pixel frames, the others cover `temporal_ratio`.
        if pad_tokens > 0:
            intra_tail = self.config["clip_length"] % temporal_ratio
            num_tokens_before_pad = z.shape[2] - pad_tokens
            pad_frames = sum(
                intra_tail if intra_tail and (num_tokens_before_pad + k) % tokens_chunk_size == 0 else temporal_ratio
                for k in range(pad_tokens)
            )
            dec = dec[:, :, :-pad_frames]
        return dec
