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

"""Causal 3D video encoder and frame-local normalization."""

import torch
import torch.nn.functional as F
from torch import nn


def _autocast_dtype(hidden_states: torch.Tensor, float32_op: bool = False) -> torch.dtype:
    # The dtype autocast would cast this input to: its low-precision dtype for convolutions, float32 for group_norm
    # (CUDA policy only; CPU autocast leaves group_norm alone). Doing that cast inside a copy we make anyway is
    # bitwise identical.
    device_type = hidden_states.device.type
    if (
        not torch.is_autocast_enabled(device_type)
        or not hidden_states.is_floating_point()
        or hidden_states.dtype == torch.float64
        or (float32_op and device_type != "cuda")
    ):
        return hidden_states.dtype
    return torch.float32 if float32_op else torch.get_autocast_dtype(device_type)


def _causal_pad(hidden_states: torch.Tensor, before: int, after: int, frames: int, mode: str) -> torch.Tensor:
    r"""
    `F.pad(F.pad(x, (before, after) * 2 + (0, 0), mode), (0, 0, 0, 0, frames, 0))` in the convolution's autocast
    dtype. Reflection is written as slice copies into one buffer: the same bits without `reflection_pad3d`'s slow
    kernel, a second full-size pad, or a separate cast.
    """
    dtype = _autocast_dtype(hidden_states)
    n, c, t, h, w = hidden_states.shape
    # F.pad also rejects out-of-range reflection; its backward also accumulates reflected gradients in its own order.
    if (
        mode != "reflect"
        or max(before, after) >= min(h, w)
        or (hidden_states.requires_grad and torch.is_grad_enabled())
    ):
        hidden_states = hidden_states.to(dtype)
        if before or after:
            hidden_states = F.pad(hidden_states, (before, after, before, after, 0, 0), mode=mode)
        return F.pad(hidden_states, (0, 0, 0, 0, frames, 0)) if frames else hidden_states
    out = hidden_states.new_empty((n, c, frames + t, before + h + after, before + w + after), dtype=dtype)
    out[:, :, :frames].zero_()
    body = out[:, :, frames:]
    body[..., before : before + h, before : before + w].copy_(hidden_states)
    rows = body[..., before : before + w]
    for k in range(1, before + 1):
        rows[..., before - k, :].copy_(rows[..., before + k, :])
    for k in range(1, after + 1):
        rows[..., before + h - 1 + k, :].copy_(rows[..., before + h - 1 - k, :])
    # Columns last, over the padded rows too, so corners reflect in both axes as in `F.pad`.
    for k in range(1, before + 1):
        body[..., before - k].copy_(body[..., before + k])
    for k in range(1, after + 1):
        body[..., before + w - 1 + k].copy_(body[..., before + w - 1 - k])
    return out


class MiniMaxH3VideoCausalConv3d(nn.Conv3d):
    r"""
    3D convolution used throughout the MiniMax-H3 video encoder.

    Spatial padding is symmetric and uses `spatial_padding_mode` (`"reflect"` in the released checkpoint); temporal
    padding is causal, i.e. `kernel_size_t - 1` zero frames are prepended and nothing is appended.
    """

    max_conv_elements: int | None = None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        spatial_padding: int = 0,
        temporal_padding: int = 0,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0)
        self.spatial_padding = spatial_padding
        self.temporal_padding = temporal_padding
        self.spatial_padding_mode = spatial_padding_mode

    def forward(self, input: torch.Tensor, spatial_padding: tuple[int, int] | None = None) -> torch.Tensor:
        hidden_states = input
        before, after = (self.spatial_padding,) * 2 if spatial_padding is None else spatial_padding
        if before or after or self.temporal_padding:
            hidden_states = _causal_pad(hidden_states, before, after, self.temporal_padding, self.spatial_padding_mode)
        if self.max_conv_elements:
            batch, channels, frames, height, width = hidden_states.shape
            plane = batch * max(channels, self.out_channels) * height * width
            limit = self.max_conv_elements // plane
            if frames > limit:
                return self.time_slices(hidden_states, limit)
        return super().forward(hidden_states)

    def time_slices(self, padded: torch.Tensor, limit: int) -> torch.Tensor:
        """Split output time only. Every slice reads its full receptive field from the padded clip."""
        kernel, stride = self.kernel_size[0], self.stride[0]
        outputs = (padded.shape[2] - kernel) // stride + 1
        step = max(1, (limit - kernel) // stride + 1)
        parts = []
        for first in range(0, outputs, step):
            last = min(first + step, outputs) - 1
            window = padded[:, :, first * stride : last * stride + kernel].contiguous()
            parts.append(super().forward(window))
        return torch.cat(parts, dim=2)


class MiniMaxH3VideoGroupNorm(nn.GroupNorm):
    r"""
    Group normalization applied to each latent frame in isolation (`use_t_isolated_gn` in the original config): the
    temporal axis is folded into the batch axis so statistics never mix across frames.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        hidden_states = input
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        # One copy both moves frames into the batch and does autocast's float32 cast for group_norm.
        hidden_states = (
            hidden_states.permute(0, 2, 1, 3, 4)
            .to(_autocast_dtype(hidden_states, float32_op=True), memory_format=torch.contiguous_format)
            .contiguous()
        )
        hidden_states = hidden_states.view(batch_size * num_frames, num_channels, 1, height, width)
        hidden_states = super().forward(hidden_states)
        hidden_states = hidden_states.view(batch_size, num_frames, num_channels, height, width)
        # A permuted view: every norm feeds SiLU and then a padded convolution, whose padding copy does the layout.
        return hidden_states.permute(0, 2, 1, 3, 4)


class MiniMaxH3VideoResnetBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = MiniMaxH3VideoGroupNorm(norm_num_groups, in_channels, eps=norm_eps, affine=True)
        self.conv1 = MiniMaxH3VideoCausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.norm2 = MiniMaxH3VideoGroupNorm(norm_num_groups, out_channels, eps=norm_eps, affine=True)
        self.conv2 = MiniMaxH3VideoCausalConv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.conv_shortcut = None
        if in_channels != out_channels:
            self.conv_shortcut = MiniMaxH3VideoCausalConv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = F.silu(self.norm1(hidden_states))
        hidden_states = self.conv1(hidden_states)
        hidden_states = F.silu(self.norm2(hidden_states))
        hidden_states = self.conv2(hidden_states)
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        return residual + hidden_states


class MiniMaxH3VideoDownsample3d(nn.Module):
    r"""
    Strided 3x3x3 downsampling convolution. A spatial stride of 2 is preceded by an asymmetric bottom/right pad of 1
    (the convolution itself carries no spatial padding), so the output is exactly `ceil(size / 2)`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temporal_stride: int = 1,
        spatial_stride: int = 2,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.spatial_stride = spatial_stride
        self.spatial_padding_mode = spatial_padding_mode
        self.conv = MiniMaxH3VideoCausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=(temporal_stride, spatial_stride, spatial_stride),
            spatial_padding=0,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.conv(hidden_states, spatial_padding=(0, 1) if self.spatial_stride == 2 else None)


class MiniMaxH3VideoDownBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        temporal_downsample_factor: int,
        spatial_downsample_factor: int,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                MiniMaxH3VideoResnetBlock3d(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for i in range(num_layers)
            ]
        )
        self.downsamplers = None
        if temporal_downsample_factor * spatial_downsample_factor > 1:
            self.downsamplers = nn.ModuleList(
                [
                    MiniMaxH3VideoDownsample3d(
                        out_channels,
                        out_channels,
                        temporal_stride=temporal_downsample_factor,
                        spatial_stride=spatial_downsample_factor,
                        spatial_padding_mode=spatial_padding_mode,
                    )
                ]
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
        return hidden_states


class MiniMaxH3VideoEncoder3d(nn.Module):
    r"""
    Causal 3D CNN encoder. `block_out_channels` gives the channel count of every level; the per-level
    `spatial_downsample_factors` / `temporal_downsample_factors` multiply out to the total compression ratios.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 48,
        block_out_channels: tuple[int, ...] = (128, 256, 256, 512, 512, 1024),
        layers_per_block: int = 2,
        spatial_downsample_factors: tuple[int, ...] = (2, 2, 2, 2, 1, 1),
        temporal_downsample_factors: tuple[int, ...] = (1, 2, 2, 1, 1, 1),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()

        self.conv_in = MiniMaxH3VideoCausalConv3d(
            in_channels,
            block_out_channels[0],
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

        block_in_channels = (block_out_channels[0],) + tuple(block_out_channels[:-1])
        self.down_blocks = nn.ModuleList(
            [
                MiniMaxH3VideoDownBlock3d(
                    in_channels=block_in_channels[i],
                    out_channels=block_out_channels[i],
                    num_layers=layers_per_block,
                    temporal_downsample_factor=temporal_downsample_factors[i],
                    spatial_downsample_factor=spatial_downsample_factors[i],
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for i in range(len(block_out_channels))
            ]
        )

        self.norm_out = MiniMaxH3VideoGroupNorm(norm_num_groups, block_out_channels[-1], eps=norm_eps, affine=True)
        self.conv_out = MiniMaxH3VideoCausalConv3d(
            block_out_channels[-1],
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)
        for down_block in self.down_blocks:
            hidden_states = down_block(hidden_states)
        hidden_states = F.silu(self.norm_out(hidden_states))
        return self.conv_out(hidden_states)
