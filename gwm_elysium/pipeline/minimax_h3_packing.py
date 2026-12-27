# Modified from the MiniMax-H3 modular blocks of
# https://github.com/huggingface/diffusers/tree/main/src/diffusers/modular_pipelines/minimax_h3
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

"""Place text, references, stereo audio and video on a shared rotary clock."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_VIDEO_TAG,
)
from .references import MiniMaxH3Reference

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


@dataclass
class MiniMaxH3PackedSequence:
    """Each modality indexes its own rows in the same packed sequence."""

    sequence_length: int
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int


def _spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    r"""
    One aspect-normalized spatial rotary axis: `dim // patch` coordinates centred on the unit interval, scaled up by
    32. The right endpoint is excluded, so a square canvas spans `[0, 32)`.
    """
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    # Built with numpy: `np.linspace(..., endpoint=False)` is `start + arange(num) * (stop - start) / num`, which is
    # not what `torch.linspace` computes, and the float64 grid has to be reproduced exactly.
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * _ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    r"""The rotary time of every latent frame, starting at `origin`. Spacing is non-uniform: `5/3 * (1, 4, 4, 4, 4)`."""
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)]
            for index in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def frame_position_grid(
    latent_height: int, latent_width: int, patch_h: int, patch_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""The `(h, w)` rotary coordinates of one latent frame, and the width axis they were built from."""
    sqrt_area = np.sqrt(latent_height * latent_width)
    height_grid = _spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = _spatial_position_grid(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(height_grid, width_grid, indexing="ij")
    return torch.stack([grid.reshape(-1) for grid in grids], dim=-1), width_grid


def _place_video(rows, grid, frames, origin):
    times = temporal_position_grid(frames, origin)
    rows[:, 0] = times.repeat_interleave(grid.shape[0])
    rows[:, 1:] = grid.repeat(frames, 1)


def build_ref2va_packed_sequence(
    text_token_tags: torch.Tensor,
    references: list[MiniMaxH3Reference],
    condition_latents: list[torch.Tensor],
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
) -> MiniMaxH3PackedSequence:
    """Lay out text, visual references, optional stereo audio and target video.

    References advance the shared 40 Hz rotary clock. The two target modalities
    start at the same time, with each audio channel pinned to one edge of the canvas.
    """
    _, patch_h, patch_w = patch_size
    shapes = [z.shape[2:] for z in condition_latents]
    text_end = text_token_tags.numel()
    reference_rows = sum(t * (h // patch_h) * (w // patch_w) for t, h, w in shapes)
    audio_start = text_end + reference_rows
    video_start = audio_start + num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS
    grid, width = frame_position_grid(latent_height, latent_width, patch_h, patch_w)
    length = video_start + num_latent_frames * len(grid)

    positions = torch.zeros(length, 3, dtype=torch.float64)
    positions[:text_end, 0] = torch.arange(text_end, dtype=torch.float64)
    cursor, origin = text_end, float(text_end)
    for ref, (frames, h, w) in zip(references, shapes, strict=True):
        frame_grid, _ = frame_position_grid(h, w, patch_h, patch_w)
        end = cursor + frames * len(frame_grid)
        _place_video(positions[cursor:end], frame_grid, frames, origin)
        cursor = end
        # Images occupy one integer slot. Sum video spans in checkpoint order.
        if ref.kind == "image":
            origin += 1.0
        else:
            origin += sum(
                _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[i % len(_ROPE_FRAMES_PER_LATENT)] for i in range(frames)
            )

    if num_audio_latents:
        stereo = positions[audio_start:video_start].view(MINIMAX_H3_AUDIO_CHANNELS, num_audio_latents, 3)
        stereo[:, :, 0] = origin + torch.arange(num_audio_latents, dtype=torch.float64)
        stereo[0, :, 2] = width[0]
        stereo[1, :, 2] = width[-1]
    _place_video(positions[video_start:], grid, num_latent_frames, origin)
    tags = torch.full((length,), MINIMAX_H3_VIDEO_TAG, dtype=torch.long)
    tags[:text_end] = text_token_tags
    tags[audio_start:video_start] = MINIMAX_H3_AUDIO_TAG
    return MiniMaxH3PackedSequence(
        sequence_length=length,
        position_ids=positions,
        token_tags=tags,
        video_indices=torch.cat((torch.arange(text_end, audio_start), torch.arange(video_start, length))),
        audio_indices=torch.arange(audio_start, video_start),
        text_indices=torch.arange(text_end),
        num_condition_video_rows=reference_rows,
    )
