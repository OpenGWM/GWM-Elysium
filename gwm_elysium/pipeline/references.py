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

"""Normalize ordered image and video inputs before encoding."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .constants import (
    MINIMAX_H3_CANVAS_MULTIPLE,
    MINIMAX_H3_FPS,
    MINIMAX_H3_MAX_IMAGE_REFERENCES,
    MINIMAX_H3_MAX_VIDEO_REFERENCES,
    MINIMAX_H3_REFERENCE_IMAGE_SHORT_EDGE,
)


@dataclass
class MiniMaxH3ImageReference:
    image: Image.Image | np.ndarray | torch.Tensor
    kind = "image"


@dataclass
class MiniMaxH3VideoReference:
    frames: list[Image.Image] | np.ndarray | torch.Tensor
    fps: float = MINIMAX_H3_FPS
    kind = "video"


MiniMaxH3Reference = MiniMaxH3ImageReference | MiniMaxH3VideoReference


def check_ref2va_references(references):
    """Enforce the model's per-modality reference budgets."""
    for kind, limit in (("image", MINIMAX_H3_MAX_IMAGE_REFERENCES), ("video", MINIMAX_H3_MAX_VIDEO_REFERENCES)):
        if sum(ref.kind == kind for ref in references) > limit:
            raise ValueError(f"At most {limit} {kind} references are supported")


def resolve_reference_size(width: int, height: int, short_edge: int, max_pixels: int = 0) -> tuple[int, int]:
    """Return width and height of an aspect-preserving reference."""
    if width <= 0 or height <= 0:
        raise ValueError(f"A reference must have a positive size, got {width}x{height}.")
    if short_edge <= 0:
        raise ValueError(f"`short_edge` must be positive, got {short_edge}.")
    scale = short_edge / min(width, height)
    if max_pixels:
        scale = min(scale, (max_pixels / (width * height)) ** 0.5)
    multiple = MINIMAX_H3_CANVAS_MULTIPLE
    return (
        max(multiple, round(width * scale / multiple) * multiple),
        max(multiple, round(height * scale / multiple) * multiple),
    )


def normalize_reference_image(
    image: Image.Image | np.ndarray | torch.Tensor,
    short_edge: int = MINIMAX_H3_REFERENCE_IMAGE_SHORT_EDGE,
    max_pixels: int = 0,
) -> Image.Image:
    """Resize one RGB image independently of the generation canvas."""
    # Any accepted layout onto a PIL image. A `torch.Tensor` is channels-first, as everywhere else, and a
    # `np.ndarray` channels-last; both carry floating point over `[0, 1]`.
    if isinstance(image, torch.Tensor):
        image = image.movedim(-3, -1).cpu().numpy()
    if isinstance(image, np.ndarray):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"A reference image must be `(height, width, 3)` RGB pixels, got {tuple(image.shape)}.")
        if image.dtype != np.uint8:
            image = (image * 255.0).round().clip(0, 255).astype(np.uint8)
        image = Image.fromarray(image)
    image = image.convert("RGB")

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"A reference image must have a positive size, got {image.size}.")
    if width > 4 * height or height > 4 * width:
        raise ValueError(f"A reference image must be within 1:4 and 4:1, got {width}x{height}.")
    target_width, target_height = resolve_reference_size(width, height, short_edge, max_pixels)
    if image.size != (target_width, target_height):
        image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
    return image


def sample_reference_frames(frames, fps: float, sample_fps: float, temporal_patch: int, *, allow_short_video=False):
    """Label a Qwen temporal patch by the midpoint of its sampled timestamps.

    An isolated causal chunk may be shorter than one patch. Use its actual
    endpoints so the conditioner never sees a future frame or timestamp.
    """
    if not len(frames) or temporal_patch < 1 or not all(math.isfinite(x) and x > 0 for x in (fps, sample_fps)):
        raise ValueError("Expected a non-empty reference and positive frame rates and patch size")
    stride = fps / sample_fps
    indices, cursor = [], 0.0
    while round(cursor) < len(frames):
        if not indices or round(cursor) > indices[-1]:
            indices.append(round(cursor))
        cursor += stride

    if len(indices) >= temporal_patch:
        timestamps = [n / sample_fps for n in range(len(indices))]
    elif allow_short_video:
        indices = [round(i * (len(frames) - 1) / (temporal_patch - 1)) for i in range(temporal_patch)]
        timestamps = [index / fps for index in indices]
    else:
        minimum = round((temporal_patch - 1) * stride) + 1
        raise ValueError(f"Reference video needs at least {minimum} frames at {fps:g} fps")

    timestamps += [timestamps[-1]] * (-len(timestamps) % temporal_patch)
    blocks = [
        (start + end) / 2
        for start, end in zip(
            timestamps[::temporal_patch], timestamps[temporal_patch - 1 :: temporal_patch], strict=True
        )
    ]
    return [frames[i] for i in indices], blocks
