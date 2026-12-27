# Modified from https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_minimax_h3.py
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

"""H3 modality shifts and noise for conditioning frames."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class MiniMaxH3Scheduler:
    shift: float = 12.0

    @classmethod
    def from_pretrained(cls, root, subfolder="scheduler"):
        """Read the same shift from a native model index or a Diffusers export."""
        from ..models.minimax_h3_conversion import is_raw_minimax_h3_format, read_original_sigma_shifts

        root = Path(root)
        if is_raw_minimax_h3_format(root):
            modality = "audio" if subfolder == "audio_scheduler" else "video"
            shift = read_original_sigma_shifts(root)[modality]
        else:
            path = root / subfolder / "scheduler_config.json"
            shift = json.loads(path.read_text(encoding="utf-8"))["shift"]
        if not float(shift) > 0:
            raise ValueError(f"Expected a positive {subfolder} shift, got {shift}")
        return cls(float(shift))

    @staticmethod
    def scale_noise(sample: torch.Tensor, timestep: float | torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Mix a clean reference latent and noise at a data-ward time."""
        time = torch.as_tensor(timestep, dtype=sample.dtype, device=sample.device)
        time = time.reshape(time.shape + (1,) * (sample.ndim - time.ndim))
        return time * sample + (1.0 - time) * noise
