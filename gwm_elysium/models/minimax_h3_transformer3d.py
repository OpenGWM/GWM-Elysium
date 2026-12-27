# Modified from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py
# Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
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

"""Packed multimodal MiniMax-H3 transformer."""

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import nn

from .minimax_h3_conversion import H3Model
from .transformer_layers import (
    MiniMaxH3AdaLayerNormOut,
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3TokenRefiner,
    MiniMaxH3TransformerBlock,
)

_FP32_MODULES = ["proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out", "rope"]


class MiniMaxH3Transformer3DModel(H3Model, ConfigMixin):
    """Pretrained H3 parameter layout and native checkpoint loader.

    Keep module names identical across native and Diffusers weights. The
    causal subclass defines how each chunk reads conditions and history.
    """

    _no_split_modules = ("MiniMaxH3TransformerBlock", "MiniMaxH3TokenRefinerBlock", "MiniMaxH3AdaLayerNormOut")
    _repeated_blocks = ("MiniMaxH3TransformerBlock", "MiniMaxH3TokenRefinerBlock")
    _skip_layerwise_casting_patterns = ("norm",)
    # MiniMax-H3 ships a mixed-precision checkpoint: the two input patch projections, the timestep MLP and the two
    # output heads are float32 while everything else (including the AdaLN projections) is bfloat16. The `rope.inv_freq`
    # buffer is computed rather than loaded and is kept float32 for the same reason the reference ships it float32.
    # Entries are matched as substrings of the parameter name, so `proj_in` / `proj_out` also cover the audio heads.
    _keep_in_fp32_modules = _FP32_MODULES

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        audio_in_channels: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()

        video_patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]

        # 1. Per-modality input projections
        self.proj_in = nn.Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(audio_in_channels, hidden_size, bias=True)
        self.context_embedder = nn.Linear(text_dim, hidden_size, bias=True)

        # 2. Timestep embedding, shared by every AdaLN projection
        self.time_proj = Timesteps(num_channels=freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(
            in_channels=freq_dim, time_embed_dim=time_embed_hidden_dim, out_dim=time_embed_dim
        )

        # 3. Rotary embedding over the packed (t, h, w) grid
        self.rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)

        # 4. Text stream refiner
        self.token_refiner = MiniMaxH3TokenRefiner(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            ffn_dim=ffn_dim,
            num_layers=num_refiner_layers,
            norm_eps=norm_eps,
            qk_norm_eps=qk_norm_eps,
            final_norm_eps=final_norm_eps,
        )

        # 5. The block stack
        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3TransformerBlock(
                    layer_index=index,
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    ffn_dim=ffn_dim,
                    time_embed_dim=time_embed_dim,
                    norm_eps=norm_eps,
                    qk_norm_eps=qk_norm_eps,
                )
                for index in range(num_layers)
            ]
        )

        # 6. Shared output norm and the two per-modality output heads. Both heads run over every row of the packed
        # sequence; the rows of each modality are selected afterwards.
        self.norm_out = MiniMaxH3AdaLayerNormOut(
            hidden_size=hidden_size, time_embed_dim=time_embed_dim, eps=final_norm_eps
        )
        self.proj_out = nn.Linear(hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(hidden_size, audio_in_channels, bias=True)

    @classmethod
    def from_pretrained_original(cls, checkpoint_path, torch_dtype=None, device=None):
        """Load native shards, preserving float32 projections and the timestep MLP."""
        from .minimax_h3_conversion import (
            MINIMAX_H3_TRANSFORMER_CONFIG,
            assign_original_tensors,
            iter_original_transformer_tensors,
        )

        with torch.device("meta"):
            model = cls(**MINIMAX_H3_TRANSFORMER_CONFIG)
        # `rope.inv_freq` is a float32 constant of the config rather than a checkpoint weight, and the meta build
        # left it as a meta tensor: recompute it on the CPU.
        model.rope.inv_freq = model.rope._compute_inv_freq()
        assign_original_tensors(model, iter_original_transformer_tensors(checkpoint_path, torch_dtype=torch_dtype))
        if device is not None:
            model.to(device)
        return model.eval()
