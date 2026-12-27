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

"""Rotary embedding, per-modality modulation and causal transformer blocks."""

import torch
import torch.nn.functional as F
from diffusers.models.attention import FeedForward
from torch import nn

from . import minimax_h3_fused_ops as fused_ops
from .minimax_h3_ar_attention import ChunkAttention, refine_text

# MiniMax-H3 tags every row of the packed sequence with the modality it belongs to and keeps one set of AdaLN
# modulation parameters per (timestep, modality) pair: 0 = video, 1 = text, 2 = audio.
MINIMAX_H3_MODALITY_NUM = 3


class MiniMaxH3RMSNorm(nn.RMSNorm):
    """Keep the native residual dtype under autocast."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden_states = x
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            if fused_ops.ENABLED and hidden_states.is_cuda:
                eps = self.eps
                if eps is None:  # Native rms_norm uses the eps of its float32 (or wider) accumulation dtype.
                    eps = torch.finfo(torch.promote_types(hidden_states.dtype, torch.float32)).eps
                return fused_ops.rms_norm(hidden_states, self.weight, eps)
            return super().forward(hidden_states)


class MiniMaxH3RotaryPosEmbed(nn.Module):
    r"""
    3-axis rotary embedding over the `(t, h, w)` coordinates of the packed sequence.

    A single `inv_freq` buffer of `rope_freq_dim` frequencies is shared by the three axes. Each axis contributes
    `rope_freq_dim` angles, the three blocks are concatenated to `3 * rope_freq_dim` and then concatenated with
    themselves so that the `rotate_half` convention rotates `2 * 3 * rope_freq_dim` of the `head_dim` channels.
    """

    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0):
        super().__init__()
        self.rope_freq_dim = rope_freq_dim
        self.rope_theta = rope_theta
        self.inv_freq: torch.Tensor
        self.register_buffer("inv_freq", self._compute_inv_freq(), persistent=False)

    def _compute_inv_freq(self, device: torch.device | None = None) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, 2 * self.rope_freq_dim, 2, dtype=torch.float32, device=device)
                / (2 * self.rope_freq_dim)
            )
        )

    def _apply(self, fn, *args, **kwargs):
        module = super()._apply(fn, *args, **kwargs)
        # The rotary frequencies are a float32 constant of the checkpoint rather than a weight, so a `.to(dtype)` on
        # the model must not round them; they are recomputed on whatever device the cast moved them to.
        module.inv_freq = module._compute_inv_freq(device=module.inv_freq.device)
        return module

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (seq_len, 3) -> cos/sin: (seq_len, 2 * 3 * rope_freq_dim)
        position_ids = position_ids.to(torch.float32)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)  # (seq_len, 3, rope_freq_dim)
        freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
        freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


def select_rows(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    r"""`table.index_select(0, indices)`, copying 16-bit rows as 8-byte words.

    The gather is a bit copy either way; the wide view runs several times faster for long packed sequences.
    """
    wide = (
        table.ndim == 2
        and table.element_size() == 2
        and table.shape[-1] % 4 == 0
        and table.stride(-1) == 1
        and table.storage_offset() % 4 == 0
        and table.stride(0) % 4 == 0
    )
    if not wide or (table.requires_grad and torch.is_grad_enabled()):
        return table.index_select(0, indices)
    return table.view(torch.int64).index_select(0, indices).view(table.dtype)


class MiniMaxH3AdaLayerNormModulation(nn.Module):
    r"""
    Projects the shared timestep embedding into the six per-(timestep, modality) modulation parameters of one
    transformer block.

    `(num_timesteps, time_embed_dim)` -> six tensors of shape `(num_timesteps * MINIMAX_H3_MODALITY_NUM,
    hidden_size)`, in the `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp` order. The row layout of
    the returned tensors is `[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]`, which is what `timestep_indices *
    MINIMAX_H3_MODALITY_NUM + token_tags` addresses.
    """

    def __init__(self, time_embed_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, 6 * hidden_size * MINIMAX_H3_MODALITY_NUM, bias=True)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # The activation runs at `temb`'s own precision — float32, since `time_embedder` is a float32 module in this
        # mixed-precision checkpoint — and only its result is cast down to the bfloat16 projection. Every block reads
        # the same `temb`, so a rounding applied before the activation biases every block's modulation parameters
        # identically at every sampling step, which accumulates coherently over the denoising trajectory.
        temb = self.linear(F.silu(temb).to(self.linear.weight.dtype))
        temb = temb.view(-1, 6 * self.hidden_size)
        return temb.chunk(6, dim=-1)


class MiniMaxH3AdaLayerNormOut(nn.Module):
    r"""
    Final norm of the packed sequence, shift/scale modulated per row. The modulation table holds one row per
    *timestep* and is addressed per row of the packed sequence rather than per batch item, and the two halves of the
    projection are `shift` then `scale`.
    """

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float):
        super().__init__()
        self.norm = MiniMaxH3RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        # As in `MiniMaxH3AdaLayerNormModulation`: activate at `temb`'s precision, cast to the projection's dtype after.
        shift, scale = self.linear(F.silu(temb).to(self.linear.weight.dtype)).chunk(2, dim=-1)
        # The modulation itself stays at the block stack's precision; `forward` casts to the output heads' dtype.
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + select_rows(scale, timestep_indices)) + select_rows(shift, timestep_indices)


class MiniMaxH3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        heads: int,
        dim_head: int,
        qk_norm_eps: float = 1e-5,
        layer_index: int = 0,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = heads * dim_head
        self.use_bias = False

        self.to_q = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.norm_q = MiniMaxH3RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = MiniMaxH3RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, hidden_size, bias=False), nn.Dropout(0.0)])

        self.layer_index = layer_index

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        query = self.norm_q(self.to_q(hidden_states).unflatten(-1, (self.heads, -1)))
        key = self.norm_k(self.to_k(hidden_states).unflatten(-1, (self.heads, -1)))
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))
        if isinstance(attention_mask, ChunkAttention):
            out = attention_mask.attend(self.layer_index, query, key, value)
        else:
            out = refine_text(query, key, value, attention_mask)
        return self.to_out[1](self.to_out[0](out.flatten(2, 3).type_as(query)))


class MiniMaxH3TokenRefinerBlock(nn.Module):
    r"""
    Plain pre-norm transformer block used to refine the projected text stream. No AdaLN and no rotary embedding.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
    ):
        super().__init__()
        self.norm1 = MiniMaxH3RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(
            hidden_size=hidden_size,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
        )
        self.norm2 = MiniMaxH3RMSNorm(hidden_size, eps=norm_eps)
        self.ff = FeedForward(hidden_size, inner_dim=ffn_dim, activation_fn="swiglu", bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), attention_mask=attention_mask)
        hidden_states = hidden_states + self.ff(self.norm2(hidden_states))
        return hidden_states


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        num_layers: int,
        norm_eps: float,
        qk_norm_eps: float,
        final_norm_eps: float,
    ):
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    ffn_dim=ffn_dim,
                    norm_eps=norm_eps,
                    qk_norm_eps=qk_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = MiniMaxH3RMSNorm(hidden_size, eps=final_norm_eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states, attention_mask)
        return self.final_norm(hidden_states)


class MiniMaxH3TransformerBlock(nn.Module):
    r"""
    MiniMax-H3 block: pre-norm self-attention and feed-forward, each modulated by AdaLN parameters selected per row of
    the packed sequence from the `(timestep, modality)` table.
    """

    def __init__(
        self,
        layer_index: int,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        time_embed_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
    ):
        super().__init__()
        self.norm1 = MiniMaxH3RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(
            layer_index=layer_index,
            hidden_size=hidden_size,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
        )
        self.norm2 = MiniMaxH3RMSNorm(hidden_size, eps=norm_eps)
        self.ff = FeedForward(hidden_size, inner_dim=ffn_dim, activation_fn="swiglu", bias=False)
        self.adaln_proj = MiniMaxH3AdaLayerNormModulation(time_embed_dim=time_embed_dim, hidden_size=hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        execution: ChunkAttention,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

        modulate, gated_residual = fused_ops.modulate, fused_ops.gated_residual
        norm_hidden_states = modulate(
            self.norm1(hidden_states), select_rows(scale_msa, adaln_indices), select_rows(shift_msa, adaln_indices)
        )
        attn_output = self.attn(norm_hidden_states, execution)
        hidden_states = gated_residual(hidden_states, select_rows(gate_msa, adaln_indices), attn_output)

        norm_hidden_states = modulate(
            self.norm2(hidden_states), select_rows(scale_mlp, adaln_indices), select_rows(shift_mlp, adaln_indices)
        )
        ff_output = fused_ops.feed_forward(self.ff, norm_hidden_states)
        return gated_residual(hidden_states, select_rows(gate_mlp, adaln_indices), ff_output)
