"""Causal attention over prompt rows, per-chunk conditions and committed history."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from gwm_elysium.core.ar.layout_types import OmniARLayout
from gwm_elysium.core.ar.sgf import H3RawKVCache, SGFAttentionControl
from gwm_elysium.core.ar.visibility import condition_key_spans, query_group_key_spans, qwen_condition_key_spans

from . import minimax_h3_fused_ops as fused_ops
from .attention_utils import attention


def apply_minimax_h3_rotary_emb(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r"""
    Rotate the leading `rotary_dim` channels of every head and pass the remaining channels through unchanged.
    `hidden_states` is `(batch_size, seq_len, num_heads, head_dim)` and `cos`/`sin` are `(seq_len, rotary_dim)`.
    """
    if fused_ops.ENABLED and hidden_states.is_cuda:
        return fused_ops.rope(hidden_states, cos, sin)
    rotary_dim = cos.shape[-1]
    hidden_states_rotary = hidden_states[..., :rotary_dim]
    hidden_states_pass = hidden_states[..., rotary_dim:]

    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    x1, x2 = hidden_states_rotary.chunk(2, dim=-1)
    hidden_states_rotated = torch.cat((-x2, x1), dim=-1)
    hidden_states_rotary = hidden_states_rotary * cos + hidden_states_rotated * sin
    return torch.cat((hidden_states_rotary, hidden_states_pass), dim=-1).contiguous()


def _visible_attention(query, key, value, spans):
    keys = torch.cat([key[:, a:b] for a, b in spans], dim=1)
    values = torch.cat([value[:, a:b] for a, b in spans], dim=1)
    return attention(query, keys, values)


def refine_text(query, key, value, layout: OmniARLayout | None):
    """Static prompts share all rows. Timed and video prompts read only visible rows."""
    if layout is None:
        return attention(query, key, value)
    outputs = []
    for start, stop, chunk, event in layout.qwen_query_groups:
        spans = qwen_condition_key_spans(layout, chunk, history=True, event=event)
        outputs.append(_visible_attention(query[:, start:stop], key, value, spans))
    return torch.cat(outputs, dim=1)


@dataclass(frozen=True)
class ChunkAttention:
    """The visibility and rotary coordinates shared by every layer of a single chunk."""

    control: SGFAttentionControl
    cache: H3RawKVCache
    full_rotary: tuple[torch.Tensor, torch.Tensor]
    history_rotary: tuple[torch.Tensor, torch.Tensor]
    condition_rotary: tuple[torch.Tensor, torch.Tensor]
    condition_shift: float

    def attend(self, layer_index, query, key, value):
        control = self.control
        layout = control.layout
        cached = control.condition_cache is not None and control.condition_cache.ready
        live_prefix = 0 if cached else layout.prefix_rows
        history = self.cache.history(layer_index, control.chunk_index)
        cos, sin = self.full_rotary
        rotated_query = apply_minimax_h3_rotary_emb(query, cos, sin)
        rotated_key = apply_minimax_h3_rotary_emb(key, cos, sin)
        outputs = []
        if live_prefix:
            for start, stop, spans in query_group_key_spans(layout):
                outputs.append(_visible_attention(rotated_query[:, start:stop], rotated_key, value, spans))

        keys, values = self._past_parts(key, value, rotated_key, layer_index, history)
        keys.append(rotated_key[:, live_prefix:])
        values.append(value[:, live_prefix:])
        outputs.append(attention(rotated_query[:, live_prefix:], torch.cat(keys, dim=1), torch.cat(values, dim=1)))
        if control.commit_cache:
            self.cache.commit(layer_index, control.chunk_index, key[:, live_prefix:], value[:, live_prefix:])
        return torch.cat(outputs, dim=1)

    def _past_parts(self, key, value, rotated_key, layer_index, history):
        control = self.control
        layout, condition_cache = control.layout, control.condition_cache
        prefix = layout.prefix_rows
        spans = condition_key_spans(layout, control.chunk_index)
        condition_cos, condition_sin = self.condition_rotary
        if condition_cache is not None and condition_cache.ready:
            # The cache holds raw K, rotated here with this chunk's condition positions.
            raw_keys, values = condition_cache.select(layer_index, spans, device=key.device)
            keys = [
                apply_minimax_h3_rotary_emb(raw, condition_cos[a:b], condition_sin[a:b])
                for raw, (a, b) in zip(raw_keys, spans, strict=True)
            ]
        else:
            if condition_cache is not None:
                condition_cache.store(layer_index, key[:, :prefix], value[:, :prefix])
            keys, values = [], []
            for start, stop in spans:
                if not 0 <= start <= stop <= prefix:
                    raise ValueError("condition visibility crossed the prefix boundary")
                keys.append(
                    apply_minimax_h3_rotary_emb(
                        key[:, start:stop], condition_cos[start:stop], condition_sin[start:stop]
                    )
                    if self.condition_shift
                    else rotated_key[:, start:stop]
                )
                values.append(value[:, start:stop])
        for index, raw_key, raw_value in history:
            rows = layout.chunk_row_count(index)
            if raw_key.shape != (key.shape[0], rows, key.shape[2], key.shape[3]):
                raise ValueError("SGF cache head or chunk geometry differs")
            span = layout.noisy_chunk_span(index)
            history_rope = tuple(part[span] for part in self.history_rotary)
            keys.append(apply_minimax_h3_rotary_emb(raw_key, *history_rope))
            values.append(raw_value)
        return keys, values
