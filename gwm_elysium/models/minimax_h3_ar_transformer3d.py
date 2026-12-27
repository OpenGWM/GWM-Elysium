"""Four-step H3 transformer with joint audio and video attention."""

from __future__ import annotations

import torch

from gwm_elysium.core.ar.sgf import SGFAttentionControl
from gwm_elysium.core.ar.visibility import shifted_condition_positions, window_time_shift

from .minimax_h3_ar_attention import ChunkAttention
from .minimax_h3_transformer3d import MiniMaxH3Transformer3DModel
from .transformer_layers import MINIMAX_H3_MODALITY_NUM


class MiniMaxH3OmniARTransformer3DModel(MiniMaxH3Transformer3DModel):
    """Predict a chunk of video and optional audio from its visible history."""

    def _time_condition(self, timestep: torch.Tensor) -> torch.Tensor:
        """Keep the shared time projection in full precision under autocast."""
        with torch.autocast(device_type=timestep.device.type, enabled=False):
            features = self.time_proj(timestep)
            return self.time_embedder(features.to(self.time_embedder.linear_1.weight.dtype))

    def _chunk_attention(self, control: SGFAttentionControl, position_ids: torch.Tensor) -> ChunkAttention:
        layout, chunk = control.layout, control.chunk_index
        if control.cache is None or control.cache.window_chunks != layout.window_chunks:
            raise ValueError("Each chunk needs a history cache matching the layout window")
        sliding = control.rope_mode == "sliding_local"
        shift = window_time_shift(layout, chunk) if sliding else 0.0
        conditions = shifted_condition_positions(layout, chunk if sliding else None)
        return ChunkAttention(
            control,
            control.cache,
            self.rope(position_ids),
            self.rope(layout.position_ids.to(position_ids.device)),
            self.rope(conditions.to(position_ids.device)),
            shift,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_control: SGFAttentionControl,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one denoising or commit pass with the same causal prefix rules."""
        sequence_length = position_ids.shape[0]
        layout = attention_control.layout
        condition_cache = attention_control.condition_cache
        cached_conditions = condition_cache is not None and condition_cache.ready
        prefix = 0 if cached_conditions else layout.prefix_rows
        if sequence_length != prefix + attention_control.chunk_rows:
            raise ValueError("Expected the visible prefix and one target chunk")
        if condition_cache is not None and condition_cache.layout is not layout:
            raise ValueError("The condition cache belongs to a different layout")
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
            audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))

        # Prevent future video or prompt rows from leaking through the text refiner.
        expected_rows = 0 if cached_conditions else len(layout.qwen_chunk_ids)
        if text_embeds.shape[1] != expected_rows:
            raise ValueError("Qwen embeddings and visible text rows disagree")
        if not cached_conditions:
            text_embeds = self.token_refiner(text_embeds, attention_mask=layout if layout.needs_qwen_causal else None)

        hidden_states = torch.zeros(
            video_embeds.shape[0],
            sequence_length,
            video_embeds.shape[2],
            device=video_embeds.device,
            dtype=text_embeds.dtype,
        )
        hidden_states.index_copy_(1, text_indices, text_embeds)
        hidden_states.index_copy_(1, video_indices, video_embeds.to(text_embeds.dtype))
        hidden_states.index_copy_(1, audio_indices, audio_embeds.to(text_embeds.dtype))
        # Match the original Omni checkpoint's cast, including mixed FP32 heads.
        temb = self._time_condition(timestep).to(hidden_states.dtype)

        # AdaLN indices: (timestep_idx, modality_tag) flattened
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        execution = self._chunk_attention(attention_control, position_ids)
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states, temb, adaln_indices, execution)

        hidden_states = self.norm_out(hidden_states, temb, timestep_indices)
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            video_output = self.proj_out(hidden_states.to(self.proj_out.weight.dtype))
            audio_output = self.audio_proj_out(hidden_states.to(self.audio_proj_out.weight.dtype))
        return video_output.index_select(1, video_indices), audio_output.index_select(1, audio_indices)
