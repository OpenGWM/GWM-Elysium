"""Native H3 packing for inference."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

import torch

from gwm_elysium.pipeline.latents import patchify_video_latents, unpatchify_video_tokens

from .layout_types import OmniARLayout
from .visibility import qwen_groups

AR_TEXT_T = 0.0


@dataclass
class PreparedOmniInputs:
    prompt_embeds: torch.Tensor
    condition_rows: torch.Tensor
    ar_layout: OmniARLayout
    target_shape: tuple[int, int, int, int, int]
    patch_size: tuple[int, int, int]
    audio_in_channels: int = 128
    text_t: float = AR_TEXT_T

    def __post_init__(self):
        batch, channels, _, _, _ = self.target_shape
        if batch != 1 or min(self.target_shape) < 1:
            raise ValueError("Expected a single sample with positive latent dimensions")
        if not 0.0 <= self.text_t <= 1.0:
            raise ValueError("Text time must lie in [0, 1]")
        if self.prompt_embeds.ndim != 3 or self.prompt_embeds.shape[:2] != (1, len(self.ar_layout.qwen_chunk_ids)):
            raise ValueError("Prompt embeddings do not match the packed text rows")
        expected = (self.ar_layout.num_condition_video_rows, channels * prod(self.patch_size))
        if self.condition_rows.shape != expected:
            raise ValueError(f"Expected reference patches of shape {expected}, got {tuple(self.condition_rows.shape)}")

    @property
    def device(self):
        return self.prompt_embeds.device

    def for_event(self, event: int):
        """Pack global conditions and only the active suffix, preserving media coordinates.

        Masking later text in attention alone still changes matrix shapes and can
        change the earlier denoising trajectory with reduced-precision kernels.
        """
        layout = self.ar_layout
        if not layout.has_text_events:
            return self
        shared = layout.num_global_qwen_rows
        start, stop = (shared, shared) if event < 0 else layout.event_spans()[event][:2]
        total = len(layout.qwen_event_ids)
        removed = total - shared - (stop - start)

        def repack(rows):
            return torch.cat((rows[:shared], rows[start:stop], rows[total:]))

        def shift(span):
            return slice(span.start - removed, span.stop - removed)

        blocks = tuple(
            replace(block, packed_slice=shift(block.span), chunk_slices=tuple(map(shift, block.chunk_slices)))
            for block in layout.reference_blocks
        )
        chunks = layout.qwen_chunk_ids[:shared] + layout.qwen_chunk_ids[start:stop]
        events = layout.qwen_event_ids[:shared] + layout.qwen_event_ids[start:stop]
        active = replace(
            layout,
            position_ids=repack(layout.position_ids),
            token_tags=repack(layout.token_tags),
            prefix_rows=layout.prefix_rows - removed,
            reference_blocks=blocks,
            qwen_chunk_ids=chunks,
            qwen_event_ids=events,
            qwen_query_groups=qwen_groups(chunks, events),
        )
        return replace(self, ar_layout=active, prompt_embeds=repack(self.prompt_embeds[0]).unsqueeze(0))

    def chunk_velocity(self, model, current, timestep, control, *, audio=None, audio_timestep=None):
        """Pack the current chunk. A cached prefix contributes keys but no query rows."""
        layout = self.ar_layout
        span = control.chunk_span
        cache = control.condition_cache
        cached = cache is not None and cache.ready
        positions, tags = layout.position_ids[span], layout.token_tags[span]
        rows = patchify_video_latents(current, self.patch_size)
        if cached:
            ntext = nref = 0
            prompt = self.prompt_embeds[:, :0]
        else:
            ntext, nref = self.prompt_embeds.shape[1], layout.num_condition_video_rows
            positions = torch.cat((layout.position_ids[: layout.prefix_rows], positions))
            tags = torch.cat((layout.token_tags[: layout.prefix_rows], tags))
            rows = torch.cat((self.condition_rows, rows))
            prompt = self.prompt_embeds

        audio_start = ntext + rows.shape[0]
        size = positions.shape[0]
        times, indices = self._chunk_times(timestep, audio_timestep, ntext, nref, audio_start, size, cached)
        video, sound = model(
            hidden_states=rows[None],
            audio_hidden_states=rows.new_empty((1, 0, self.audio_in_channels)) if audio is None else audio[None],
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=indices,
            token_tags=tags.to(self.device),
            position_ids=positions.to(self.device),
            video_indices=torch.arange(ntext, audio_start, device=self.device),
            audio_indices=torch.arange(audio_start, size, device=self.device),
            text_indices=torch.arange(ntext, device=self.device),
            attention_control=control,
        )
        if cache is not None and not cached:
            cache.finish(len(model.transformer_blocks))
        _, channels, frames, height, width = current.shape
        velocity = unpatchify_video_tokens(video[0, nref:], frames, height, width, channels, self.patch_size)
        return velocity if audio is None else (velocity, sound[0])

    def _chunk_times(self, timestep, audio_timestep, ntext, nref, audio_start, size, cached):
        video_time = timestep.reshape(1)
        indices = torch.zeros(size, dtype=torch.long, device=self.device)
        if audio_timestep is not None:
            # A slot per modality avoids synchronizing the two clocks on the host.
            times = torch.cat((video_time, audio_timestep.reshape(1)))
            indices[audio_start:] = 1
            if not cached:
                times = torch.cat((times, times.new_tensor([self.text_t, 0.999])))
                indices[:ntext] = 2
                indices[ntext : ntext + nref] = 3
            return times, indices
        if cached:
            return video_time, indices
        row_times = torch.full_like(indices, 0.999, dtype=torch.float32)
        row_times[:ntext] = self.text_t
        row_times[ntext + nref :] = video_time
        return torch.unique(row_times, return_inverse=True)
