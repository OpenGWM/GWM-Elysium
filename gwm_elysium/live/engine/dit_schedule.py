"""Precompute joint video/audio clocks and per-block AdaLN tables before serving."""

from __future__ import annotations

from itertools import product

import torch
import torch.distributed as dist

from gwm_elysium.core.ar.av_objectives import audio_times
from gwm_elysium.core.ar.sgf import stochastic_schedule
from gwm_elysium.core.checkpoint import SGF_STEPS

from .dit_worker import DT

FIRST_CHUNK_STEPS = 8


def supported_shifts(args, low_vram=False):
    shifts = {10.0, 12.0} if low_vram else {5.0, 8.0, 10.0, 12.0}
    return sorted(shifts | {args.video_shift}), sorted({3.0, args.audio_shift})


class ScheduleTables:
    """Project the available video/audio clocks once, then release the AdaLN layers."""

    def __init__(self, model, device, saved, args, *, low_vram=False, group=None, leader=0):
        self.model, self.blocks, self.dev = model, model.transformer_blocks, device
        self.text_t = saved["text_timestep"]
        self.valid_video_shifts, self.valid_audio_shifts = supported_shifts(args, low_vram)
        self._schedules = {}
        self.tab_cache = {}
        self.pair_cache = {}
        self.project(saved.get("sgf_final_step_size_scale", 1.0), group if low_vram else None, leader)

    def schedule(self, video_shift, audio_shift, audio_enabled, *, steps=SGF_STEPS):
        video, audio = self._schedules[steps, video_shift, audio_shift]
        return video, audio if audio_enabled else video

    def conditioning(self, tags, n_text, *, with_media=True):
        text = round(self.text_t, 6)
        if not with_media:
            return self.tab_cache[(text,)][1], tags
        times = tuple(sorted({text, 0.999}))
        index = torch.full_like(tags, times.index(0.999), dtype=torch.long)
        index[:n_text] = times.index(text)
        return self.tab_cache[times][1], index * 3 + tags

    @torch.no_grad()
    def project(self, final_scale, group, leader):
        needed_pairs = {(1.0, 1.0)}
        for steps, video_shift in product((SGF_STEPS, FIRST_CHUNK_STEPS), self.valid_video_shifts):
            clock = stochastic_schedule(video_shift, self.dev, final_scale, steps=steps)[:-1].cpu()
            video = clock.tolist()
            needed_pairs.update((round(tv, 6), round(tv, 6)) for tv in video)
            for audio_shift in self.valid_audio_shifts:
                audio = audio_times(clock, video_shift, audio_shift).tolist()
                self._schedules[steps, video_shift, audio_shift] = video, audio
                needed_pairs.update((round(tv, 6), round(ta, 6)) for tv, ta in zip(video, audio, strict=True))

        text = round(self.text_t, 6)
        conditioning = [(text,), tuple(sorted({text, 0.999}))]
        times = list(dict.fromkeys([*conditioning, *sorted(needed_pairs)]))
        embeddings = {
            key: self.model._time_condition(torch.tensor(key, dtype=torch.float32, device=self.dev)).to(DT)
            for key in times
        }

        # On small GPUs the leader streams one projection from CPU at a time.
        # Followers only need the resulting lookup tables.
        projected = {key: [] for key in times}
        local = group is None or dist.get_rank() == leader
        for block in self.blocks:
            if local:
                projection = block.adaln_proj.to(self.dev)
                for key, embedding in embeddings.items():
                    projected[key].append(torch.stack(projection(embedding)))
                del projection
            block.adaln_proj = None

        for key in times:
            if local:
                table = torch.stack(projected.pop(key))
            else:
                table = torch.empty(
                    len(self.blocks), 6, 3 * len(key), self.model.proj_in.out_features, dtype=DT, device=self.dev
                )
            if group is not None:
                dist.broadcast(table, src=leader, group=group)
            if key in conditioning:
                self.tab_cache[key] = embeddings[key], [tuple(row.unbind()) for row in table]
            if key in needed_pairs:
                self.pair_cache[key] = embeddings[key], table

    def pair_time(self, tv: float, ta: float):
        return self.pair_cache[round(tv, 6), round(ta, 6)]
