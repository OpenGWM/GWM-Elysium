"""Four-step sampling of video chunks with an optional stereo soundtrack."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch

from ..checkpoint import ROPE_MODES, SGF_STEPS
from .av_objectives import audio_times, shift_sigma
from .inference_cache import H3ConditionKVCache
from .layout_types import OmniARLayout


def scale_noise(clean_sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
    """At t=0 the latent is noise, at t=1 it is clean."""
    return (timestep * clean_sample.float() + (1.0 - timestep) * noise.float()).to(clean_sample.dtype)


def predict_clean_sample(x_t: torch.Tensor, velocity: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
    return (x_t.float() + (1.0 - timestep) * velocity.float()).to(x_t.dtype)


def stochastic_schedule(shift, device, final_step_size_scale=1.0, *, steps=SGF_STEPS):
    """Video denoising times followed by a final clean time of one."""
    width = 1.0 / (steps - 1 + max(final_step_size_scale, 1e-4))
    knots = [1.0]
    for _ in range(steps - 1):
        knots.append(knots[-1] - width)
    sigmas = torch.tensor([*knots, 0.0], device=device, dtype=torch.float32)
    return 1.0 - shift_sigma(sigmas, shift)


def random_normal_like(value: torch.Tensor, generator=None) -> torch.Tensor:
    """Honor the generator's device (including reproducible CPU RNG on CUDA)."""
    source_device = value.device if generator is None else generator.device
    return torch.randn(value.shape, generator=generator, device=source_device, dtype=torch.float32).to(
        device=value.device, dtype=value.dtype
    )


@dataclass
class H3RawKVCache:
    """Store pre-RoPE target K/V per layer. The prefix has its own cache."""

    layers: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = field(default_factory=dict)
    window_chunks: int = 6
    _next_chunk: dict[int, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if type(self.window_chunks) is not int or self.window_chunks < 1:
            raise ValueError("window_chunks must be a positive integer")

    def history(self, layer: int, chunk_index: int):
        if chunk_index != self._next_chunk.get(layer, 0):
            raise RuntimeError(f"Out-of-order KV access at layer {layer}, chunk {chunk_index}")
        return self.layers.get(layer, [])

    def commit(self, layer: int, chunk_index: int, key: torch.Tensor, value: torch.Tensor):
        entries = self.history(layer, chunk_index)
        keep = self.window_chunks - 1
        if keep:
            # Views into packed activations would retain the entire prefix.
            entries.append((chunk_index, key.detach().clone(), value.detach().clone()))
            del entries[:-keep]
            self.layers[layer] = entries
        self._next_chunk[layer] = chunk_index + 1


@dataclass(frozen=True)
class SGFAttentionControl:
    """Full target layout plus current chunk metadata, passed as attention_control."""

    layout: OmniARLayout
    chunk_index: int = 0
    cache: H3RawKVCache | None = None
    commit_cache: bool = False
    condition_cache: H3ConditionKVCache | None = None
    rope_mode: str = "native_absolute"

    def __post_init__(self):
        if self.rope_mode not in ROPE_MODES:
            raise ValueError(f"Unknown RoPE mode: {self.rope_mode}")

    @property
    def chunk_rows(self) -> int:
        return self.layout.chunk_row_count(self.chunk_index)

    @property
    def chunk_span(self) -> slice:
        return self.layout.noisy_chunk_span(self.chunk_index)


@torch.no_grad()
def sgf_rollout(
    model,
    prepared,
    noise: torch.Tensor,
    generator=None,
    *,
    video_shift: float = 12.0,
    initial_audio: torch.Tensor | None = None,
    audio_shift: float = 3.0,
    final_step_size_scale: float = 1.0,
    cache_conditions: bool = False,
    rope_mode: str = "native_absolute",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Denoise each chunk four times and commit its final clean prediction to history."""
    layout = prepared.ar_layout
    if noise.shape != prepared.target_shape or noise.shape[2] != layout.num_latent_frames:
        raise ValueError("Video noise must cover the prepared chunks")
    if bool(layout.num_audio_rows) != (initial_audio is not None):
        raise ValueError("Soundtrack noise must match the prepared modalities")

    schedule = stochastic_schedule(video_shift, noise.device, final_step_size_scale)
    frames = layout.chunk_latent_frames
    video = torch.empty_like(noise)
    if initial_audio is not None:
        if initial_audio.shape != (layout.num_audio_rows, prepared.audio_in_channels):
            raise ValueError("Soundtrack noise must cover both channels of each chunk")
        if initial_audio.device != noise.device:
            raise ValueError("Video and audio noise must share a device")
        soundtrack = torch.empty_like(initial_audio)
        audio_schedule = audio_times(schedule, video_shift, audio_shift)

    history = H3RawKVCache(window_chunks=layout.window_chunks)
    finite = torch.ones((), dtype=torch.bool, device=noise.device)
    active = prepared.for_event(-1)
    conditions = H3ConditionKVCache(active.ar_layout) if cache_conditions else None
    for chunk in range(layout.num_chunks):
        # Only the condition keys change at a prompt boundary. Keep the generated history.
        if chunk and layout.event_of_chunk[chunk] != layout.event_of_chunk[chunk - 1]:
            active = prepared.for_event(layout.event_of_chunk[chunk])
            conditions = H3ConditionKVCache(active.ar_layout) if cache_conditions else None
        forward = active.chunk_velocity
        control = SGFAttentionControl(
            active.ar_layout, chunk_index=chunk, cache=history, condition_cache=conditions, rope_mode=rope_mode
        )
        window = slice(chunk * frames, (chunk + 1) * frames)
        current = noise[:, :, window]
        audio = None
        if initial_audio is not None:
            start, stop = layout.audio_chunk_bounds[chunk : chunk + 2]
            rows = slice(2 * start, 2 * stop)
            audio = initial_audio[rows]

        for step, t in enumerate(schedule[:-1]):
            if audio is None:
                velocity = forward(model, current, t, control)
            else:
                audio_t = audio_schedule[step]
                velocity, audio_velocity = forward(model, current, t, control, audio=audio, audio_timestep=audio_t)
                audio = predict_clean_sample(audio, audio_velocity, audio_t)
                finite.logical_and_(torch.isfinite(audio).all())
            current = predict_clean_sample(current, velocity, t)
            finite.logical_and_(torch.isfinite(current).all())
            if step + 1 < SGF_STEPS:
                # Preserve the checkpoint's random sequence: draw video first, then stereo audio.
                current = scale_noise(current, random_normal_like(current, generator), schedule[step + 1])
                if audio is not None:
                    audio = scale_noise(audio, random_normal_like(audio, generator), audio_schedule[step + 1])

        video[:, :, window] = current
        if audio is not None:
            soundtrack[rows] = audio
        if chunk + 1 < layout.num_chunks:
            kwargs = {} if audio is None else {"audio": audio, "audio_timestep": schedule[-1]}
            forward(model, current, schedule[-1], replace(control, commit_cache=True), **kwargs)
        if conditions is not None:
            conditions.release(chunk)

    if not bool(finite):
        raise FloatingPointError("Non-finite SGF prediction")
    return video, soundtrack if initial_audio is not None else None
