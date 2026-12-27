"""Read the four-step audio-video checkpoint without importing PyTorch."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

SGF_STEPS = 4
ROPE_MODES = ("native_absolute", "sliding_local")
VIDEO_CONDITIONING_VERSION = "chunk-causal-v1"
TEXT_EVENT_ENCODINGS = ("suffix", "standalone")
TEXT_EVENT_POSITION_VERSION = "interleaved-rope-v1"
STUDENT_BASE_FILENAME = "lora_student_base.safetensors"


@dataclass(frozen=True)
class InferenceConfig:
    """Resolved inputs for one model, independent of the training command."""

    model_path: Path
    rope_mode: str
    data_processing: dict
    chunk_latent_frames: int
    window_chunks: int
    ref_image_short_edge: int
    ref_image_max_pixels: int
    first_frame_reference_geometry: str
    qwen_feature_only: bool
    qwen_chunk_presentation: str
    text_event_encoding: str
    max_packed_tokens: int
    max_reference_tokens: int


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    settings: dict
    config: dict

    @property
    def chunk(self) -> int:
        return self.settings["chunk_latent_frames"]

    @classmethod
    def read(cls, path: str | Path) -> Checkpoint:
        """Check the model family and clocks before opening any weights or sending media."""
        # Keep snapshot symlinks next to their JSON files instead of following them into the blob store.
        path = Path(path).expanduser().absolute()
        folder = path.parent if path.is_file() else path
        settings = json.loads((folder / "resolved_args.json").read_text(encoding="utf-8"))
        config = json.loads((folder / "omni_config.json").read_text(encoding="utf-8"))
        ar = config.get("ar", {})
        if config.get("audio") is not True or config.get("camera", False) is not False:
            raise ValueError("Expected an audio-video checkpoint with camera conditioning disabled")
        if settings.get("train_mode") != "sgf" or ar.get("train_mode", config.get("train_mode", "sgf")) != "sgf":
            raise ValueError("Expected a four-step autoregressive SGF checkpoint")
        if any(meta.get("num_denoising_steps", SGF_STEPS) != SGF_STEPS for meta in (settings, ar)):
            raise ValueError("Only four denoising steps per chunk are supported")
        if settings.get("sgf_variant", "sgf") != "sgf" or settings.get("use_peft_lora"):
            raise ValueError("Expected a standard Kohya adapter")
        if settings.get("video_conditioning_version") != VIDEO_CONDITIONING_VERSION:
            raise ValueError(f"Expected video conditioning version {VIDEO_CONDITIONING_VERSION}")
        for name in ("chunk_latent_frames", "window_chunks"):
            value = settings.get(name)
            if type(value) is not int or value < 1 or ar.get(name, value) != value:
                raise ValueError(f"Expected matching positive {name} in both checkpoint files")
        if any(meta.get("audio_ar_layout_version", 1) != 1 for meta in (settings, ar)):
            raise ValueError("Expected stereo audio layout version 1")
        required = {"target_name", "ref_image_short_edge", "ref_image_max_pixels"}
        if missing := required.difference(settings):
            raise ValueError(f"Missing checkpoint settings: {sorted(missing)}")
        geometry = config.get("reference_geometry", {})
        processing = config.get("data_processing", {})
        # A mismatch changes rotary coordinates, time stepping or the input canvas.
        for section, key, default in (
            (ar, "student_rope_mode", "native_absolute"),
            (ar, "sgf_final_step_size_scale", 1.0),
            (geometry, "first_frame_reference_geometry", "reference"),
        ):
            if section.get(key, default) != settings.get(key, default):
                raise ValueError(f"Checkpoint files disagree on {key}")
        for field, default in (("video_resolution_mode", "bucket"), ("video_max_pixels", 768 * 1344)):
            if field in settings and settings[field] != processing.get(field, default):
                raise ValueError(f"Checkpoint files disagree on {field}")

        rope = settings.get("student_rope_mode", "native_absolute")
        scale = settings.get("sgf_final_step_size_scale", 1.0)
        if rope not in ROPE_MODES:
            raise ValueError(f"Unknown RoPE mode {rope!r}")
        if type(scale) not in (int, float) or not 0 < scale <= 1:
            raise ValueError("SGF final step scale must be in (0, 1]")
        if geometry.get("first_frame_reference_geometry", "reference") not in ("reference", "target"):
            raise ValueError("Unknown first-frame reference geometry")

        # The causal text input is always clean, including for older metadata snapshots.
        return cls(path, {**settings, "text_timestep": 0.0}, config)

    def validate_events(self, *, video=False):
        """Timed prompts require event training on the same positional grid."""
        settings = self.settings
        if settings.get("text_events_trained") is not True:
            raise ValueError("Offline timed prompts are disabled for this checkpoint. Omit --event to render a clip.")
        if settings.get("text_event_position_version") != TEXT_EVENT_POSITION_VERSION:
            raise ValueError(f"Timed prompts need position format {TEXT_EVENT_POSITION_VERSION}")
        if settings.get("text_event_encoding") not in TEXT_EVENT_ENCODINGS:
            raise ValueError(f"Expected a prompt encoding from {TEXT_EVENT_ENCODINGS}")
        if video and settings.get("qwen_chunk_presentation") != "video_only":
            raise ValueError("Timed prompts with video input require qwen_chunk_presentation='video_only'")

    def resolve(self, model_dir=None, *, max_packed_tokens=None, max_reference_tokens=None) -> InferenceConfig:
        """Only resolve local weights when actually loading the model."""
        saved = self.settings
        root = model_dir or os.environ.get("GWM_MODEL_ROOT") or saved.get("pretrained_model_name_or_path")
        if not root:
            raise ValueError("Provide --model-dir or set GWM_MODEL_ROOT")
        for field in ("transformer_path", "vae_path"):
            value = saved.get(field)
            if value is not None and not Path(value).is_file():
                raise FileNotFoundError(f"Missing {field} override: {value}")

        if max_packed_tokens is None:
            max_packed_tokens = saved.get("max_packed_tokens") or int(self.config.get("max_packed_tokens", 131072))
        if max_reference_tokens is None:
            max_reference_tokens = int(self.config.get("max_reference_tokens", 65536))
        if min(max_packed_tokens, max_reference_tokens) < 1:
            raise ValueError("Token limits must be positive")

        return InferenceConfig(
            model_path=Path(root).expanduser().resolve(),
            rope_mode=saved.get("student_rope_mode", "native_absolute"),
            data_processing=self.config.get("data_processing", {}),
            chunk_latent_frames=self.chunk,
            window_chunks=saved["window_chunks"],
            ref_image_short_edge=saved["ref_image_short_edge"],
            ref_image_max_pixels=saved["ref_image_max_pixels"],
            first_frame_reference_geometry=saved.get("first_frame_reference_geometry", "reference"),
            qwen_feature_only=saved.get("qwen_feature_only", False),
            qwen_chunk_presentation=saved.get("qwen_chunk_presentation", "full"),
            text_event_encoding=saved.get("text_event_encoding", "suffix"),
            max_packed_tokens=max_packed_tokens,
            max_reference_tokens=max_reference_tokens,
        )
