"""Checkpoint contracts, adapters and input preparation shared by live and offline inference."""

from collections.abc import Mapping
from pathlib import Path

from .checkpoint import STUDENT_BASE_FILENAME, Checkpoint


def checkpoint_file(path):
    path = Path(path)
    if path.is_dir():
        path = path / "lora_diffusion_pytorch_model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Missing LoRA checkpoint: {path}")
    return path


def load_weight_override(model, path, field):
    """Apply partial weights without replacing missing base tensors."""
    if path is None:
        return
    import torch
    from safetensors.torch import load_file

    source = Path(path)
    state = (
        load_file(str(source))
        if source.suffix == ".safetensors"
        else torch.load(source, map_location="cpu", weights_only=True)
    )
    if isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, Mapping):
        raise TypeError(f"{field} must contain a tensor state_dict")
    expected = model.state_dict()
    unexpected = set(state) - set(expected)
    if unexpected:
        raise ValueError(f"{field} has unexpected checkpoint keys: {sorted(unexpected)}")
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
            raise ValueError(
                f"{field} shape mismatch for {key}: expected {tuple(expected[key].shape)}, "
                f"got {getattr(value, 'shape', type(value).__name__)}"
            )
    model.load_state_dict(state, strict=False)


def student_base_file(checkpoint: Checkpoint):
    """A delta adapter depends on the frozen base shipped alongside it."""
    if not checkpoint.settings.get("student_base_lora_path"):
        return None
    path = checkpoint_file(checkpoint.path).with_name(STUDENT_BASE_FILENAME)
    if not path.is_file():
        raise FileNotFoundError(f"Missing base LoRA required by this adapter: {path}")
    return path


def load_student(checkpoint: Checkpoint, config, dtype):
    """Load the transformer and apply the optional frozen base before the delta."""
    import torch
    from safetensors.torch import load_file

    from gwm_elysium.models.minimax_h3_ar_transformer3d import (
        MiniMaxH3OmniARTransformer3DModel,
    )
    from gwm_elysium.utils.lora_utils import attach_adapter

    saved = checkpoint.settings
    adapter = checkpoint_file(checkpoint.path)
    base = student_base_file(checkpoint)
    model = MiniMaxH3OmniARTransformer3DModel.from_pretrained(
        config.model_path, subfolder="transformer_ref", torch_dtype=dtype, low_cpu_mem_usage=True
    )
    model.requires_grad_(False)
    load_weight_override(model, saved.get("transformer_path"), "transformer_path")
    adapters = []
    if base:
        adapters.append(attach_adapter(model, load_file(str(base)), saved, per_module=True))
    adapters.append(
        attach_adapter(model, load_file(str(adapter)), saved, per_module=saved.get("student_rank_from_lora", False))
    )
    return model.eval(), adapters[0] if len(adapters) == 1 else torch.nn.ModuleList(adapters)


def video_vae_folder(root: Path) -> str:
    return "video_vae" if not (root / "vae").is_dir() and (root / "video_vae").is_dir() else "vae"


def load_vae(root, override=None):
    from gwm_elysium.models.minimax_h3_vae import AutoencoderKLMiniMaxH3

    vae = AutoencoderKLMiniMaxH3.from_pretrained(root, subfolder=video_vae_folder(root), low_cpu_mem_usage=True)
    load_weight_override(vae, override, "vae_path")
    return vae.eval().requires_grad_(False)


def load_conditioner(root, dtype, *, feature_only, device=None):
    """Load Qwen and its matching tokenizer and processor from the same local base."""
    from transformers import (
        Qwen2TokenizerFast,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
    )

    from gwm_elysium.core.qwen_features import configure_feature_only_qwen, linear_patch_embed

    encoder = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            root / "text_encoder",
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
            device_map={"": str(device)} if device is not None else None,
        )
        .eval()
        .requires_grad_(False)
    )
    linear_patch_embed(encoder)
    if feature_only:
        configure_feature_only_qwen(encoder)
    tokenizer = Qwen2TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
    processor = Qwen3VLProcessor.from_pretrained(root / "processor", local_files_only=True)
    return encoder, tokenizer, processor
