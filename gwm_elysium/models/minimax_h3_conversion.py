"""Load converted Diffusers directories or stream original MiniMax-H3 partitions."""

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import logging
from safetensors import safe_open

from .checkpoint_layout import (
    MINIMAX_H3_AUDIO_VAE_FIXED_CONFIG,
    MINIMAX_H3_FP32_SOURCE_PREFIXES,
    MINIMAX_H3_TRANSFORMER_CONFIG,
    MINIMAX_H3_VIDEO_VAE_CONFIG,
    convert_transformer_key,
    convert_video_vae_key,
)

logger = logging.get_logger(__name__)


class H3Model(ModelMixin, ABC):
    """Keep VAE weights and selected transformer projections in float32."""

    @classmethod
    @abstractmethod
    def from_pretrained_original(cls, checkpoint_path, torch_dtype=None, device=None):
        """Construct this component directly from a native checkpoint."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, **kwargs):
        path = pretrained_model_name_or_path
        dtype = kwargs.pop("dtype", None)
        dtype = kwargs.pop("torch_dtype", None) or dtype
        if path is not None and is_raw_minimax_h3_format(path):
            kwargs.pop("subfolder", None)
            kwargs.pop("low_cpu_mem_usage", None)
            return cls.from_pretrained_original(path, torch_dtype=dtype, **kwargs)

        model = super().from_pretrained(path, torch_dtype=dtype, **kwargs)
        # Diffusers may round pinned parameters to bfloat16 at load time.
        if dtype not in (None, torch.float32) and cls._keep_in_fp32_modules:
            restore_fp32_modules(model, path, kwargs.get("subfolder"))
        return model


def assign_tensor(model, key, tensor):
    """Materialize a parameter or buffer on a model created on the meta device."""
    path, _, name = key.rpartition(".")
    module = model.get_submodule(path)
    if name in module._buffers:
        module._buffers[name] = tensor
    else:
        param = module._parameters[name]
        module._parameters[name] = torch.nn.Parameter(tensor, requires_grad=param.requires_grad)


def restore_fp32_modules(model, pretrained_model_name_or_path, subfolder=None):
    """Reload directly from disk to avoid expanding already-rounded bfloat16 values."""
    directory = Path(pretrained_model_name_or_path) / (subfolder or "")
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        logger.warning(f"No local safetensors in {directory}. Pinned modules keep the requested dtype.")
        return

    state = model.state_dict()
    patterns = model._keep_in_fp32_modules
    for shard in shards:
        with safe_open(shard, framework="pt") as reader:
            keys = reader.keys()
            for key in keys:
                if key in state and any(pattern in key for pattern in patterns):
                    tensor = reader.get_tensor(key)
                    if tensor.is_floating_point():
                        assign_tensor(model, key, tensor.to(device=state[key].device, dtype=torch.float32))


def is_raw_minimax_h3_format(path):
    """Check the scheduler marker or, for older partitions, native transformer keys."""
    root = Path(path)
    index = root / "model_index.json"
    if index.is_file() and "_minimax_h3" in json.loads(index.read_text()):
        return True
    shards = sorted((root / "transformer").glob("*.safetensors"))
    if not shards:
        return False
    with safe_open(shards[0], framework="pt") as reader:
        keys = reader.keys()
        return any(key.startswith("video_patch_proj.") or ".attn.qkv_proj." in key for key in keys)


def read_original_sigma_shifts(checkpoint_path):
    return json.loads((Path(checkpoint_path) / "model_index.json").read_text())["_minimax_h3"]["sigma_shift_scales"]


def read_original_video_vae_wrapper_config(checkpoint_path):
    return json.loads((Path(checkpoint_path) / "video_vae/config.json").read_text())


def original_video_vae_weights_path(checkpoint_path):
    cfg = read_original_video_vae_wrapper_config(checkpoint_path)
    return os.fspath(Path(checkpoint_path) / "video_vae" / cfg["source_path"] / cfg["source_safetensors_path"])


def get_audio_vae_config(checkpoint_path):
    """Build the `AutoencoderKLMiniMaxH3Audio` config from the original audio-VAE metadata.

    `audio_vae/metadata.json` carries the constructor kwargs the checkpoint was built with, and
    `audio_vae/config.json` carries the per-channel `latents_mean` / `latents_std`. The two are cross-checked here
    because they duplicate the latent width and the sample rate.
    """
    source_dir = os.path.join(checkpoint_path, "audio_vae")
    with open(os.path.join(source_dir, "metadata.json")) as f:
        kwargs = json.load(f)["metadata"]["kwargs"]
    with open(os.path.join(source_dir, "config.json")) as f:
        wrapper_config = json.load(f)

    if kwargs["decoder_type"] != "bigvgan":
        raise ValueError(f"Only the BigVGAN decoder is supported, got {kwargs['decoder_type']!r}.")
    if not kwargs["attn_proj"]:
        raise ValueError("The audio VAE is expected to carry the causal-attention latent projection.")
    latent_channels = kwargs["vae_latent_channels"]
    if wrapper_config["latent_channels"] != latent_channels:
        raise ValueError(
            f"latent width disagreement: metadata.json says {latent_channels}, "
            f"config.json says {wrapper_config['latent_channels']}."
        )
    if wrapper_config["sample_rate"] != kwargs["sample_rate"]:
        raise ValueError(
            f"sample rate disagreement: metadata.json says {kwargs['sample_rate']}, "
            f"config.json says {wrapper_config['sample_rate']}."
        )
    for key in ("latents_mean", "latents_std"):
        if len(wrapper_config[key]) != latent_channels:
            raise KeyError(f"{source_dir}/config.json `{key}` does not have {latent_channels} entries.")

    return {
        "encoder_dim": kwargs["encoder_dim"],
        "encoder_rates": kwargs["encoder_rates"],
        "latent_dim": kwargs["latent_dim"],
        "latent_channels": latent_channels,
        "decoder_dim": kwargs["decoder_dim"],
        "decoder_rates": kwargs["decoder_rates"],
        # The reference's two hardcoded BigVGAN tables (16 kHz and 32 kHz) both pair rate `u` with kernel `2u` for
        # even `u` and `2u - 1` for odd `u`, i.e. [5, 5, 2, ...] -> [9, 9, 4, ...].
        "decoder_kernel_sizes": [2 * rate - (rate % 2) for rate in kwargs["decoder_rates"]],
        **MINIMAX_H3_AUDIO_VAE_FIXED_CONFIG,
        # Renamed from the original `sample_rate` to the diffusers audio convention.
        "sampling_rate": kwargs["sample_rate"],
        "latents_mean": wrapper_config["latents_mean"],
        "latents_std": wrapper_config["latents_std"],
    }


def _read_shards(paths):
    for path in paths:
        with safe_open(path, framework="pt") as reader:
            keys = reader.keys()
            for key in keys:
                yield key, reader.get_tensor(key)


def iter_original_transformer_tensors(checkpoint_path, config=None, torch_dtype=None):
    """Convert one tensor at a time, preserving full precision for the checkpoint's FP32 projections."""
    config = config or MINIMAX_H3_TRANSFORMER_CONFIG
    directory = Path(checkpoint_path) / "transformer"
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards under {directory}")

    for key, tensor in _read_shards(shards):
        fp32 = key.startswith(MINIMAX_H3_FP32_SOURCE_PREFIXES)
        expected = torch.float32 if fp32 else torch.bfloat16
        if key != "rope.inv_freq" and tensor.dtype != expected:
            raise ValueError(f"{key}: expected {expected}, got {tensor.dtype}")
        for name, value in convert_transformer_key(key, tensor, config):
            if not fp32 and torch_dtype is not None:
                value = value.to(torch_dtype)
            yield name, value


def _vae_tensors(path):
    for key, tensor in _read_shards([path]):
        if tensor.dtype != torch.float32:
            raise ValueError(f"{key}: expected float32, got {tensor.dtype}")
        yield key, tensor


def iter_original_video_vae_tensors(checkpoint_path, config=None):
    config = config or MINIMAX_H3_VIDEO_VAE_CONFIG
    for key, tensor in _vae_tensors(original_video_vae_weights_path(checkpoint_path)):
        yield from convert_video_vae_key(key, tensor, config)


def load_original_audio_vae_state_dict(checkpoint_path):
    return dict(_vae_tensors(Path(checkpoint_path) / "audio_vae/model.safetensors"))


def assign_original_tensors(model, tensors):
    """Check against the actual model once, including shapes, before replacing each meta tensor."""
    pending = model.state_dict()
    for key, tensor in tensors:
        expected = pending.pop(key, None)
        if expected is None:
            raise KeyError(f"Unexpected or duplicate checkpoint tensor {key}")
        if tensor.shape != expected.shape:
            raise ValueError(f"{key}: expected {tuple(expected.shape)}, got {tuple(tensor.shape)}")
        assign_tensor(model, key, tensor)
    if pending:
        raise KeyError(f"Missing {len(pending)} checkpoint tensors, including {next(iter(pending))}")
    return model
