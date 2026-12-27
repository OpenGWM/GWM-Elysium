"""Map original MiniMax-H3 parameters to Diffusers module names and layouts."""

import torch

# `MiniMaxH3Transformer3DModel` argument names. The original config uses the sglang-native names listed in the
# comments; everything else in the original config (`adaln_out_features`, `final_adaln_out_features`) is derived.
MINIMAX_H3_TRANSFORMER_CONFIG = {
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "hidden_size": 5376,
    "num_layers": 50,
    "num_refiner_layers": 2,  # token_refiner_num_layers
    "ffn_dim": 14336,  # ffn_hidden_size
    "in_channels": 24,  # latents_dim
    "audio_in_channels": 32,  # audio_latents_dim
    "patch_size": [1, 2, 2],
    "text_dim": 5120,
    "freq_dim": 256,  # timestep_input_dim
    "time_embed_hidden_dim": 5376,  # time_embed_hidden_size
    "time_embed_dim": 2688,
    "rope_freq_dim": 16,  # rope_inv_freq_len
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "qk_norm_eps": 1e-05,
    "final_norm_eps": 1e-05,
}

# MiniMax-H3 ships a mixed-precision checkpoint. These *original* keys are float32; everything else is bfloat16 —
# including the AdaLN projections.
MINIMAX_H3_FP32_SOURCE_PREFIXES = (
    "video_patch_proj.",
    "audio_patch_proj.",
    "time_embedder.",
    "final_layer.video_out.",
    "final_layer.audio_out.",
)

# `AutoencoderKLMiniMaxH3` argument names, field-for-field equal to `video_vae/source/config.json`.
MINIMAX_H3_VIDEO_VAE_CONFIG = {
    "in_channels": 3,
    "out_channels": 3,  # out_ch
    "latent_channels": 24,  # z_channels == embed_dim
    "block_out_channels": [128, 256, 256, 512, 512, 1024],  # ch * ch_mult
    "layers_per_block": 2,  # num_res_blocks
    "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],  # space_down
    "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],  # time_down
    "norm_num_groups": 32,
    "norm_eps": 1e-06,
    "spatial_padding_mode": "reflect",  # padding_mode
    "decoder_num_layers": 36,  # vit_decoder_kwargs.num_layers
    "decoder_num_attention_heads": 32,  # vit_decoder_kwargs.heads
    "decoder_attention_head_dim": 64,  # vit_decoder_kwargs.dim_head
    "decoder_num_register_tokens": 4,  # ViT3DDecoder default
    "decoder_ffn_mult": 4,  # FeedForward default
    "decoder_rope_theta": 100.0,  # vit_decoder_kwargs.rope_theta
    "decoder_rope_dim_ratio": 0.75,  # vit_decoder_kwargs.rope_dim_ratio
    "decoder_norm_eps": 1e-05,  # ViT3DDecoder eps
    "clip_length": 17,  # video_vae/config.json vae_clip_length
    "token_drop": 3,  # video_vae/config.json vae_token_drop
}

# Not present in `audio_vae/metadata.json`: the reference implementation hardcodes these in its DAC audio VAE and
# its attention projection, keyed off the sample rate.
MINIMAX_H3_AUDIO_VAE_FIXED_CONFIG = {
    "num_attention_heads": 8,
    "resblock_kernel_sizes": [3, 7, 11],
    "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
}


_TRANSFORMER_NAMES = {
    "time_embedder.proj_in.": "time_embedder.linear_1.",
    "time_embedder.proj_out.": "time_embedder.linear_2.",
    "video_patch_proj.": "proj_in.",
    "audio_patch_proj.": "audio_proj_in.",
    "condition_proj.": "context_embedder.",
    "final_layer.norm.": "norm_out.norm.",
    "final_layer.adaln_proj.linear.": "norm_out.linear.",
    "final_layer.video_out.": "proj_out.",
    "final_layer.audio_out.": "audio_proj_out.",
    ".attn.q_norm.": ".attn.norm_q.",
    ".attn.k_norm.": ".attn.norm_k.",
    ".attn.out_proj.": ".attn.to_out.0.",
    ".mlp.fc1.": ".ff.net.0.proj.",
    ".mlp.fc2.": ".ff.net.2.",
}


def _split_heads(tensor, heads, width):
    """Unpack [head, qkv, channel, ...] once for both video biases and projection weights."""
    grouped = tensor.unflatten(0, (heads, 3, width))
    return [part.flatten(0, 1).contiguous() for part in grouped.unbind(1)]


def _swiglu(tensor):
    # The native projection stores [gate, value]. Diffusers expects [value, gate].
    gate, value = tensor.chunk(2)
    return torch.cat((value, gate))


def convert_transformer_key(source_key, tensor, config):
    """Convert an original transformer tensor, including the interleaved QKV format."""
    if source_key == "rope.inv_freq":
        return []  # Recomputed from the RoPE configuration.

    key = source_key
    if key.startswith("token_refiner.blocks."):
        key = key.replace("token_refiner.blocks.", "token_refiner.refiner_blocks.", 1)
    elif key.startswith("blocks."):
        key = key.replace("blocks.", "transformer_blocks.", 1)
    for source, target in _TRANSFORMER_NAMES.items():
        key = key.replace(source, target)

    if key.endswith(".attn.qkv_proj.weight"):
        parts = _split_heads(tensor, config["num_attention_heads"], config["attention_head_dim"])
        return [(key.replace("qkv_proj", f"to_{name}"), part) for name, part in zip("qkv", parts, strict=True)]
    if source_key.endswith(".mlp.fc1.weight"):
        tensor = _swiglu(tensor)
    return [(key, tensor)]


def rename_video_vae_key(source_key):
    """Rename one original video-VAE key onto its target module path (no tensor transform)."""
    target_key = source_key
    if target_key.startswith("encoder.down."):
        level, rest = target_key[len("encoder.down.") :].split(".", 1)
        rest = rest.replace("block.", "resnets.", 1).replace("nin_shortcut.", "conv_shortcut.", 1)
        rest = rest.replace("downsample.", "downsamplers.0.", 1)
        target_key = f"encoder.down_blocks.{level}.{rest}"
    target_key = target_key.replace("decoder.x_embedder.", "decoder.proj_in.")
    target_key = target_key.replace(".attn.to_out.", ".attn.to_out.0.")
    target_key = target_key.replace(".ff.w1.", ".ff.net.0.proj.")
    target_key = target_key.replace(".ff.w2.", ".ff.net.2.")
    return target_key


def convert_video_vae_key(source_key, tensor, config):
    """Convert native CNN blocks and the ViT decoder's projections."""
    if source_key == "decoder.mask_token":
        return []  # Never consumed by the decoder.
    if ".attn.to_qkv." in source_key:
        parts = _split_heads(tensor, config["decoder_num_attention_heads"], config["decoder_attention_head_dim"])
        return [(source_key.replace("to_qkv", f"to_{name}"), part) for name, part in zip("qkv", parts, strict=True)]
    if ".ff.w1." in source_key:
        tensor = _swiglu(tensor)
    return [(rename_video_vae_key(source_key), tensor)]
