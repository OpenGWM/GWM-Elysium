"""Extract the Qwen decoder feature used by H3, before the final layer norm."""

import contextlib

import torch

from gwm_elysium.pipeline.constants import MINIMAX_H3_TEXT_ENCODER_LAYER


def configure_feature_only_qwen(encoder, layer_index=MINIMAX_H3_TEXT_ENCODER_LAYER):
    """Trim the frozen conditioner before moving it to a device."""
    language = encoder.model.language_model
    if not 0 < layer_index < len(language.layers):
        raise ValueError(f"Qwen needs an intermediate decoder layer at index {layer_index}")
    language.layers = language.layers[:layer_index]


def linear_patch_embed(encoder, version=torch.__version__):
    """Replace the vision patch Conv3d by the equivalent matrix product on PyTorch 2.9.

    Its kernel equals its stride, so every patch is an independent dot product.
    PyTorch 2.9 runs it on a slow fallback path (pytorch/pytorch#174051). BF16
    rounding differs slightly, so other versions keep the original module.
    """
    if not version.startswith("2.9."):
        return encoder
    embed = encoder.model.visual.patch_embed
    conv = embed.proj
    if conv.kernel_size != conv.stride or conv.groups != 1 or any(conv.padding) or set(conv.dilation) != {1}:
        return encoder

    def forward(pixels):
        weight = conv.weight.flatten(1)
        return torch.nn.functional.linear(pixels.to(weight.dtype).view(-1, weight.shape[1]), weight, conv.bias)

    embed.forward = forward
    return encoder


@torch.no_grad()
def selected_qwen_feature(encoder, encoder_kwargs, layer_index=MINIMAX_H3_TEXT_ENCODER_LAYER):
    """Capture the same decoder output in both the full and trimmed models.

    Asking the trimmed model for hidden_states[-1] would return its normalized
    output. A hook also avoids retaining every intermediate hidden state.
    """
    layer = encoder.model.language_model.layers[layer_index - 1]
    captured = []

    def capture(_module, _inputs, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    handle = layer.register_forward_hook(capture)
    try:
        encoder.model(**encoder_kwargs, output_hidden_states=False, use_cache=False)
    finally:
        handle.remove()
    (feature,) = captured
    return feature


def place_feature_only_qwen(encoder, device):
    """The vocabulary projection is only needed when generating text."""
    encoder.model.to(device)
    encoder.lm_head.to("cpu")
    return encoder


@contextlib.contextmanager
def offload_scope(module: torch.nn.Module):
    """Run the offload hooks for calls that bypass the root module forward method."""
    hook = getattr(module, "_hf_hook", None)
    if hook is None or not hasattr(hook, "pre_forward"):
        yield
        return
    hook.pre_forward(module)
    try:
        yield
    finally:
        # `ModelHook.post_forward` takes the forward output it would hand back; the scoped call bypassed `forward`,
        # so there is none.
        hook.post_forward(module, None)
