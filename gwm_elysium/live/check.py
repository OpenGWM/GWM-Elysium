"""Check local H3 model files, CUDA and live audio-video codecs."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

from .options import HOST_GPUS, gpus_per_node


def check_weights(folder: Path, *, native=False):
    """A sharded download must include every file listed in its weight index."""
    suffixes = (".safetensors",) if native else (".safetensors", ".bin")
    if not any(p.is_file() and p.suffix in suffixes for p in folder.glob("*")):
        raise FileNotFoundError(f"Missing model weights in {folder}")
    for index in folder.glob("*.index.json"):
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        for shard in sorted(shards):
            if not (folder / shard).is_file():
                raise FileNotFoundError(f"Missing weight shard {folder / shard} listed in {index.name}")


def check_native(root: Path):
    from gwm_elysium.models.checkpoint_layout import MINIMAX_H3_VIDEO_VAE_CONFIG
    from gwm_elysium.models.minimax_h3_conversion import (
        get_audio_vae_config,
        original_video_vae_weights_path,
        read_original_video_vae_wrapper_config,
    )

    check_weights(root / "transformer", native=True)
    video = read_original_video_vae_wrapper_config(root)
    channels = MINIMAX_H3_VIDEO_VAE_CONFIG["latent_channels"]
    for field in ("latents_mean", "latents_std"):
        if len(video.get(field, ())) != channels:
            raise ValueError(f"{root / 'video_vae/config.json'} requires {channels} values for {field}")
    for path in (Path(original_video_vae_weights_path(root)), root / "audio_vae/model.safetensors"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw weights: {path}")
    return get_audio_vae_config(root)


def check_adapter(path: Path, settings: dict):
    """Read the safetensors header only, catching incomplete downloads and Git LFS pointers."""
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt") as weights:
            keys = set(weights.keys())
            down = [name for name in keys if name.endswith(".lora_down.weight")]
            if not down or any(name.replace(".lora_down.", ".lora_up.") not in keys for name in down):
                raise ValueError(f"Expected complete Kohya LoRA projections in {path}")
            ranks = {weights.get_slice(name).get_shape()[0] for name in down}
    except SafetensorError as exc:
        raise ValueError(f"Cannot read adapter header in {path}: {exc}") from exc
    expected = settings.get("expected_lora_modules")
    if expected is not None and len(down) != expected:
        raise ValueError(f"Expected {expected} LoRA modules, found {len(down)}")
    rank = settings.get("rank")
    if rank is not None and not settings.get("student_rank_from_lora") and ranks != {rank}:
        raise ValueError(f"Expected LoRA rank {rank}, found {sorted(ranks)}")
    print(f"  [OK     ] {len(down)} LoRA modules, ranks={sorted(ranks)}")


def check_models(model_dir: str, checkpoint: str) -> None:
    """Check local files and metadata without allocating the model or requiring a GPU."""
    from gwm_elysium.core.loader import checkpoint_file, video_vae_folder
    from gwm_elysium.core.media_io import AUDIO_SAMPLE_RATE
    from gwm_elysium.live.engine.dit_weights import resolve_contract
    from gwm_elysium.models.minimax_h3_conversion import is_raw_minimax_h3_format
    from gwm_elysium.utils.scheduler import MiniMaxH3Scheduler

    adapter, config = resolve_contract(model_dir, checkpoint)
    check_adapter(checkpoint_file(adapter.path), adapter.settings)
    root = config.model_path
    raw = is_raw_minimax_h3_format(root)
    for name in ("tokenizer", "processor"):
        folder = root / name
        if not folder.is_dir() or not any(folder.iterdir()):
            raise FileNotFoundError(f"Missing or empty model component: {folder}")
    components = ["text_encoder"] if raw else ["text_encoder", "transformer_ref", video_vae_folder(root), "audio_vae"]
    for name in components:
        folder = root / name
        if not (folder / "config.json").is_file():
            raise FileNotFoundError(f"Missing model configuration: {folder / 'config.json'}")
        check_weights(folder)
    audio = check_native(root) if raw else json.loads((root / "audio_vae/config.json").read_text(encoding="utf-8"))
    if audio.get("sampling_rate", AUDIO_SAMPLE_RATE) != AUDIO_SAMPLE_RATE:
        raise ValueError(f"Expected a {AUDIO_SAMPLE_RATE} Hz audio VAE in {root / 'audio_vae'}")
    video_shift = MiniMaxH3Scheduler.from_pretrained(root).shift
    audio_shift = MiniMaxH3Scheduler.from_pretrained(root, "audio_scheduler").shift
    print(
        f"  [OK     ] AV SGF, RoPE={config.rope_mode}, "
        f"last step scale={adapter.settings.get('sgf_final_step_size_scale', 1.0)}, "
        f"latents per chunk={adapter.chunk}, video/audio shifts={video_shift}/{audio_shift}"
    )


def check_codecs():
    """Exercise the same container and codec configuration as an actual session."""
    import av
    import numpy as np

    from gwm_elysium.core.media_io import AUDIO_SAMPLE_RATE

    from .engine.audio_stream import (
        CHUNK_PIXEL_FRAMES,
        AVFmp4Sink,
        target_chunk_audio_samples,
    )

    sink = AVFmp4Sink(64, 64)
    try:
        sink.push_chunk(
            np.zeros((CHUNK_PIXEL_FRAMES, 64, 64, 3), dtype=np.uint8),
            np.zeros((2, target_chunk_audio_samples(0)), dtype=np.float32),
        )
    finally:
        sink.close()
    data, _, _ = sink.read_from(0)
    with av.open(io.BytesIO(data), mode="r") as clip:
        video = next(clip.decode(video=0), None)
    with av.open(io.BytesIO(data), mode="r") as clip:
        audio = next(clip.decode(audio=0), None)
    if video is None or (video.width, video.height) != (64, 64):
        raise ValueError("H.264 test failed to decode a frame")
    if not audio or not audio.samples or audio.sample_rate != AUDIO_SAMPLE_RATE or len(audio.layout.channels) != 2:
        raise ValueError("AAC test failed to decode 32 kHz stereo audio")
    print(f"  [OK     ] PyAV {av.__version__} (H.264 + stereo AAC fMP4, {len(data)} bytes)")


def check_gpus(world, nodes, require_fa3):
    """Use the worker's real kernel probes. Validate live capacity when a topology is supplied."""
    import torch

    from .engine.dit_backends import probe_attention, probe_fp8_scaled_mm, validate_device

    count = torch.cuda.device_count()
    print(f"  PyTorch {torch.__version__}, visible GPUs: {count}")
    if count == 0:
        raise RuntimeError("No CUDA GPU detected")
    if world is not None:
        local = gpus_per_node(world, nodes)
        if local > count:
            raise ValueError("Check CUDA_VISIBLE_DEVICES for the requested GPU count.")
        count = local
    for i in range(count):
        device = torch.device("cuda", i)
        props = torch.cuda.get_device_properties(device)
        memory = props.total_memory / 2**30
        sm = props.major, props.minor
        backend = probe_attention(device)
        print(f"  GPU {i}: {props.name}, {memory:.1f} GiB, SM{props.major}{props.minor}, {backend}")
        graphs = backend in ("fa3", "fa2_kvcache")
        print(f"    Live DiT graphs: {'supported' if graphs else 'disabled (no KV-cache kernel)'}")
        if require_fa3 and backend != "fa3":
            raise RuntimeError(f"GPU {i} needs FlashAttention 3 with KV-cache support for --require-fa3")
        if world is None:
            continue
        fp8 = probe_fp8_scaled_mm(device)
        validate_device(sm, memory, fp8, single_gpu=world == 1)
        print("    Row-wise FP8 supported" if fp8 else "    BF16 fallback")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="gwm-elysium check", description="Verify GWM-Elysium-v1 model weights, codecs, and GPU environment."
    )
    p.add_argument("--model-dir", required=True, help="Path to MiniMax-H3 Ref2VA base model directory")
    p.add_argument(
        "--checkpoint", "--ckpt", dest="ckpt", required=True, help="Path to four-step AV checkpoint directory"
    )
    p.add_argument("--taeh3-model", default="", help="Optional path to taeh3.safetensors")
    p.add_argument("--gpus", type=int, choices=tuple(HOST_GPUS), help="Check live hardware for this many total GPUs")
    p.add_argument("--nodes", type=int, default=os.environ.get("NNODES", "1"), help="Nodes in the live job")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--files-only", action="store_true", help="Check local model files without testing CUDA or codecs"
    )
    mode.add_argument("--require-fa3", action="store_true", help="Require FlashAttention 3 on each selected GPU")
    args = p.parse_args(argv)

    print("=== 1. Checking base model and AV SGF checkpoint ===")
    try:
        check_models(args.model_dir, args.ckpt)
    except (ImportError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"  [FAIL   ] {error}")
        return 1
    ok = True

    if args.taeh3_model:
        tp = Path(args.taeh3_model)
        print(f"\n=== 2. Optional TAEH3 ===\n  [{'OK' if tp.is_file() else 'MISSING':7s}] {tp}")
        ok = ok and tp.is_file()

    if args.files_only:
        return int(not ok)

    print("\n=== 3. Checking Python, PyAV Codecs & GPU Runtime ===")
    try:
        check_gpus(args.gpus, args.nodes, args.require_fa3)
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        print(f"  [FAIL   ] PyTorch/CUDA: {e}")
        ok = False

    try:
        import transformers

        print(f"  [OK     ] transformers {transformers.__version__}")
    except (ImportError, OSError, RuntimeError) as e:
        print(f"  [FAIL   ] transformers: {e}")
        ok = False

    try:
        check_codecs()
    except (ImportError, OSError, RuntimeError, ValueError, IndexError) as error:
        print(f"  [FAIL   ] PyAV libx264/AAC: {error}")
        ok = False

    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
