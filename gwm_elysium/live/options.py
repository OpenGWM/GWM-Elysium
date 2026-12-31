"""Resolve CLI overrides, hardware profiles and mode-specific defaults."""

import argparse
import os
from configparser import ConfigParser
from pathlib import Path

from gwm_elysium.core.checkpoint import ROPE_MODES
from gwm_elysium.pe import Settings
from gwm_elysium.tasks import DEFAULT_SIZE

# Total GPUs mapped to the number of GPUs reserved for encoding and decoding.
HOST_GPUS = {1: 0, 4: 2, 8: 1, 16: 2}
PE_MODES = ("auto", "fast", "off", "api", "gemini", "qwen4", "shared", "local")


def gpus_per_node(world: int, nodes: int) -> int:
    if world not in HOST_GPUS or nodes < 1 or world % nodes:
        raise ValueError("Distribute 1, 4, 8 or 16 GPUs evenly across the nodes")
    local = world // nodes
    if local < HOST_GPUS[world]:
        raise ValueError("The host and auxiliary GPU must be on the same node")
    return local


def profile_defaults(name):
    import yaml

    path = Path(name).expanduser()
    if not path.is_file():
        path = Path(__file__).parent / "profiles" / (name.removesuffix(".yaml") + ".yaml")
    settings = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(settings, dict):
        raise TypeError("A hardware profile must contain a mapping of options")
    # YAML 1.1 treats an unquoted off as false.
    for key in ("pe", "compile"):
        if settings.get(key) is False:
            settings[key] = "off"
    decode = settings.get("dist_vae_decode")
    if isinstance(decode, str):
        settings["dist_vae_decode"] = ConfigParser.BOOLEAN_STATES.get(decode.strip().lower(), decode)
    return {key: value for key, value in settings.items() if value is not None}


def kv_limit(width, height, sp, low_vram):
    if not low_vram:
        return 16
    if sp <= 2:
        return 2 if width * height >= 1024 * 576 else 4
    return 4 if width * height >= 1344 * 768 else 16


def hardware_defaults(args, vram_gib):
    """Fit automatic history to the selected canvas, including finite file sessions."""
    if not args.kv_window:
        sp = args.gpus - HOST_GPUS[args.gpus]
        limit = kv_limit(args.width, args.height, sp, vram_gib < 70)
        args.kv_window = min(6 if args.gpus == 1 else 8, limit)


def parse_args(argv=None):
    # torchrun workers know the actual layout. Before launch, the profile or CLI supplies it.
    world = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else None
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--profile", help="Hardware profile name or YAML path")
    pre.add_argument("--gpus", type=int, default=1, help="Total GPUs across all nodes")
    known, remaining = pre.parse_known_args(argv)
    p = argparse.ArgumentParser(
        prog="gwm-elysium live",
        parents=[pre],
        allow_abbrev=False,
        description="Edit a live stream or render a complete file.",
    )
    p.add_argument("--mode", choices=("live", "quality", "avatar"), default="live")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--node-rank", type=int, help="Zero-based node index")
    p.add_argument("--master-addr", help="Hostname or IP of node zero")
    p.add_argument("--master-port", type=int, default=29500)
    p.add_argument("--model-dir", required=True, help="MiniMax-H3 Ref2VA base model directory")
    p.add_argument("--checkpoint", required=True, help="Four-step audio-video checkpoint")

    server = p.add_argument_group("live server")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--cors-origins", default="", help="Comma-separated allowed origins")
    server.add_argument("--ws-ping-interval", type=float, default=0, help="Seconds between pings, 0 disables them")
    server.add_argument("--assets-dir", help="Use a custom media directory instead of the packaged examples")
    server.add_argument("--allow-save-dir", default="", help="Allow server-side saves to this directory")

    file = p.add_argument_group("quality render")
    file.add_argument("--input", type=Path)
    file.add_argument("--output", type=Path)
    file.add_argument("--instruction", default="")
    file.add_argument("--compiled-prompt", default="", help="Official prompt text or a .txt file")
    file.add_argument("--ref", action="append", default=[], metavar="PATH[:ROLE[:TARGET[:DESCRIPTION]]]")

    sampling = p.add_argument_group("sampling")
    sampling.add_argument("--width", type=int, default=0, help="Canvas width in pixels (default 1344)")
    sampling.add_argument("--height", type=int, default=0)
    sampling.add_argument("--video-shift", type=float, default=12.0)
    sampling.add_argument("--audio-shift", type=float, default=3.0)
    sampling.add_argument("--kv-window", type=int, default=0, help="History in chunks (0 for automatic)")
    sampling.add_argument("--refresh-chunks", type=int, help="History reset interval in chunks")
    sampling.add_argument(
        "--rope-mode",
        choices=["auto", *ROPE_MODES],
        help="Defaults to sliding_local in live mode and auto in quality mode",
    )
    sampling.add_argument("--seed", type=int, default=42)
    sampling.add_argument("--audio", type=int, default=1, choices=(0, 1))
    sampling.add_argument("--crf", type=int, help="H.264 quality factor (quality 10, live 16)")

    codec = p.add_argument_group("video codec")
    codec.add_argument("--decode", choices=("exact", "taeh3"), help="Default: taeh3 for avatar serve, exact otherwise")
    codec.add_argument("--taeh3-model", default="", help="Optional path to taeh3.safetensors")
    codec.add_argument("--taeh3-encode", action="store_true")
    codec.add_argument("--v2v-enc-tiled", action="store_true", help="Use tiled native VAE source encoding")

    perf = p.add_argument_group("acceleration")
    perf.add_argument(
        "--dist-vae-decode",
        type=int,
        choices=(-1, 0, 1),
        default=-1,
        help="Shard native VAE decoding across workers (-1 selects host decoding on 1/4 GPUs and sharding on 8/16)",
    )
    for name, help_text in {
        "taeh3-graph": "Capture the optional preview decoder",
        "fp8": "Use FP8 projections on supported hardware",
        "graph": "Use CUDA graphs for the transformer",
        "prewarm-graphs": "Warm up graph shapes at startup",
        "attn-split": "Split attention on Hopper",
    }.items():
        perf.add_argument("--" + name, type=int, default=1, choices=(0, 1), help=help_text)
    perf.add_argument(
        "--fp8-qwen",
        type=int,
        choices=(0, 1),
        help="Use FP8 projections in the Qwen3-VL conditioner (default: only on GPUs below 70 GiB)",
    )
    perf.add_argument("--fused", type=int, choices=(0, 1), help="Use fused operations (live default)")
    perf.add_argument("--compile", default="auto", choices=("auto", "off"))
    perf.add_argument("--weights-cache", default="", help="Optional directory for merged weights")
    perf.add_argument("--offload-vlm", action="store_true", help="Offload Qwen3-VL between calls")

    pe = p.add_argument_group("conditioning planner")
    pe.add_argument("--pe", default="auto", choices=PE_MODES, help="Backend for reference-guided planning")
    pe.add_argument("--require-pe", action="store_true", help="Disable live reference fallback")
    pe.add_argument("--pe-api-base", default="")
    pe.add_argument("--pe-api-key", default="", help="Prefer the PE_API_KEY environment variable")
    pe.add_argument("--pe-api-model", default="")
    pe.add_argument("--pe-model", default="", help="Qwen3-VL path for --pe local")
    pe.add_argument("--pe-device", default="")

    profile = known.profile or ("1gpu_h200" if (world or known.gpus) == 1 else None)
    if profile and not {"-h", "--help"}.intersection(remaining):
        defaults = profile_defaults(profile)
        if not known.profile:
            # Automatic device selection leaves the planner to the requested mode.
            defaults.pop("pe", None)
        unknown = defaults.keys() - {action.dest for action in p._actions}
        if unknown:
            p.error("Unknown profile options: " + ", ".join(sorted(unknown)))
        p.set_defaults(**defaults)
    args = p.parse_args(argv)
    if world is not None:
        args.gpus = world
    resolve_mode(p, args)
    return args


def resolve_mode(p, args):
    """Apply topology and mode defaults after explicit overrides."""
    quality = args.mode == "quality"
    gpus_per_node(args.gpus, args.nodes)
    if (args.width == 0) != (args.height == 0) or any(n < 0 or n % 32 for n in (args.width, args.height)):
        p.error("Set width and height together in multiples of 32")
    avatar = args.mode == "avatar"
    if args.decode is None:
        args.decode = "taeh3" if avatar else "exact"
    if not args.width:
        args.width, args.height = (768, 1344) if avatar else DEFAULT_SIZE
    if args.rope_mode is None:
        args.rope_mode = "auto" if quality or avatar else "sliding_local"
    if args.refresh_chunks is None:
        # Fifteen 17-frame chunks span 10.625 s and five complete audio cycles.
        args.refresh_chunks = 15 if not quality and args.rope_mode == "sliding_local" else 9
    if args.kv_window < 0 or args.refresh_chunks < 3:
        p.error("Use a nonnegative KV window and at least three refresh chunks")
    if args.fused is None:
        args.fused = int(not quality)
    if args.dist_vae_decode == -1:
        args.dist_vae_decode = int(args.gpus in (8, 16))
    elif args.dist_vae_decode not in (0, 1):
        p.error("dist_vae_decode must be -1, 0 or 1")
    if args.crf is None:
        args.crf = 10 if quality else 16
    if args.pe == "auto":
        args.pe = Settings.auto_mode(args.pe_api_base) if quality else "fast"
    if avatar:
        if args.taeh3_encode or not args.audio:
            p.error("Conversational avatars require native image encoding and audio")
        if args.decode == "taeh3" and not args.taeh3_model:
            args.taeh3_model = os.environ.get("TAE", "weights/TAEH3/taeh3.safetensors")
        args.pe = "off"
    if args.require_pe and args.pe in ("off", "fast"):
        p.error("--require-pe needs a model backend for references")
    if args.fp8_qwen and (args.pe == "shared" or args.offload_vlm):
        p.error("--fp8-qwen 1 needs a resident conditioner without --pe shared or --offload-vlm")
    if quality:
        if not (args.input and args.output and (args.instruction.strip() or args.compiled_prompt)):
            p.error("Quality mode requires --input, --output and either --instruction or --compiled-prompt")
        if len(args.ref) > 4:
            p.error("Quality mode accepts up to four references")
        args.decode, args.taeh3_encode, args.taeh3_model = "exact", False, ""
    elif args.input or args.output or args.instruction or args.compiled_prompt or args.ref:
        p.error("File arguments require --mode quality")
    if (args.taeh3_model or args.decode == "taeh3" or args.taeh3_encode) and not Path(args.taeh3_model).is_file():
        p.error("Download taeh3.safetensors separately as shown in the streaming demo and pass --taeh3-model PATH")
