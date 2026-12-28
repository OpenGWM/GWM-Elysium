"""Plan conditioning, generate audiovisual clips, edit video and render conversational avatars with GWM-Elysium-v1."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import sampling
from .core.checkpoint import Checkpoint
from .generation import generate, prepare
from .harness import Cue
from .harness.__main__ import main as timeline
from .live.check import main as check
from .pe import CoreRequest
from .pe.infer import main as rewrite
from .pe.infer import task_parser


def generation_args(parser):
    parser.add_argument("--model-dir", type=Path, help="Local Ref2VA base (defaults to GWM_MODEL_ROOT or snapshot)")
    parser.add_argument("--width", type=int, help="Output width (editing 1344, generation 896)")
    parser.add_argument("--height", type=int, help="Output height (editing 768, generation 512)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-packed-tokens", type=int, help="Token budget for long or high-resolution clips")
    parser.add_argument("--fast", action="store_true", help="Group requests by stage")
    parser.add_argument("--resume", action="store_true", help="Skip clips with matching receipts")


def generate_command(argv):
    p = task_parser("generate", COMMANDS["generate"][0])
    generation_args(p)
    p.add_argument("--video", type=Path, help="Source or motion control video")
    p.add_argument("--bindings", type=json.loads, default=[])
    p.add_argument("--audio-mode", choices=("none", "av"))
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--pe",
        default="off",
        choices=("off", "gemini", "qwen4", "api"),
        help="Plan the opening with Gemini 3.8 Flash, local Qwen4 or a custom endpoint",
    )
    group.add_argument("--fields", type=Path, help="Verify and assemble a saved JSON plan offline")
    p.add_argument(
        "--event",
        action="append",
        nargs=2,
        default=[],
        metavar=("MS", "PROMPT"),
        help="Apply an edit at a chunk boundary. Repeat in time order.",
    )
    p.add_argument(
        "--alignment",
        choices=("causal", "nearest"),
        default="causal",
        help="Wait for release or use the nearest boundary for offline replay",
    )
    p.add_argument(
        "--event-pe",
        choices=("raw", "rewrite"),
        default="raw",
        help="Keep event text verbatim or plan each released update using --pe",
    )
    p.add_argument("--duration-ms", type=int, default=6000)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/clip.mp4"))
    p.add_argument("--dry-run", action="store_true", help="Print the request without calling an API or loading weights")
    args = p.parse_args(argv)
    if not args.dry_run and args.checkpoint is None:
        p.error("Supply --checkpoint, or preview the request with --dry-run")
    if args.dry_run and args.pe != "off":
        p.error("A dry run never calls an API. Omit --pe or use a local --fields file.")
    if args.event_pe == "rewrite" and (args.pe == "off" or not args.event):
        p.error("--event-pe rewrite requires --event and an enabled --pe backend")
    fields = None
    if args.fields is not None:
        sampling.check_output(args.output, [args.fields])
        fields = json.loads(args.fields.read_text(encoding="utf-8"))
        if not isinstance(fields, dict):
            p.error("--fields expects a JSON object")
    request = CoreRequest(
        args.task,
        args.prompt,
        pictures=tuple(args.pictures),
        video=args.video,
        bindings=args.bindings,
        audio_mode=args.audio_mode,
    )
    events = tuple(Cue(str(i), int(ms), prompt) for i, (ms, prompt) in enumerate(args.event))
    common: dict[str, Any] = {
        "pe": args.pe,
        "fields": fields,
        "events": events,
        "alignment": args.alignment,
        "event_pe": args.event_pe,
        "duration_ms": args.duration_ms,
        "width": args.width,
        "height": args.height,
    }
    if args.dry_run:
        model = Checkpoint.read(args.checkpoint) if args.checkpoint else None
        record = prepare(request, args.output.resolve(), checkpoint=model, **common)
        print(json.dumps(record, ensure_ascii=False))
    else:
        generate(
            request,
            args.output,
            checkpoint=args.checkpoint,
            model_dir=args.model_dir,
            seed=args.seed,
            max_packed_tokens=args.max_packed_tokens,
            fast=args.fast,
            device=args.device,
            resume=args.resume,
            **common,
        )


def sample_command(argv):
    parser = argparse.ArgumentParser(prog="gwm-elysium sample", description=COMMANDS["sample"][0], allow_abbrev=False)
    generation_args(parser)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument("--request-canvas", action="store_true", help="Use the dimensions in each record")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--sgf-condition-cache", action="store_true")
    parser.add_argument("--max-reference-tokens", type=int)
    parser.add_argument("--encode-batch", type=int, default=8)
    parser.add_argument("--schedule", choices=("grouped", "per-request"), default="grouped")
    args = vars(parser.parse_args(argv))
    checkpoint = Checkpoint.read(args.pop("checkpoint"))
    manifest = args.pop("requests")
    return int(bool(sampling.run(checkpoint, sampling.SamplingOptions(**args), requests=manifest)))


def live_command(argv):
    from .live.options import parse_args

    args = parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("NCCL_GRAPH_REGISTER", "0")
    async_errors = os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", os.getenv("NCCL_ASYNC_ERROR_HANDLING", "1"))
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", async_errors)
    if args.gpus > 1 and "LOCAL_RANK" not in os.environ:
        launch = ["--standalone"]
        if args.nodes > 1:
            if not args.master_addr or args.node_rank is None or not 0 <= args.node_rank < args.nodes:
                raise SystemExit("Supply --master-addr and --node-rank (0 to nodes - 1) on each node")
            launch = [
                f"--nnodes={args.nodes}",
                f"--node-rank={args.node_rank}",
                f"--master-addr={args.master_addr}",
                f"--master-port={args.master_port}",
            ]
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                *launch,
                f"--nproc-per-node={args.gpus // args.nodes}",
                "-m",
                "gwm_elysium.live.engine.av_host",
                *argv,
            ]
        )
    from .live.engine import av_host

    return av_host.main(args)


def avatar_command(argv):
    if argv[:1] == ["serve"]:
        return live_command(["--mode", "avatar", *argv[1:]])

    from .avatar.cli import main

    return main(argv)


def benchmark_command(argv):
    from .live.benchmark import main

    return main(argv)


COMMANDS = {
    "generate": ("Generate a clip or preview the request without weights.", generate_command),
    "sample": ("Render a JSONL manifest with the four-step audio-video model.", sample_command),
    "rewrite": ("Run the Standalone Conditioning Planner for one request.", rewrite),
    "timeline": ("Inspect a StreamEval case or export timed requests.", timeline),
    "live": ("Live video editing from a camera or file. Use --mode quality for MP4 output.", live_command),
    "avatar": ("Render a portrait or start the interactive web app with avatar serve.", avatar_command),
    "benchmark": ("Measure first-frame latency, editing and throughput on a running server.", benchmark_command),
    "check": ("Check the model directory, adapter, codecs and CUDA environment.", check),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        parser = argparse.ArgumentParser(prog="gwm-elysium", description=__doc__)
        commands = parser.add_subparsers(dest="command")
        for name, (help_text, _) in COMMANDS.items():
            commands.add_parser(name, help=help_text)
        if not argv:
            parser.print_help()
            return 0
        parser.parse_args(argv)
        return 0

    command, *rest = argv
    _, run = COMMANDS[command]
    try:
        return run(rest)
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(f"gwm-elysium {command}: {error}") from error
