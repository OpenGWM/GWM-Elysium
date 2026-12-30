"""Run the GWM-Elysium-v1 Standalone Conditioning Planner."""

import argparse
import json
from pathlib import Path
from textwrap import fill

from . import DEFAULT_PE
from .captions import compile_live_edit_template
from .prompts import SYSTEM_PROMPT
from .task_specs import CORE_VERSION, LIVE_EDIT, TASK_ROUTES, TASKS, CoreRequest, build_user_content


def run_core_request(
    request: CoreRequest[Path],
    *,
    settings=None,
    num_frames=6,
    dry_run=False,
    max_attempts=5,
):
    """Plan the structured conditioning specification P_t for one request.

    Live video editing uses the local fast path. Other tasks use MLLM planning
    and a deterministic verifier. A dry run checks inputs without calling a model.
    """
    task, mode = request.route
    meta = {"compiler_version": CORE_VERSION, "attempts": 0, "request_ids": []}
    text = None
    if task == LIVE_EDIT:
        request.check()
        text = compile_live_edit_template(request.original)
        meta.update(offline_template=True, images=0, frames=0)
    else:
        parts = build_user_content(request, num_frames)
        if not dry_run:
            from . import api_client

            text, meta = api_client.run_with_validation(
                request,
                SYSTEM_PROMPT,
                parts,
                settings or api_client.Settings.load(backend=DEFAULT_PE),
                max_attempts,
            )
        images = len(request.pictures)
        frames = sum(part["type"] == "image_url" for part in parts) - images
        meta.update(images=images, frames=frames)
    if dry_run:
        meta["dry_run"] = True
        text = None
    return {"model_prompt": text, "task": request.task, "task_family": task, "audio_mode": mode, "pe_meta": meta}


def rewrite_prompt(
    task,
    prompt,
    *,
    video=None,
    pictures=(),
    settings=None,
    num_frames=6,
    dry_run=False,
    max_attempts=5,
) -> dict:
    """Return P_t in model_prompt, or None for a dry run.

    Pass the specification to the renderer unchanged with the same ordered media.
    """
    if isinstance(pictures, (str, Path)):
        pictures = (pictures,)
    try:
        paths = tuple(Path(p) for p in pictures)
    except TypeError:
        raise ValueError("Expected a picture path or a sequence of picture paths") from None
    if video is not None and not isinstance(video, (str, Path)):
        raise ValueError("Expected one video file path")
    request = CoreRequest(
        task,
        prompt,
        video=Path(video) if video is not None else None,
        pictures=paths,
    )
    return run_core_request(
        request,
        settings=settings,
        num_frames=num_frames,
        dry_run=dry_run,
        max_attempts=max_attempts,
    )


def task_parser(command: str, description: str) -> argparse.ArgumentParser:
    """Share task names and reference order between planning and rendering."""
    tasks = "\n".join(f"  {task:30} {spec.display_name}" for task, spec in TASKS.items())
    aliases = fill(", ".join(sorted(TASK_ROUTES.keys() - TASKS.keys())), width=78, subsequent_indent="  ")
    parser = argparse.ArgumentParser(
        prog=f"gwm-elysium {command}",
        description=description,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Tasks\n{tasks}\n\nSampler aliases\n  {aliases}",
    )
    parser.add_argument("--task", choices=TASK_ROUTES, required=True, metavar="TASK")
    parser.add_argument("--prompt", required=True, help="Scene description or edit instruction")
    parser.add_argument(
        "--picture",
        dest="pictures",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="First frame or 1 to 9 reference pictures in order",
    )
    return parser


def main(argv=None):
    parser = task_parser(
        "rewrite",
        "GWM-Elysium-v1 Standalone Conditioning Planner\n\n"
        "Live video editing takes a deterministic local fast path without an API call.\n"
        "Use English when possible. The instruction is inserted verbatim.\n"
        "The other five tasks use MLLM planning to produce a six-section conditioning specification.",
    )
    parser.add_argument("--video", action="append", metavar="FILE", help="One source or proxy control video")
    parser.add_argument("--num-frames", type=int, default=6, help="Frames per video API request (minimum 2)")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate inputs without a model call or an output specification"
    )
    args = parser.parse_args(argv)
    if args.video:
        if len(args.video) != 1:
            parser.error("Supply --video only once")
        args.video = args.video[0]
    try:
        result = rewrite_prompt(**vars(args))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
