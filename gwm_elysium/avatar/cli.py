"""Conversational avatars with portrait-driven speech and listening turns."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from gwm_elysium.pe.api_client import Settings

from .pe import Performance, Persona, plan_reply, rewrite_action
from .session import AvatarSession, LocalRenderer


def endpoint(prefix: str, model: str) -> Settings:
    url = os.getenv(f"{prefix}_BASE_URL")
    if not url:
        raise ValueError(f"Set {prefix}_BASE_URL for this avatar model")
    return Settings(url, os.getenv(f"{prefix}_MODEL", model), os.getenv(f"{prefix}_API_KEY", ""), max_tokens=512)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwm-elysium avatar", description=__doc__, allow_abbrev=False)
    parser.add_argument("--portrait", required=True, type=Path)
    parser.add_argument("--first-frame", type=Path, help="Continue from a previously displayed frame")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--say", help="Exact spoken words")
    mode.add_argument("--listen", action="store_true", help="Make a listening shot without speech")
    mode.add_argument("--ask", help="Visitor utterance for the configured chat model")
    parser.add_argument("--action", help="Visible movement for this shot")
    parser.add_argument("--rewrite-action", action="store_true", help="Use the direction model for action and ambience")
    parser.add_argument("--language", default=Persona.language)
    parser.add_argument("--voice", default=Persona.voice)
    parser.add_argument("--setting", default=Persona.setting)
    parser.add_argument("--persona", default=Persona.role, help="Role for the chat model")
    parser.add_argument("--fact", action="append", default=[], help="Repeat to provide known facts to the chat model")

    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--checkpoint", type=Path)
    backend.add_argument("--turbo-url", help="Full URL of a Turbo Ref2VA generation endpoint")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--duration", type=int, default=4, help="Clip length in seconds")
    parser.add_argument("--output", type=Path, default=Path("avatar.mp4"))
    parser.add_argument("--dry-run", action="store_true", help="Print the plan, skipping video generation")
    args = parser.parse_args(argv)

    if not (args.dry_run or args.turbo_url or args.checkpoint):
        parser.error("Supply --checkpoint, --turbo-url or --dry-run")
    if args.duration < 1 or any(n <= 0 or n % 32 for n in (args.width, args.height)):
        parser.error("Use positive seconds and dimensions in multiples of 32")
    if args.rewrite_action and not (args.action or args.ask):
        parser.error("--rewrite-action needs --action or --ask")
    if not args.listen and not (args.ask or args.say or "").strip():
        parser.error("Supply nonempty text or choose --listen")

    portrait = args.portrait.resolve(strict=True)
    first_frame = args.first_frame.resolve(strict=True) if args.first_frame else portrait
    if args.output.resolve() in (portrait, first_frame):
        parser.error("Choose a video output separate from the input images")

    persona = Persona(args.persona, tuple(args.fact), args.language, args.voice, args.setting)
    session = AvatarSession(
        portrait,
        persona,
        first_frame=first_frame,
        identity_reference=bool(args.turbo_url),
        duration_ms=args.duration * 1000,
        width=args.width,
        height=args.height,
    )
    if args.ask:
        chat = endpoint("AVATAR_CHAT", "Qwen3.5-35B-A3B-FP8")
        part = plan_reply(persona, args.ask, chat, duration_ms=session.duration_ms)
    else:
        part = Performance(line=args.say or "")
    if args.action:
        part = replace(part, action=args.action)
    if args.rewrite_action:
        part = rewrite_action(persona, part, endpoint("AVATAR_PE", "Qwen2.5-3B-Instruct"))

    clip = session.clip(part, args.output)
    if args.dry_run:
        print(
            json.dumps({"line": part.line, "prompt": clip.prompt, "first_frame": str(first_frame)}, ensure_ascii=False)
        )
    elif args.turbo_url:
        from .turbo import TurboRenderer

        TurboRenderer(args.turbo_url)(clip)
    else:
        render = LocalRenderer(args.checkpoint, model_dir=args.model_dir, device=args.device, seed=args.seed)
        render(clip)
    return 0
