"""Inspect one StreamEval v1 input, or export an offline GWM-Elysium-v1 request."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .streameval import from_case
from .timeline import FPS


def read_case(path: Path, case_id: str | None) -> dict:
    selected = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            case = json.loads(line)
            if case_id is not None and case["case_id"] != case_id:
                continue
            if selected is not None:
                raise ValueError("Expected exactly one case. Select a unique --case-id")
            selected = case
    if selected is None:
        raise ValueError(f"No matching case in {path}")
    return selected


def load_assets(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    assets = json.loads(path.read_text(encoding="utf-8"))["assets"]
    result = {}
    for key, entry in assets.items():
        media = Path(entry["path"])
        if media.is_absolute() or ".." in media.parts:
            raise ValueError(f"Expected a relative asset path for {key}")
        result[key] = str(media)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="gwm-elysium timeline", description=__doc__)
    parser.add_argument("cases", type=Path, help="StreamEval cases.jsonl or a single case")
    parser.add_argument("--case-id", help="Required for a multi-case input")
    parser.add_argument("--receipts", type=Path, help="Recorded audio release and ASR timing for this case")
    parser.add_argument("--manifest", type=Path, help="StreamEval manifest.json for resolving asset IDs")
    parser.add_argument("--chunk-latents", type=int, default=5, help="Match the checkpoint chunk_latent_frames")
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--out", type=Path, help="Write a new directory containing timeline.json and requests.jsonl")
    args = parser.parse_args(argv)

    try:
        case = read_case(args.cases, args.case_id)
        receipts = {}
        if args.receipts:
            record = json.loads(args.receipts.read_text(encoding="utf-8"))
            if record["case_id"] != case["case_id"]:
                raise ValueError("Audio receipts belong to another case")
            receipts = record["events"]
            if not isinstance(receipts, dict):
                raise ValueError("Expected audio receipts keyed by event ID")
        timeline = from_case(case, receipts=receipts)
        trace = {
            "mode": "offline_replay",
            "case_id": case["case_id"],
            "input_profile": case["input_profile"],
            "fps": FPS,
            "chunk_latents": args.chunk_latents,
            "duration_ms": timeline.duration_ms,
            "opening": timeline.prompt,
            "source_video": timeline.source_video,
            "references": [asdict(ref) for ref in timeline.references],
            "segments": [{**asdict(seg), "prompt": seg.prompt} for seg in timeline.segments(args.chunk_latents)],
        }
        preview = json.dumps(trace, indent=2, ensure_ascii=False) + "\n"
        if not args.out:
            print(preview, end="")
            return
        request = timeline.request(
            load_assets(args.manifest), width=args.width, height=args.height, chunk_latents=args.chunk_latents
        )
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "timeline.json").write_text(preview, encoding="utf-8")
        (args.out / "requests.jsonl").write_text(json.dumps(request, ensure_ascii=False) + "\n", encoding="utf-8")
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
