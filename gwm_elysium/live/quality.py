"""Render one finite source in presentation order with the streaming engine."""

import json
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from PIL import Image

from gwm_elysium.core.checkpoint import SGF_STEPS
from gwm_elysium.sampling import check_output

from .engine.session import LiveAVSession


def read_reference(spec: str) -> dict:
    """Read path[:role[:target[:description]]] using the longest existing path."""
    path, metadata = spec, []
    while path:
        candidate = Path(path).expanduser()
        try:
            if candidate.is_file():
                break
        except OSError:
            pass  # The combined description may be too long for a filename.
        path, _, suffix = path.rpartition(":")
        metadata.insert(0, suffix)
    else:
        raise FileNotFoundError(f"No reference image found in {spec!r}")

    role, target = (metadata + ["", ""])[:2]
    with Image.open(candidate) as image:
        return {
            "path": candidate,
            "pil": image.convert("RGB"),
            "role": role.strip() or "character",
            "source_target": target.strip(),
            "description": ":".join(metadata[2:]).strip(),
        }


def run_quality_job(host, args) -> dict:
    source = args.input.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    receipt = output.with_suffix(output.suffix + ".json")
    refs = [read_reference(spec) for spec in args.ref]
    inputs = [source, *(ref["path"] for ref in refs)]
    prompt = args.compiled_prompt
    if "\n" not in prompt and prompt.endswith(".txt"):
        path = Path(prompt).expanduser()
        inputs.append(path)
        prompt = path.read_text(encoding="utf-8")
    check_output(output, inputs)
    problem = host.check_session_vram_admission(args.width, args.height, args.kv_window, "exact")
    if problem:
        raise ValueError(problem)

    with av.open(str(source)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {source}")
        frame = next(container.decode(video=0), None)
        if frame is None:
            raise ValueError(f"No decodable video frames in {source}")
        opening = frame.to_image()
    pe = host.pe.compile_live_edit(
        args.instruction,
        frame_image=opening,
        refs=refs,
        compiled_prompt=prompt,
        strict=True,
    )
    session = LiveAVSession(
        sid=uuid.uuid4().hex[:12],
        width=args.width,
        height=args.height,
        video_shift=args.video_shift,
        audio_shift=args.audio_shift,
        decode_mode="exact",
        audio_enabled=bool(args.audio and host.audio_capable),
        source_mode="file",
        sample_path=str(source),
        prompt=pe["compiled_prompt"],
        refs=refs,
        seed=args.seed,
        kv_window=args.kv_window,
        pace_sample=False,
        refresh_chunks=args.refresh_chunks,
        save_mp4_path=str(output),
        crf=args.crf,
        quality=True,
    )
    started = time.perf_counter()
    host.start_session(session)
    session.done_ev.wait()
    if session.error:
        raise RuntimeError(session.error)
    meta = session.meta
    if not meta.get("saved_mp4_frames") or not output.is_file():
        raise RuntimeError("Render stopped before the final video was written")

    result = {
        "mode": "quality",
        "input": str(source),
        "output": str(output),
        "width": session.width,
        "height": session.height,
        "steps": SGF_STEPS,
        "seed": session.seed,
        "kv_window": session.kv_window,
        "refresh_chunks": session.refresh_chunks,
        "video_shift": session.video_shift,
        "audio_shift": session.audio_shift,
        "decode_mode": session.decode_mode,
        "audio_enabled": session.audio_enabled,
        "crf": session.crf,
        "input_frames": meta["input_frames"],
        "output_frames": meta["saved_mp4_frames"],
        "output_audio_samples": meta["saved_mp4_audio_samples"],
        "elapsed_s": round(time.perf_counter() - started, 3),
        "topology": host.topology_name,
        "attn_backend": host.dit_attn_backend,
        "fp8_dit": host.dit_fp8_enabled,
        "fp8_qwen": host.qwen_fp8_enabled,
        "checkpoint": Path(args.checkpoint).name,
        "rope_mode": host.rope_mode,
        "compiled_prompt": session.prompt,
        "pe": pe,
        "peak_vram_alloc_gib": meta.get("peak_vram_alloc_gib"),
        "peak_vram_reserved_gib": meta.get("peak_vram_reserved_gib"),
    }
    with TemporaryDirectory(dir=output.parent) as staging:
        path = Path(staging) / receipt.name
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        path.replace(receipt)
    print(f"Saved {output} ({result['output_frames']} frames) and {receipt}")
    return result
