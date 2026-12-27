"""Measure a finite live session over the same HTTP and fMP4 endpoints as the browser."""

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from inspect import signature
from pathlib import Path
from threading import Event
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

import av
import numpy as np

DIRECT_HTTP = build_opener(ProxyHandler({}))


def api(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    loopback = urlsplit(url).hostname in {"127.0.0.1", "localhost", "::1"}
    open_request = DIRECT_HTTP.open if loopback else urlopen
    try:
        with open_request(request, timeout=240) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{exc.code} {exc.read().decode()}") from exc


def elapsed_ms(start):
    return round((time.perf_counter() - start) * 1000, 2)


def receive(url, start, done):
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    # websockets 15 introduced automatic proxy discovery.
    options = {"proxy": None} if "proxy" in signature(connect).parameters else {}
    stream = bytearray()
    first = None
    with connect(url, max_size=None, compression=None, **options) as socket:
        while True:
            try:
                message = socket.recv(timeout=0.25)
            except TimeoutError:
                if done.is_set():
                    break
                continue
            except ConnectionClosed:
                break
            if isinstance(message, str):
                continue  # MIME announcement
            stream.extend(message)
            if first is None and b"mdat" in stream:
                # A WebSocket message can end partway through an MP4 fragment.
                try:
                    with av.open(io.BytesIO(stream), mode="r", format="mp4") as clip:
                        if next(clip.decode(video=0), None) is not None:
                            first = elapsed_ms(start)
                except av.FFmpegError:
                    continue
    return stream, first


def media_info(stream, chunks, with_audio):
    frames = samples = 0
    with av.open(io.BytesIO(stream), mode="r", format="mp4") as clip:
        for frame in clip.decode():
            if isinstance(frame, av.VideoFrame):
                frames += 1
            elif isinstance(frame, av.AudioFrame):
                if frame.sample_rate != 32000 or len(frame.layout.channels) != 2:
                    raise ValueError("Expected 32 kHz stereo audio")
                samples += frame.samples
    if frames != chunks * 17:
        raise ValueError(f"Received {frames} frames, expected {chunks * 17}")
    # AAC priming and the padded tail can each add one codec frame.
    if with_audio and abs(samples - round(frames * 32000 / 24)) > 2048:
        raise ValueError(f"Received {samples} samples for {frames} video frames")
    return {"video_frames": frames, "audio_samples": samples, "bytes": len(stream)}


def timing(history):
    steady = [row for row in history[2:] if not row["is_flush"]]
    if not steady:
        raise ValueError("Need steady-state chunks after warmup and before flushing")
    stages = {}
    for name in steady[0]:
        if name.endswith("_ms"):
            p50, p95 = np.percentile([row[name] for row in steady], (50, 95))
            stages[name] = {"p50": round(float(p50), 2), "p95": round(float(p95), 2)}
    return {"steady_chunks": len(steady), "period_ms": stages.pop("period_ms"), "stages_ms": stages}


def run(url, request, *, edit=None, edit_after=4, output=None):
    """Time first decode and an optional prompt change. The latter measures server state, not pixels."""
    chunks = request["max_chunks"]
    if not 4 <= chunks <= 1000:
        raise ValueError("Choose 4–1000 chunks for a complete timing history")
    if edit and not 0 < edit_after < chunks:
        raise ValueError("Send the edit before the final chunk")
    url = url.rstrip("/")
    start = time.perf_counter()
    session = api(f"{url}/api/session", request)
    sid = session["sid"]
    ws = url.replace("http", "ws", 1)
    done = Event()
    change = applied = previous = None
    edit_start = start
    with ThreadPoolExecutor(max_workers=1) as pool:
        incoming = pool.submit(receive, f"{ws}/ws/video/{sid}", start, done)
        try:
            while True:
                stats = api(f"{url}/api/stats/{sid}?limit=1000")
                if stats["error"]:
                    raise RuntimeError(stats["error"])
                active = stats["meta"]["active_prompt"]
                if change and applied is None and active == change["compiled_prompt"] and active != previous:
                    applied = elapsed_ms(edit_start)
                if stats["done"]:
                    break
                if edit and change is None and stats["chunks_done"] >= edit_after:
                    previous = active
                    edit_start = time.perf_counter()
                    change = api(f"{url}/api/edit/{sid}", edit)
                    continue
                time.sleep(0.02 if edit and applied is None else 0.1)
        except Exception:
            api(f"{url}/api/stop/{sid}", {})
            raise
        finally:
            done.set()
        stream, first = incoming.result()

    if first is None or stats["chunks_done"] != chunks:
        raise RuntimeError(f"Incomplete session. Produced {stats['chunks_done']} of {chunks} chunks")
    media = media_info(stream, chunks, stats["meta"]["audio_enabled"])
    if output:
        Path(output).write_bytes(stream)
    return {
        "first_frame_ms": first,
        "edit_applied_ms": applied,
        "pe": session["pe"],
        "edit_pe": change["pe"] if change else None,
        **media,
        **timing(stats["history"]),
        **stats,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwm-elysium benchmark", description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--sample", required=True, help="MP4 filename in the live server's assets directory")
    parser.add_argument("--chunks", type=int, default=16)
    parser.add_argument("--decode", choices=["exact", "immediate", "taeh3"])
    parser.add_argument("--prompt", default="Keep the scene and natural motion unchanged.")
    parser.add_argument("--edit", help="Optional instruction to send during playback")
    parser.add_argument("--edit-after", type=int, default=4, help="Output chunks before sending the edit")
    parser.add_argument("--unpaced", action="store_true", help="Measure throughput without waiting for the input clock")
    parser.add_argument("--output", type=Path, help="Save received video and audio as fragmented MP4")
    parser.add_argument("--json", type=Path, help="Save the full report including per-chunk statistics")
    args = parser.parse_args(argv)
    request = {
        "source_mode": "sample",
        "sample_name": args.sample,
        "max_chunks": args.chunks,
        "pace_sample": not args.unpaced,
        "instruction": args.prompt,
    }
    if args.decode:
        request["decode_mode"] = args.decode
    edit = {"instruction": args.edit} if args.edit else None
    result = run(args.url, request, edit=edit, edit_after=args.edit_after, output=args.output)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    keys = [
        "first_frame_ms",
        "edit_applied_ms",
        "steady_chunks",
        "period_ms",
        "stages_ms",
        "video_frames",
        "audio_samples",
    ]
    print(json.dumps({k: result[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
