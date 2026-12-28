"""CPU checks for the live engine. No devices, network calls or model files required."""

import asyncio
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch


def test_live_entrypoint_and_lazy_vae_imports():
    entry = import_module("gwm_elysium.live.engine.av_host")
    args = entry.parse_args(["--model-dir", "base", "--checkpoint", "adapter", "--pe", "off"])
    assert args.pe == "off"
    # The VAE imports in the host are deferred until loading, so --help alone cannot check them.
    vae = import_module("gwm_elysium.core.ar.vae_fast")
    for name in ("GraphDecode", "cast_vae", "fuse_decoder", "fuse_encoder"):
        assert callable(getattr(vae, name))


@pytest.mark.parametrize("final_scale", [0.5, 1.0])
def test_live_clock_matches_offline_sgf(final_scale):
    from gwm_elysium.core.ar.av_objectives import audio_times
    from gwm_elysium.core.ar.sgf import stochastic_schedule
    from gwm_elysium.live.engine.dit_schedule import FIRST_CHUNK_STEPS, ScheduleTables

    class Projection(torch.nn.Module):
        def forward(self, t):
            return (t,)

    block = SimpleNamespace(adaln_proj=Projection())
    model = SimpleNamespace(transformer_blocks=[block], _time_condition=lambda t: t)
    args = SimpleNamespace(video_shift=12.0, audio_shift=3.0)
    saved = {"text_timestep": 0.0, "sgf_final_step_size_scale": final_scale}
    tables = ScheduleTables(model, "cpu", saved, args)
    assert FIRST_CHUNK_STEPS == 8
    for steps in (FIRST_CHUNK_STEPS, 4):
        video, audio = tables.schedule(12.0, 3.0, True, steps=steps)
        reference = stochastic_schedule(12.0, "cpu", final_scale, steps=steps)[:-1]
        assert len(video) == steps
        torch.testing.assert_close(torch.tensor(video), reference, atol=0, rtol=0)
        torch.testing.assert_close(torch.tensor(audio), audio_times(reference, 12.0, 3.0), atol=0, rtol=0)
        assert tables.schedule(12.0, 3.0, False, steps=steps) == (video, video)
        for tv, ta in zip(video, audio, strict=True):
            tables.pair_time(tv, ta)
            tables.pair_time(tv, tv)
    assert tables.schedule(12.0, 3.0, True) == (video, audio)
    tables.pair_time(1.0, 1.0)


class _ZeroDecoder:
    config = SimpleNamespace(sampling_rate=32000, latents_mean=[0.0], latents_std=[1.0])

    def __init__(self):
        self.lengths = []

    def decode(self, latents):
        self.lengths.append(latents.shape[2])
        return latents.new_zeros((2, 1, latents.shape[2] * 800))


def test_stereo_fifo_across_chunk_boundaries_and_hard_cut():
    from gwm_elysium.core.ar.layout import audio_chunk_bounds

    stream = import_module("gwm_elysium.live.engine.audio_stream")
    vae = _ZeroDecoder()
    decoder = stream.StreamingAudioDecoder(vae, "cpu")
    bounds = audio_chunk_bounds(3, 5)
    assert bounds == (0, 29, 57, 85)
    # After a hard cut, latent positions restart but the output sample clock must keep advancing.
    for index, local in enumerate((0, 1, 2, 0, 0, 1, 2)):
        if index == 4:
            decoder.hard_cut_reset()
            assert decoder.fifo_samples == 0
        start, stop = stream.audio_chunk_span(local)
        assert (start, stop) == bounds[local : local + 2]
        pcm = decoder.decode_chunk(torch.zeros((2 * (stop - start), 1)), index)
        expected = round((index + 1) * 17 * 32000 / 24) - round(index * 17 * 32000 / 24)
        assert pcm.shape == (2, expected) and pcm.dtype == np.float32
        assert decoder.fifo_samples == (533, 267, 0, 533, 534, 267, 0)[index]
    assert vae.lengths == [29, 36, 36, 37, 29, 36, 36]


def test_offline_live_prompt_preserves_bindings_and_explicit_sound():
    pe = import_module("gwm_elysium.pe.live")
    planner = pe.LiveConditioningPlanner(pe.PlannerConfig(mode="off"))
    result = planner.compile_live_edit(
        "Replace the jacket and the backdrop.",
        refs=[{"role": "clothing"}, {"role": "background"}],
        sound_hint="Quiet room.",
    )
    assert result["effective_backend"] == "off"
    prompt = result["compiled_prompt"]
    fields = dict(section.split(":\n", 1) for section in prompt.split("\n\n"))
    assert list(fields) == [
        "subject_definitions",
        "summary",
        "retention_analysis",
        "detailed_description",
        "overall_soundscape",
        "non_diegetic_music",
    ]
    assert "<Subject 1> is the object shown in <Picture 1>" in fields["subject_definitions"]
    assert "<Subject 2> is the environment shown in <Picture 2>" in fields["subject_definitions"]
    assert fields["overall_soundscape"] == "Quiet room."
    assert fields["non_diegetic_music"] == "N/A"
    assert planner.compile_live_edit("", refs=[{}, {}], compiled_prompt=prompt)["compiled_prompt"] == prompt


def test_camera_can_defer_opening_pe_without_overwriting_an_edit(live_host, tmp_path, monkeypatch):
    from PIL import Image

    from gwm_elysium.live.api import create_app
    from gwm_elysium.pe.live import format_live_edit

    Image.new("RGB", (16, 16)).save(tmp_path / "wall.jpg")
    calls = []

    def rewrite(instruction, frame, refs, *args):
        calls.append(frame)
        return format_live_edit("The wall turns blue.", refs)["compiled_prompt"], False

    live_host.pe.cfg.mode = "qwen4"
    monkeypatch.setattr(live_host.pe, "reference_edit", rewrite)

    async def exercise():
        transport = httpx.ASGITransport(app=create_app(live_host))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            body = {"instruction": "Blue wall", "sound_hint": "Birds", "defer_pe": True}
            opening = (await client.post("/api/session", json=body)).json()
            assert opening["pe"]["effective_backend"] == "template" and not calls
            body["refs"] = [{"demo_name": "wall.jpg", "role": "background"}]
            opening = (await client.post("/api/session", json=body)).json()
            session = live_host.sessions[opening["sid"]]
            assert opening["pe"]["deferred"] and not calls
            assert "Blue wall" in session.prompt and "Birds" in session.prompt
            session.latest_in_frame = np.zeros((16, 16, 3), dtype=np.uint8)
            update = {"instruction": "Blue wall", "opening_pe": True}
            response = await client.post(f"/api/edit/{session.sid}", json=update)
            assert response.json()["pe"]["effective_backend"] == "qwen4"
            assert len(calls) == 1 and calls[0].size == (16, 16)
            edit, _ = session.take_edit(1)
            assert "turns blue" in edit["prompt"] and not edit["clear_hist"]

            new = (await client.post("/api/session", json=body)).json()
            url = f"/api/edit/{new['sid']}"
            await client.post(url, json={"instruction": "Manual", "clear_refs": True})
            assert (await client.post(url, json=update)).status_code == 409
            assert "Manual" in live_host.sessions[new["sid"]].take_edit(1)[0]["prompt"]

            scheduled = {**body, "cues": [{"at_ms": 1000, "prompt": "A red wall"}]}
            new = (await client.post("/api/session", json=scheduled)).json()
            assert new["pe"]["effective_backend"] == "qwen4"
            assert (await client.post(f"/api/edit/{new['sid']}", json=update)).status_code == 409

    asyncio.run(exercise())


def test_required_pe_rejects_fallback_and_accepts_complete_prompts(live_host, tmp_path, monkeypatch):
    from PIL import Image

    from gwm_elysium.live.api import create_app
    from gwm_elysium.pe.live import format_live_edit

    live_host.args.require_pe = True
    live_host.pe.cfg.mode = "qwen4"

    def unavailable(*args, **kwargs):
        raise ValueError("Invalid model output")

    monkeypatch.setattr(live_host.pe, "reference_edit", unavailable)
    Image.new("RGB", (16, 16)).save(tmp_path / "wall.jpg")
    compiled = format_live_edit("A red wall", [])["compiled_prompt"]

    async def exercise():
        transport = httpx.ASGITransport(app=create_app(live_host))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            raw = {"instruction": "Red wall", "defer_pe": True, "refs": [{"demo_name": "wall.jpg"}]}
            assert (await client.post("/api/session", json=raw)).status_code == 502
            assert (await client.post("/api/session", json={"compiled_prompt": "Red wall"})).status_code == 422
            cue = {"at_ms": 1000, "prompt": "Red wall"}
            body = {"compiled_prompt": compiled, "cues": [cue]}
            assert (await client.post("/api/session", json=body)).status_code == 422
            cue["prompt"] = compiled
            sid = (await client.post("/api/session", json=body)).json()["sid"]
            session = live_host.sessions[sid]
            assert session.prompt == session.take_edit(2)[0]["prompt"] == compiled
            assert (await client.post(f"/api/edit/{sid}", json=raw)).status_code == 502
            assert session.pending_edit is None

    asyncio.run(exercise())


def test_demo_videos_and_reference_images_have_separate_access(tmp_path, live_host):
    from PIL import Image

    from gwm_elysium.live.api import create_app

    (tmp_path / "street.MP4").write_bytes(b"demo")
    (tmp_path / "notes.txt").write_text("not a demo")
    (tmp_path / "link.mp4").symlink_to(tmp_path / "notes.txt")
    Image.new("RGB", (16, 16)).save(tmp_path / "jacket.png")

    async def exercise():
        transport = httpx.ASGITransport(app=create_app(live_host))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/api/config")).json()["demo_assets"] == ["street.MP4"]
            assert (await client.get("/demo_assets/street.MP4")).content == b"demo"
            for name in ("notes.txt", "link.mp4", "jacket.png"):
                assert (await client.get(f"/demo_assets/{name}")).status_code == 404
            sample = {"source_mode": "sample", "sample_name": "link.mp4"}
            assert (await client.post("/api/session", json=sample)).status_code == 404
            live_host.args.allow_save_dir = str(tmp_path)
            (tmp_path / "input.mp4").write_bytes(b"original")
            same_file = {"source_mode": "sample", "sample_name": "input.mp4", "save_mp4_name": "input.mp4"}
            assert (await client.post("/api/session", json=same_file)).status_code == 422
            assert not live_host.sessions
            for name in ("notes.txt", "street.MP4"):
                refs = [{"demo_name": name}]
                assert (await client.post("/api/pe/compile", json={"refs": refs})).status_code == 404
            payload = {"instruction": "Change the jacket.", "refs": [{"demo_name": "jacket.png"}]}
            result = await client.post("/api/pe/compile", json=payload)
            assert "<Picture 1>" in result.json()["compiled_prompt"]

    asyncio.run(exercise())


def test_camera_session_without_demo_assets(live_host, monkeypatch):
    import threading

    host_module = import_module("gwm_elysium.live.engine.av_host")
    host, sessions = live_host, live_host.sessions
    page = Path(host_module.__file__).resolve().parents[1] / "web/index.html"
    app = host_module.create_app(host)

    async def exercise():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/")).content == page.read_bytes()
            for asset in page.parent.iterdir():
                if asset.suffix in {".js", ".css"}:
                    assert (await client.get(f"/static/{asset.name}")).content == asset.read_bytes()
            config = (await client.get("/api/config")).json()
            assert config["demo_assets"] == [] and config["steps"] == 4
            default = (config["default_width"], config["default_height"])
            assert default == (960, 544)
            assert [(r["width"], r["height"]) for r in config["resolutions"]].count(default) == 1
            assert config["default_decode"] == "exact"
            assert (await client.post("/api/session", json={"steps": 2})).status_code == 422
            assert not sessions
            assert (await client.get("/api/health")).json()["pe_mode"] == "off"
            payload = {"instruction": "Make the wall green."}
            compiled = (await client.post("/api/pe/compile", json=payload)).json()["compiled_prompt"]
            response = await client.post("/api/session", json={"compiled_prompt": compiled, "audio_enabled": False})
            meta = response.json()["meta"]
            assert (meta["width"], meta["height"]) == default
            assert meta["decode_mode"] == "exact" and not meta["audio_enabled"]
            sid = response.json()["sid"]
            assert sessions[sid].source_mode == "webcam" and sessions[sid].prompt == compiled
            edit = await client.post(f"/api/edit/{sid}", json={"instruction": "Make the wall blue."})
            assert edit.json()["compiled_prompt"] == sessions[sid].pending_edit["prompt"] != compiled

            # Let a slow rewrite finish after the worker consumes a newer edit.
            started, release = threading.Event(), threading.Event()

            def slow_rewrite(*args, **kwargs):
                if kwargs.get("compiled_prompt"):
                    return {"compiled_prompt": kwargs["compiled_prompt"]}
                started.set()
                assert release.wait(5)
                return {"compiled_prompt": "Stale"}

            monkeypatch.setattr(host.pe, "compile_live_edit", slow_rewrite)
            url = f"/api/edit/{sid}"
            slow = asyncio.create_task(client.post(url, json=payload))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                latest = await client.post(url, json={"compiled_prompt": "Latest"})
                assert latest.json()["ok"]
                pending, _ = sessions[sid].take_edit(1)
                assert pending["prompt"] == "Latest"
            finally:
                release.set()
            stale = (await slow).json()
            assert stale["superseded"] and stale["revision"] == latest.json()["revision"]
            assert sessions[sid].take_edit(2) == (None, False)
            assert (await client.post(f"/api/stop/{sid}")).json()["ok"]

    asyncio.run(exercise())


def test_launch_uses_packaged_profiles(monkeypatch):
    from gwm_elysium import cli
    from gwm_elysium.live.engine import av_host

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(av_host, "main", lambda args: args)
    commands = []
    monkeypatch.setattr(cli.subprocess, "call", commands.append)
    args = ["live", "--model-dir", "base", "--checkpoint", "adapter"]
    parsed = cli.main(args)
    assert parsed.gpus == 1 and parsed.pe == "fast" and parsed.width == 1344
    assert not commands
    for n, profile, flags in [(4, "4gpu_ada", ["--pe", "off"]), (8, "8gpu_h200", ["--pe", "off"])]:
        cli.main([*args, "--profile", profile, *flags])
        command = commands.pop()
        assert f"--nproc-per-node={n}" in command
        worker = av_host.parse_args(command[command.index("gwm_elysium.live.engine.av_host") + 1 :])
        assert worker.gpus == n and worker.pe == "off"


def test_two_node_live_launch(monkeypatch, tmp_path):
    from gwm_elysium import cli
    from gwm_elysium.live.options import parse_args

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    commands = []
    monkeypatch.setattr(cli.subprocess, "call", commands.append)
    flags = [
        "--model-dir",
        "base",
        "--checkpoint",
        "adapter",
        "--profile",
        "16gpu_h200",
        "--pe",
        "gemini",
        "--require-pe",
    ]
    with pytest.raises(SystemExit, match="master-addr"):
        cli.main(["live", *flags])
    cli.main(["live", *flags, "--node-rank", "1", "--master-addr", "node0"])
    assert {"--nnodes=2", "--nproc-per-node=8", "--node-rank=1", "--master-addr=node0"} <= set(commands[0])
    args = parse_args(flags)
    assert args.gpus == 16 and args.pe == "gemini" and args.decode == "exact"
    weights = tmp_path / "taeh3.safetensors"
    weights.touch()
    assert parse_args([*flags, "--decode", "taeh3", "--taeh3-model", str(weights)]).decode == "taeh3"
    with pytest.raises(SystemExit):
        parse_args([*flags, "--pe", "off"])
