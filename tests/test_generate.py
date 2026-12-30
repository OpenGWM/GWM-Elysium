"""Verify that one CLI invocation compiles a prompt, schedules cues and writes an AV clip."""

import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from PIL import Image

from gwm_elysium import CoreRequest, prepare
from gwm_elysium.cli import main
from gwm_elysium.core import preparation
from gwm_elysium.core.ar.av_generation import decode_ar_soundtrack
from gwm_elysium.core.ar.layout import ReferenceBlock, build_omni_ar_layout
from gwm_elysium.core.ar.native import PreparedOmniInputs
from gwm_elysium.core.ar.sgf import sgf_rollout
from gwm_elysium.core.checkpoint import Checkpoint
from gwm_elysium.harness import Cue, Timeline
from gwm_elysium.live.engine.recording import write_av_mp4
from gwm_elysium.models.minimax_h3_ar_transformer3d import MiniMaxH3OmniARTransformer3DModel
from gwm_elysium.pipeline.constants import MINIMAX_H3_TEXT_TAG
from gwm_elysium.pipeline.latents import audio_latent_num_frames
from gwm_elysium.pipeline.minimax_h3_packing import build_ref2va_packed_sequence
from gwm_elysium.pipeline.references import MiniMaxH3VideoReference
from gwm_elysium.sampling import SamplingOptions, causal, requests, run


class VisualCodec(torch.nn.Module):
    config = SimpleNamespace(latents_std=[1.0], latents_mean=[0.0])
    spatial_compression_ratio = 16

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Identity()
        self.quant_conv = torch.nn.Identity()


class SilentDecoder(torch.nn.Module):
    config = SimpleNamespace(latents_std=[1.0, 1.0], latents_mean=[0.0, 0.0], sampling_rate=32000)

    def decode(self, z):
        assert z.shape[0] == 2 and torch.isfinite(z).all()
        return z.new_zeros((2, 1, z.shape[2] * 800))


def tiny_transformer():
    return MiniMaxH3OmniARTransformer3DModel(
        num_attention_heads=4,
        attention_head_dim=6,
        hidden_size=16,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=24,
        in_channels=1,
        audio_in_channels=2,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=16,
        time_embed_dim=8,
        rope_freq_dim=1,
    ).eval()


def tiny_components(runtime):
    runtime.model = tiny_transformer()
    runtime.network, runtime.text_encoder = torch.nn.Identity(), torch.nn.Identity()
    runtime.vae, runtime.audio_vae = VisualCodec(), SilentDecoder()
    runtime.tokenizer = lambda s, **kwargs: {"input_ids": s.split()}
    runtime.processor = None
    runtime.scheduler = causal.MiniMaxH3Scheduler(shift=12.0)
    runtime.audio_shift = 3.0


@pytest.mark.parametrize("audio", [False, True], ids=["video", "audio_video"])
def test_generate_inline_timed_clip(tmp_path, monkeypatch, audio):
    task = "t2va_events" if audio else "t2v_events"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORLD_SIZE", "1")
    reply = {
        "summary": "A yellow sailboat floats on a lake.",
        "continuation": (
            "A fixed shot shows a small yellow sailboat rocking gently in the breeze. A trail of ripples "
            "from the hull breaks the reflection of the rising sun."
        ),
        "overall_soundscape": "Small waves lap against the hull.",
        "non_diegetic_music": "N/A",
    }
    if not audio:
        del reply["overall_soundscape"], reply["non_diegetic_music"]
    fields = tmp_path / "fields.json"
    fields.write_text(json.dumps(reply), encoding="utf-8")
    output = tmp_path / "boat.mp4"
    cue = "Wind picks up."
    saved = {
        "train_mode": "sgf",
        "video_conditioning_version": "chunk-causal-v1",
        "target_name": "attn.to_q",
        "ref_image_short_edge": 32,
        "ref_image_max_pixels": 1024,
        "ref_video_short_edge": 32,
        "ref_video_max_pixels": 1024,
        "chunk_latent_frames": 5,
        "window_chunks": 2,
        "pretrained_model_name_or_path": str(tmp_path),
        "text_timestep": 0.0,
        "text_events_trained": True,
        "text_event_encoding": "suffix",
        "text_event_position_version": "interleaved-rope-v1",
        "sgf_score_mode": "fm",
        "sgf_segment_scorer": False,
        "sgf_final_step_size_scale": 0.5,
    }
    snap = {
        "audio": True,
        "camera": False,
        "data_processing": {"video_resolution_mode": "area"},
        "ar": {"train_mode": "sgf", "sgf_final_step_size_scale": 0.5},
    }
    (tmp_path / "omni_config.json").write_text(json.dumps(snap))
    (tmp_path / "resolved_args.json").write_text(json.dumps(saved))
    (tmp_path / "lora_diffusion_pytorch_model.safetensors").touch()

    def encode(_enc, tokenizer, _processor, text, references=None, *, prompt_suffix="", **kwargs):
        assert reply["summary"] in text and reply.get("overall_soundscape", "N/A") in text
        assert cue not in text
        if prompt_suffix:
            assert cue in prompt_suffix
        tokens = tokenizer(text + (prompt_suffix or ""))["input_ids"]
        rows = torch.tensor([len(word) for word in tokens], dtype=torch.float32)
        return rows[None, :, None].expand(1, -1, 8), torch.ones(len(tokens), dtype=torch.long)

    captured = []

    def decode(_vae, z, **kwargs):
        assert torch.isfinite(z).all()
        captured.append(z.clone())
        for _ in range(z.shape[2] // kwargs["chunk_latent_frames"]):
            yield torch.zeros(1, 3, 17, 32, 32)

    monkeypatch.setattr(preparation, "encode_prompt", encode)
    monkeypatch.setattr(causal.CausalSampler, "load_models", tiny_components)
    monkeypatch.setattr(causal, "decode_causal_ar_chunks", decode)
    argv = [
        "generate",
        "--checkpoint",
        str(tmp_path),
        "--model-dir",
        str(tmp_path),
        "--task",
        "t2v",
        "--audio-mode",
        "av" if audio else "none",
        "--prompt",
        "A boat.",
        "--fields",
        str(fields),
        "--pe",
        "off",
        "--event",
        "500",
        cue,
        "--duration-ms",
        "1300",
        "--output",
        str(output),
        "--width",
        "32",
        "--height",
        "32",
        "--device",
        "cpu",
    ]

    # Both CLI routes must pass the complete record directly to their sampler.
    calls, inline = [], []

    read_inputs = requests.read_inputs

    def trace(manifest, record, options):
        assert manifest is None and isinstance(record, dict)
        assert record["task_id"] == task
        assert record["events"] == [{"at_seconds": 17 / 24, "prompt": cue}]
        calls.append(options.fast)
        inline.append(record)
        return read_inputs(manifest, record, options)

    monkeypatch.setattr(requests, "read_inputs", trace)
    for flags in ([], ["--fast"]):
        torch.manual_seed(42)
        main([*argv, *flags])
        meta = json.loads(output.with_suffix(".mp4.json").read_text())
        assert meta["task_id"] == task and meta["text_events"] == [cue]
        assert meta["event_of_chunk"] == [-1, 0] and meta["clip_frames"] == [17, 22]
        assert meta["num_steps"] == 4 and meta["final_step_size_scale"] == 0.5
        assert meta["generated_latent_frames"] == 10
        assert meta.get("soundtrack_samples") == (round(34 * 32000 / 24) if audio else None)
        with av.open(str(output)) as container:
            assert container.streams.video[0].codec_context.name == "h264"
            assert len(container.streams.audio) == int(audio)
            if audio:
                assert container.streams.audio[0].codec_context.name == "aac"
            assert sum(1 for _ in container.decode(video=0)) == 34
    torch.testing.assert_close(captured[0], captured[1], rtol=0, atol=0)
    assert calls == [False, True]
    main([*argv, "--fast", "--resume"])
    assert len(captured) == 2
    cue = "The sail turns red."
    argv[argv.index("--event") + 2] = cue
    main([*argv, "--resume"])
    assert len(captured) == 3
    assert json.loads(output.with_suffix(".mp4.json").read_text())["text_events"] == [cue]
    assert not list(tmp_path.rglob("*.jsonl"))

    # Replay the same timed sample through a manifest shard. Only the selected outputs are eligible.
    monkeypatch.setattr(requests, "read_inputs", read_inputs)
    records = [{**inline[-1], "output_path": f"clip{i}.mp4", "output_frames": 30} for i in range(4)]
    manifest = tmp_path / "batch.jsonl"
    manifest.write_text("\n".join(map(json.dumps, records)))
    options = SamplingOptions(device="cpu", request_canvas=True, shard=1, num_shards=2, fast=True, pe="off")
    torch.manual_seed(42)
    assert run(Checkpoint.read(tmp_path), options, requests=manifest) == 0
    assert sorted(path.name for path in tmp_path.glob("clip*.mp4")) == ["clip1.mp4", "clip3.mp4"]
    assert len(captured) == 5
    torch.testing.assert_close(captured[-1], captured[-2], rtol=0, atol=0)
    with av.open(str(tmp_path / "clip1.mp4")) as container:
        assert container.streams.video[0].frames == 30
        if audio:
            track = container.streams.audio[0]
            assert track.duration is not None and track.time_base is not None
            assert track.duration * track.time_base == 30 / 24


@pytest.mark.parametrize(
    ("task", "duration_ms", "frames", "offset", "alignment"),
    [
        ("live_video_editing", 6000, 144, 0, "causal"),
        ("reference_guided_editing", 6000, 144, 0, "causal"),
        ("reference_guided_editing", 6041, 145, 0, "nearest"),
        ("proxy_video_rendering", 6000, 144, 24, "causal"),
    ],
)
def test_video_edits_pad_only_the_model_input(tmp_path, task, duration_ms, frames, offset, alignment):
    source, output = tmp_path / "source.mp4", tmp_path / "edit.mp4"
    pixels = np.zeros((frames + offset, 32, 32, 3), dtype=np.uint8)
    pixels[-1] = 255
    write_av_mp4(source, pixels)
    pictures = ()
    if task == "reference_guided_editing":
        pictures = (tmp_path / "jacket.png",)
        Image.new("RGB", (32, 32)).save(pictures[0])

    checkpoint = Checkpoint.read(Path(__file__).resolve().parents[1] / "checkpoints/GWM-Elysium-v1")
    engine = SimpleNamespace(
        checkpoint=checkpoint, options=SamplingOptions(), config=SimpleNamespace(data_processing={}), receipt={}
    )
    record = prepare(
        CoreRequest(task, "Make the jacket blue.", pictures=pictures, video=source),
        output,
        pe="off",
        duration_ms=duration_ms,
        alignment=alignment,
        events=(Cue("light", 1000, "The light turns green."),),
        width=32,
        height=32,
    )
    record["start_time"] = offset / 24
    job = requests.Request.prepare(record, None, output, engine)
    batch = job.load({})
    video = batch["control_pixel_values" if job.task.motion_control else "source_video_pixels"]
    assert job.output_frames == frames and len(video) == 158
    assert batch["event_segments"][1][2] == (34 if alignment == "causal" else 17)
    assert video[frames - 2].max() < 8 and video[frames - 1].min() > 245
    assert np.all(video[frames:] == video[frames - 1])

    # Use the source as the decoded picture to exercise the real MP4 writer on CPU.
    waveform = None
    if job.task.audio:
        layout = SimpleNamespace(audio_chunk_bounds=[0, 255], audio_latents=255, audio_rows=torch.arange(510))
        waveform = decode_ar_soundtrack(SilentDecoder(), layout, torch.zeros(510, 2), job.output_frames, "cpu")
    job.publish(torch.empty(1, 1, 45), [video[:153]], waveform, 32000, {})
    with av.open(str(output)) as result:
        assert result.streams.video[0].frames == frames
        if job.task.audio:
            assert result.streams.audio[0].duration == round(frames * 32000 / 24)


def test_offline_and_released_event_clocks(tmp_path):
    checkpoint = Checkpoint(
        tmp_path,
        {
            "chunk_latent_frames": 5,
            "text_events_trained": True,
            "text_event_encoding": "suffix",
            "text_event_position_version": "interleaved-rope-v1",
        },
        {},
    )
    engine = SimpleNamespace(
        checkpoint=checkpoint, options=SamplingOptions(), config=SimpleNamespace(data_processing={}), receipt={}
    )
    cues = tuple(Cue(str(i), i * 30_000, f"Prompt {i}") for i in range(1, 6))
    for alignment, frames in (
        ("nearest", [714, 1445, 2159, 2873, 3604]),
        ("causal", [731, 1445, 2176, 2890, 3604]),
    ):
        timeline = Timeline("t2va", 180_000, "Opening", cues, alignment=alignment)
        request = requests.Request.prepare(timeline.request({}), None, tmp_path / "clip.mp4", engine)
        batch = request.load({})
        assert request.output_frames == (4320 if alignment == "nearest" else 4335)
        assert batch["text"] == "Opening" and batch["text_events"] == tuple(cue.prompt for cue in cues)
        assert [seg[2] for seg in batch["event_segments"][1:]] == frames
        assert batch["event_of_chunk"] == tuple(sum(i * 17 >= f for f in frames) - 1 for i in range(255))


def test_trimming_cannot_discard_an_edit(tmp_path, monkeypatch):
    from gwm_elysium.core import data

    processing = {"text_event_chunk_latent_frames": 5}
    model = Checkpoint(
        tmp_path,
        {
            "chunk_latent_frames": 5,
            "text_events_trained": True,
            "text_event_encoding": "suffix",
            "text_event_position_version": "interleaved-rope-v1",
        },
        {},
    )
    engine = SimpleNamespace(
        checkpoint=model, options=SamplingOptions(), config=SimpleNamespace(data_processing=processing), receipt={}
    )
    rec = {
        "task_id": "t2va_events",
        "text": "Opening",
        "type": "video",
        "sample_frames": 107,
        "sample_width": 640,
        "sample_height": 384,
        "output_frames": 58,
    }
    # The nearest chunk begins at frame 51, but the original control arrives after the requested end.
    with pytest.raises(ValueError, match="outside the output window"):
        requests.Request.prepare(
            dict(rec, events=[{"at_seconds": 2.43, "prompt": "Turn."}]), None, tmp_path / "clip.mp4", engine
        )

    monkeypatch.setattr(data, "probe", lambda path: {"duration": 2.5, "ratio": 640 / 384})
    record = dict(rec, video_path=["a.mp4", "Turn.", "b.mp4"])
    job = requests.Request.prepare(record, None, tmp_path / "clip.mp4", engine)
    with pytest.raises(ValueError, match="after the output ends"):
        job.load(processing)


def test_merged_weights_round_trip_from_local_path(tmp_path, monkeypatch):
    """Live workers must be able to reload a Diffusers model loaded from a Path."""
    from gwm_elysium.live.engine import dit_weights

    tiny_transformer().save_pretrained(tmp_path / "transformer_ref")
    model = MiniMaxH3OmniARTransformer3DModel.from_pretrained(tmp_path, subfolder="transformer_ref")
    paths = (tmp_path / "merged.safetensors", tmp_path / "merged.json")
    monkeypatch.setattr(dit_weights.shutil, "disk_usage", lambda _: SimpleNamespace(free=8 * 2**30))
    dit_weights.save_cache(paths, model, rank=0)
    assert "_name_or_path" not in json.loads(paths[1].read_text())
    restored = dit_weights.load_cache(paths, device="cpu")
    torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)


def packed(opening, first, second, *, with_source=False):
    shape, patch = (1, 1, 25, 4, 4), (1, 2, 2)
    text = torch.cat([opening, first, second])
    ids = (-1,) * len(opening) + (0,) * len(first) + (1,) * len(second)
    source = torch.zeros(shape)
    base = build_ref2va_packed_sequence(
        torch.full((len(text),), MINIMAX_H3_TEXT_TAG),
        [MiniMaxH3VideoReference(source)] if with_source else [],
        [source] if with_source else [],
        *shape[2:],
        0 if with_source else audio_latent_num_frames(90),
        patch,
    )
    layout = build_omni_ar_layout(
        base,
        25,
        5,
        2,
        "general_v2v_events" if with_source else "t2va_events",
        target_latent_shape=shape[2:],
        reference_blocks=(ReferenceBlock("source_video", shape[2:], patch),) if with_source else (),
        qwen_event_ids=ids,
        event_of_chunk=(-1, 0, 0, 1, 1),
    )
    return PreparedOmniInputs(text[None], torch.zeros(layout.num_condition_video_rows, 4), layout, shape, patch, 2)


@pytest.mark.parametrize("cache", [False, True])
def test_later_event_length_and_content_cannot_change_earlier_chunks(cache):
    rng = torch.Generator().manual_seed(42)
    model = tiny_transformer()
    opening, first = torch.randn(19, 8, generator=rng), torch.randn(3, 8, generator=rng)
    short, long = (packed(opening, first, torch.randn(n, 8, generator=rng)) for n in (9, 309))
    video = torch.randn(short.target_shape, generator=rng)
    audio = torch.randn(short.ar_layout.num_audio_rows, 2, generator=rng)

    def sample(inputs):
        return sgf_rollout(
            model,
            inputs,
            video,
            torch.Generator().manual_seed(7),
            initial_audio=audio,
            cache_conditions=cache,
            final_step_size_scale=0.5,
        )

    va, aa = sample(short)
    vb, ab = sample(long)
    assert aa is not None and ab is not None
    split = 2 * short.ar_layout.audio_chunk_bounds[3]
    assert torch.equal(va[:, :, :15], vb[:, :, :15])
    assert torch.equal(aa[:split], ab[:split])
    assert not torch.equal(va[:, :, 15:], vb[:, :, 15:])
    assert not torch.equal(aa[split:], ab[split:])


def test_event_repacking_moves_source_slices_without_moving_the_media_clock():
    opening, first, second = (torch.full((n, 8), float(n)) for n in (9, 3, 7))
    full = packed(opening, first, second, with_source=True)
    old = full.ar_layout
    for event, suffix in [(-1, first[:0]), (0, first), (1, second)]:
        active = full.for_event(event)
        layout = active.ar_layout
        assert torch.equal(active.prompt_embeds[0], torch.cat([opening, suffix]))
        source = layout.reference_blocks[0]
        assert source.span == slice(len(opening) + len(suffix), layout.prefix_rows)
        for chunk, span in enumerate(source.chunk_slices):
            original = old.reference_blocks[0].chunk_slices[chunk]
            assert torch.equal(layout.position_ids[span], old.position_ids[original])
        assert torch.equal(layout.position_ids[layout.prefix_rows :], old.position_ids[old.prefix_rows :])
