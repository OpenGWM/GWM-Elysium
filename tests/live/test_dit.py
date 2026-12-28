"""Run real four-step AV denoising and a hot edit on a tiny CPU transformer."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from gwm_elysium.core.ar.layout import ReferenceBlock, build_omni_ar_layout
from gwm_elysium.core.ar.native import PreparedOmniInputs
from gwm_elysium.core.ar.sgf import sgf_rollout
from gwm_elysium.core.preparation import request_generator
from gwm_elysium.live.engine.av_dit import AVOmniDiT
from gwm_elysium.live.engine.dit_backends import Runtime
from gwm_elysium.live.engine.dit_denoise import ChunkSampler
from gwm_elysium.live.engine.dit_layers import DiTLayers
from gwm_elysium.live.engine.dit_prefill import VideoHistory
from gwm_elysium.live.engine.dit_schedule import ScheduleTables
from gwm_elysium.live.engine.dit_worker import DT, RecoverableEditError
from gwm_elysium.live.engine.positions import session_metadata
from gwm_elysium.models.minimax_h3_ar_transformer3d import MiniMaxH3OmniARTransformer3DModel
from gwm_elysium.pipeline.latents import patchify_video_latents
from gwm_elysium.pipeline.minimax_h3_packing import build_ref2va_packed_sequence, frame_position_grid
from gwm_elysium.pipeline.references import MiniMaxH3ImageReference


@pytest.fixture
def tiny_model():
    return (
        MiniMaxH3OmniARTransformer3DModel(
            num_attention_heads=2,
            attention_head_dim=16,
            hidden_size=32,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=48,
            text_dim=8,
            freq_dim=8,
            time_embed_hidden_dim=16,
            time_embed_dim=8,
            rope_freq_dim=2,
        )
        .to(DT)
        .eval()
        .requires_grad_(False)
    )


@pytest.fixture
def dit(monkeypatch, tiny_model):
    # Keep history in CPU RAM. Only the CUDA transfer streams are removed.
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(VideoHistory, "start", lambda self, window: None)
    args = SimpleNamespace(video_shift=12.0, audio_shift=3.0, graph=False, attn_split=False)
    runtime = Runtime("sdpa_eager", 90.0, False, False, False)
    model = deepcopy(tiny_model)
    saved = {"text_timestep": 0.0, "sgf_final_step_size_scale": 0.5}
    dit = AVOmniDiT.__new__(AVOmniDiT)
    dit.session = None
    dit.dev, dit.model = torch.device("cpu"), model
    dit.rank = dit.r = 0
    dit.tables = ScheduleTables(model, dit.dev, saved, args)
    dit.layers = DiTLayers(model, args, dit.dev, 0, [0], None, runtime)
    dit.history = VideoHistory(dit.layers, dit.tables, "sliding_local")
    dit.sampler = ChunkSampler(dit.layers, dit.tables, "sliding_local")
    return dit


def test_four_steps_and_clean_commit_share_history_window(monkeypatch, dit):
    session = SimpleNamespace(width=32, height=32, kv_window=2, audio_enabled=True, refresh_chunks=0, epoch=7)
    tags = torch.ones(3, dtype=torch.long)
    text = torch.randn(3, 8, dtype=DT)
    dit.start_session(session_metadata(session, 16, tags), text)
    prompt = dit.session.g_k
    with pytest.raises(RecoverableEditError):
        dit.update_global(torch.empty(4097, 8, dtype=DT), tags)
    assert dit.session.g_k is prompt

    seen = []
    original = dit.layers.refine

    def refine(x, past):
        if past:
            seen.append(len(past[0]))
        return original(x, past)

    monkeypatch.setattr(dit.layers, "refine", refine)
    calls = []
    dit.model.proj_out.register_forward_hook(lambda *args: calls.append(True))
    for chunk, rows in enumerate((58, 56, 56)):
        if chunk == 2:
            dit.update_global(-text, tags)
            dit.end_session(epoch=6)
        video, audio, _, _ = dit.process_chunk(chunk, 111, 12.0, 3.0, text, tags, torch.randn(5, 96))
        assert video.shape == (5, 96) and audio.shape == (rows, 32)
        assert torch.isfinite(video).all() and torch.isfinite(audio).all()
        assert len(dit.session.clean_hist) == 1
    assert seen == [1, 2, 2]  # global plus at most W-1 source chunks
    assert len(calls) == 3 * (4 + 1)
    dit.end_session(epoch=7)
    assert dit.session is None


@pytest.mark.parametrize("defer_commit", [False, True], ids=["local", "worker"])
def test_graph_warmup_only_shortens_the_disposable_session(dit, defer_commit):
    session = SimpleNamespace(width=32, height=32, kv_window=2, audio_enabled=True, refresh_chunks=9)
    text = torch.zeros(3, 8, dtype=DT)
    tags = torch.zeros(3, dtype=torch.long)
    source = torch.zeros(5, 96)
    calls = []
    dit.model.proj_out.register_forward_hook(lambda *args: calls.append(True))
    for warmup, steps in [(True, 1), (False, 4)]:
        dit.start_session(session_metadata(session, 16, tags, warmup=warmup), text)
        for chunk, rows in enumerate((58, 56)):
            calls.clear()
            _, audio, _, commit = dit.process_chunk(
                chunk, 42 + chunk, 12.0, 3.0, text, tags, source, defer_commit=defer_commit
            )
            assert audio.shape == (rows, 32)
            if defer_commit:
                assert len(calls) == steps
                dit.sampler.commit_chunk(commit)
            assert len(calls) == steps + 1
        dit.end_session()


def test_window_changes_replan_attention_without_reallocating_keys(dit):
    cache = dit.sampler.cache

    def prepare(window):
        return cache.ensure(
            16,
            58,
            4000,
            8,
            use_graph=True,
            local_fn=dit.layers.local,
            pair_temb_fn=dit.tables.pair_time,
            split_fn=lambda rows, length, cap: length,
            window_chunks=window,
        )

    short, long = prepare(2), prepare(8)
    assert short.kbuf is long.kbuf
    assert short.split < long.split
    assert prepare(2) is short


@pytest.mark.parametrize("height,width", [(32, 64), (64, 32)])
def test_portrait_chunks_follow_the_offline_ti2va_clock_and_noise(dit, tiny_model, height, width):
    """Six 17-frame chunks cover a four-second clip; the source history must stay empty."""
    rng = request_generator(42)
    h, w = height // 16, width // 16
    shape, patch = (1, 24, 30, h, w), (1, 2, 2)
    anchor = torch.randn((1, 24, 1, h, w), generator=rng)
    text, tags = torch.randn(3, 8, dtype=DT), torch.tensor([1, 0, 1])
    base = build_ref2va_packed_sequence(tags, [MiniMaxH3ImageReference(anchor)], [anchor], *shape[2:], 170, patch)
    layout = build_omni_ar_layout(
        base,
        30,
        5,
        8,
        "ti2va",
        target_latent_shape=shape[2:],
        reference_blocks=(ReferenceBlock("source_image", (1, h, w), patch),),
    )
    rows = patchify_video_latents(anchor, patch)
    prepared = PreparedOmniInputs(text[None], rows, layout, shape, patch, 32)
    after_anchor = rng.get_state()
    video, audio = sgf_rollout(
        tiny_model,
        prepared,
        torch.randn(shape, generator=rng),
        rng,
        initial_audio=torch.randn((layout.num_audio_rows, 32), generator=rng),
        video_shift=12,
        audio_shift=3,
        final_step_size_scale=0.5,
        cache_conditions=True,
    )

    session = SimpleNamespace(
        first_frame=anchor, width=width, height=height, audio_enabled=True, kv_window=8, refresh_chunks=15
    )
    grid, _ = frame_position_grid(h, w, 2, 2)
    meta = session_metadata(session, 16, tags, [grid])
    meta.update(noise_state=after_anchor, max_chunks=layout.num_chunks)
    dit.start_session(meta, text, rows)
    chunks = [dit.process_chunk(i, 42, 12, 3, None, None, None) for i in range(layout.num_chunks)]
    assert not dit.session.v2v_hist
    assert torch.equal(rng.get_state(), dit.session.generator.get_state())
    torch.testing.assert_close(torch.cat([c[0] for c in chunks]), patchify_video_latents(video, patch))
    torch.testing.assert_close(torch.cat([c[1] for c in chunks]), audio)
