"""Browser playback and visual plan reuse on a single dialogue connection."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from PIL import Image

from gwm_elysium.avatar import Performance
from gwm_elysium.avatar.conversation import Conversation
from gwm_elysium.avatar.stage import Stage
from gwm_elysium.avatar.stream import fragments, make_shot
from gwm_elysium.live.options import parse_args

AVATAR = ["--mode", "avatar", "--model-dir", "base", "--checkpoint", "ckpt"]


def test_avatar_native_override_needs_no_tae_weights():
    args = parse_args([*AVATAR, "--profile", "8gpu_h200", "--decode", "exact"])
    assert (args.width, args.height, args.rope_mode) == (768, 1344, "auto")
    assert args.fp8 and args.graph and args.dist_vae_decode and args.audio
    assert args.decode == "exact"


def test_avatar_uses_downloaded_weights_and_keeps_file_rendering_native(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TAE", raising=False)
    weights = tmp_path / "weights/TAEH3/taeh3.safetensors"
    weights.parent.mkdir(parents=True)
    weights.touch()
    args = parse_args(AVATAR)
    assert args.decode == "taeh3" and tmp_path / args.taeh3_model == weights
    monkeypatch.setenv("TAE", str(weights))
    assert parse_args(AVATAR).taeh3_model == str(weights)
    offline = parse_args(
        [
            "--mode",
            "quality",
            "--model-dir",
            "base",
            "--checkpoint",
            "ckpt",
            "--input",
            "in.mp4",
            "--output",
            "out.mp4",
            "--instruction",
            "Light the room.",
        ]
    )
    assert offline.decode == "exact" and not offline.taeh3_model


@pytest.mark.parametrize("profile", ["1gpu_h200", "4gpu_ada", "8gpu_h200", "16gpu_h200"])
def test_avatar_profiles_default_to_tae_video_only(tmp_path, profile):
    weights = tmp_path / "taeh3.safetensors"
    weights.touch()
    args = parse_args([*AVATAR, "--profile", profile, "--taeh3-model", str(weights)])
    stage = Stage("av-room")
    shot = make_shot(SimpleNamespace(args=args), "a", "Hello", "你好", "turn", stage, 0, None)
    assert shot.session.decode_mode == "taeh3"
    assert not args.taeh3_encode and shot.session.audio_enabled
    assert (shot.session.width, shot.session.height, shot.session.output_frames) == (768, 1344, 96)


def test_mux_init_can_arrive_before_codec_profile():
    sink = Mock(mime=None, closed=False)

    def announce(_timeout):
        sink.mime = 'video/mp4; codecs="avc1.42C01F, mp4a.40.2"'
        return sink.mime

    sink.wait_mime.side_effect = announce
    sink.read_from.side_effect = [(b"init", 4, False), (b"body", 8, True)]
    session = SimpleNamespace(sink=sink, ready=Mock(), done_ev=Mock(), error=None)

    async def consume():
        return [item async for item in fragments(session)]

    data = asyncio.run(consume())
    assert data == [(sink.mime, b"init"), (sink.mime, b"body")]
    assert sink.mime and "mp4a" in sink.mime


def test_outfit_becomes_the_anchor_and_held_item_expires():
    actor = Stage("av-room")
    opening = actor.frame
    _, action = actor.change({"type": "wear", "id": "wear-denim", "text": "换上外套", "action": "a denim jacket"})
    prompt = actor.prompt(Performance("换好啦。", action))
    assert actor.references[0] is actor.portrait
    assert "denim jacket" in prompt and prompt.count("<d>[Chinese] 换好啦。</d>") == 1
    tail = opening.copy()
    actor.advance(tail)
    _, action = actor.change({"type": "hold", "id": "hold-apple", "text": "给你一个苹果", "action": "a red apple"})
    assert actor.references[0] is tail
    assert "<Picture 4>" in action and len(actor.references) == 3
    actor.advance(None)
    actor.advance(None)
    assert list(actor.items) == ["wear"]
    assert "<Picture 4>" not in actor.prompt(Performance("谢谢你。", "She smiles."))


def test_refresh_follows_playback_across_lookahead_and_interruption(monkeypatch):
    args = parse_args([*AVATAR, "--profile", "8gpu_h200", "--decode", "exact"])
    stage = Stage("av-room")
    stage.change({"type": "wear", "id": "wear-denim", "text": "试试这件。"})
    stage.advance(Image.new("RGB", (8, 8), "blue"))
    chat = Conversation(AsyncMock(), SimpleNamespace(args=args), None, None, stage)

    async def render(ws, host, lock, shot):
        shot.session.recorded_rgb.append(np.zeros((shot.session.output_frames, 8, 8, 3), dtype=np.uint8))

    monkeypatch.setattr("gwm_elysium.avatar.conversation.stream_shot", render)

    async def exercise():
        for _ in range(3):
            clip = await chat.play(Performance())
            chat.played({"id": clip.key, "finished": True, "elapsed_ms": 4000})
        listening = await chat.play(Performance())
        assert listening.session.output_frames == 72
        queued = await chat.play(Performance())
        np.testing.assert_array_equal(queued.session.first_frame, np.asarray(stage.identity))

        # Only one second of the listening clip played. Discard the speculative refresh.
        chat.played({"id": listening.key, "finished": False, "elapsed_ms": 1000})
        await chat.interrupt()
        speaking = await chat.play(Performance("你好呀！"))
        assert speaking.anchor_age == 13 * 24 and speaking.session.output_frames == 96
        assert not speaking.session.first_frame.any()
        chat.played({"id": speaking.key, "finished": True, "elapsed_ms": 4000})
        refreshed = await chat.play(Performance())
        assert refreshed.anchor_age == 0 and len(refreshed.session.refs) == 2
        np.testing.assert_array_equal(refreshed.session.first_frame, np.asarray(stage.identity))

    asyncio.run(exercise())
