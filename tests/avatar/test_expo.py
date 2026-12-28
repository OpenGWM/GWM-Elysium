"""One-to-one stage behavior using the packaged world cards."""

import json
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock

from gwm_elysium.avatar import expo
from gwm_elysium.avatar.phrasing import ACTIONS
from gwm_elysium.harness import Turn
from gwm_elysium.pe.api_client import Settings

CARDS = json.loads((Path(expo.__file__).parent / "web/avatars.json").read_text())
CARD = next(card for card in CARDS if card["id"] == "av-room")
CHAT = Settings("http://localhost:8000/v1", "chat", "", backend="qwen4")


def test_exhibition_conversation_starts_early_and_settles_the_move(monkeypatch):
    release = Event()

    def event(text):
        delta = {"choices": [{"delta": {"content": text}}]}
        return b"data: " + json.dumps(delta).encode() + b"\n"

    class Stream(BytesIO):
        def __iter__(self):
            yield event('{"a":"hold_drink","d":["我最喜欢草莓芝士奶盖啦。"')
            assert release.wait(3)
            yield event(',"你平时喜欢喝什么呀？"]}')

    send = Mock(return_value=Stream())
    monkeypatch.setattr("urllib.request.urlopen", send)
    history = (
        Turn("0", "最早的问题"),
        Turn("1", "你好", "嗨"),
        Turn("2", "开店了吗"),
        Turn("3", "卖什么", "奶茶", True),
    )
    parts = expo.replies(CARD, "哪一杯最好喝？", history, CHAT)
    opening = next(parts)
    assert opening.line == "我最喜欢草莓芝士奶盖啦。"
    assert opening.action == ACTIONS["hold_drink"]
    assert opening.ambience == CARD["sound"]
    release.set()
    (tail,) = parts
    assert tail.line == "你平时喜欢喝什么呀？"
    assert "lowers the drink cup" in tail.action
    body = json.loads(send.call_args.args[0].data)
    system, visitor = (item["content"] for item in body["messages"])
    assert "甜甜" in system and "宝子" not in system
    assert "lean_closer" not in system and "shy_cover_face" not in system
    assert "最早的问题" not in visitor
    assert "访客：卖什么\n你：奶茶" in visitor and visitor.endswith("访客说：哪一杯最好喝？")
    assert body["temperature"] == 0.7 and body["max_tokens"] == 110 and body["stream"]


def test_idle_and_gestures_preserve_the_cards_framing_and_voice():
    for card in CARDS:
        assert expo.make_persona(card).voice == card["voice"]
        assert expo.idle(card, 0) == expo.idle(card, 2)
        assert expo.idle(card, 3) != expo.idle(card, 2)
        assert expo.idle(card, 3).line == ""
    assert expo.gesture(CARD, "lean_closer") == ACTIONS["tilt_head_smile"]
    half = dict(CARD, framing="half", gender="male")
    assert expo.gesture(half, "lean_closer").startswith("He nods")
    assert "his head" in expo.gesture(half, ACTIONS["shy_cover_face"])


def test_suggested_questions_reflect_the_scene_and_omit_repeats(monkeypatch):
    call = Mock(return_value=('{"t":["今天好吗？","好喝吗？","「好喝吗？」","怎么做的？"]}', "id"))
    monkeypatch.setattr(expo, "call_chat", call)
    history = (Turn("1", "今天好吗？", "挺好呀"),)
    assert expo.suggest(dict(CARD, hold="一杯抹茶"), history, CHAT) == ["好喝吗？", "怎么做的？"]
    cfg, messages, temperature = call.call_args.args
    assert cfg.max_tokens == 90 and cfg.timeout == 4 and temperature == 0.8
    assert "一杯抹茶" in messages[-1]["content"]
