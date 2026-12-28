"""Exercise chat streaming in the CLI and across successive visitor turns."""

import json
from http.client import HTTPResponse
from io import BytesIO
from socket import socketpair
from threading import Event
from unittest.mock import Mock

import pytest
from PIL import Image

from gwm_elysium.avatar import AvatarSession, Persona, plan_reply, stream_reply
from gwm_elysium.cli import main
from gwm_elysium.pe.api_client import Settings

CHAT = Settings("https://chat.example/v1", "chat", "")


def event(content):
    message = {"choices": [{"delta": {"content": content}}]}
    return b"data: " + json.dumps(message, ensure_ascii=False).encode() + b"\r\n\r\n"


def chunked(*chunks):
    wire = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
    for chunk in chunks:
        wire += f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n"
    reader, writer = socketpair()
    with reader, writer:
        writer.sendall(wire + b"0\r\n\r\n")
        response = HTTPResponse(reader)
        response.begin()
    return response


def test_ask_closes_at_first_line_across_split_utf8_and_quoted_words(monkeypatch, tmp_path, capsys):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (32, 32)).save(photo)
    monkeypatch.setenv("AVATAR_CHAT_BASE_URL", CHAT.base_url)
    fragment = event('{"a":"wave","d":["欢迎说\\"你好')
    cut = fragment.index("欢".encode()) + 1
    response = chunked(fragment[:cut], fragment[cut:], event('\\"！"'), event(',"第二句。"]}'))
    send = Mock(return_value=response)
    monkeypatch.setattr("urllib.request.urlopen", send)
    main(["avatar", "--portrait", str(photo), "--ask", "说什么？", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["line"] == '欢迎说"你好"！'
    assert "waves at the camera" in plan["prompt"] and "第二句" not in plan["prompt"]
    assert response.closed and send.call_count == 1


def test_first_line_can_play_before_the_remainder_is_available(monkeypatch):
    release = Event()

    class ChatStream(BytesIO):
        def __iter__(self):
            yield event('{"a":"nod_smile","d":["下午六点闭馆。"')
            assert release.wait(3), "The renderer never received the first line"
            yield event(',"明天也一样。"]}')
            yield b"data: [DONE]\n"

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: ChatStream())
    session = AvatarSession("portrait.png")
    session.begin("one", "几点闭馆？", 0, "listen.mp4")
    lines = session.plan_stream(CHAT)
    first = next(lines)
    assert first.line == "下午六点闭馆。"
    assert session.reply("one", first, 100, "one.mp4")
    assert session.played("one", first.line, 4000, visible_frame="last.png")
    release.set()
    more = list(lines)
    assert [p.line for p in more] == ["明天也一样。"]
    assert session.clip(more[0], "two.mp4").first_frame.name == "last.png"
    assert session.dialogue.history[0].heard == first.line


def test_new_turn_discards_the_old_tail(monkeypatch):
    response = BytesIO(event('{"a":"wave","d":["欢迎参观。","今天想先看什么？"]}'))
    monkeypatch.setattr("urllib.request.urlopen", Mock(return_value=response))
    session = AvatarSession("portrait.png")
    session.begin("one", "你好。", 0, "listen.mp4")
    replies = session.plan_stream(CHAT)
    first = next(replies)
    session.begin("two", "请稍等。", 100, "listen2.mp4")
    assert not list(replies)
    assert session.reply("one", first, 150, "stale.mp4") is None


def test_retry_only_before_committing_a_spoken_line(monkeypatch):
    empty = event('{"a":"wave","d":[]}')
    first = event('{"a":"nod_smile","d":["你好！"')
    send = Mock(side_effect=[BytesIO(empty), BytesIO(first + b"data: malformed\n")])
    monkeypatch.setattr("urllib.request.urlopen", send)
    assert [part.line for part in stream_reply(Persona(), "你好", CHAT)] == ["你好！"]
    assert send.call_count == 2
    send.reset_mock()
    send.side_effect = [BytesIO(empty), BytesIO(empty)]
    with pytest.raises(ValueError, match="spoken line"):
        plan_reply(Persona(), "你好", CHAT)
    assert send.call_count == 2


def test_replicas_prefer_the_last_live_endpoint(monkeypatch):
    settings = Settings("https://one.example/v1,https://two.example/v1", "chat", "")
    reply = event('{"a":"wave","d":["你好。"]}')
    send = Mock(side_effect=[ConnectionRefusedError(), BytesIO(reply), BytesIO(reply)])
    monkeypatch.setattr("urllib.request.urlopen", send)
    for _ in range(2):
        assert plan_reply(Persona(), "你好", settings).line == "你好。"
    assert [request.args[0].host for request in send.call_args_list] == ["one.example", "two.example", "two.example"]
