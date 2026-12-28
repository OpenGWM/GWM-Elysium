"""Portrait continuity, private dialogue context and four-step input preparation."""

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from gwm_elysium.avatar import AvatarSession, LocalRenderer, Performance, Persona
from gwm_elysium.cli import main
from gwm_elysium.pe.api_client import Settings


def test_scripted_pe_keeps_exact_words_and_never_needs_chat(tmp_path, monkeypatch, capsys):
    portrait = tmp_path / "face.png"
    Image.new("RGB", (32, 64)).save(portrait)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: pytest.fail("Unexpected model call"))
    base = ["avatar", "--portrait", str(portrait), "--dry-run"]
    line = "好的，明天  8 点见！"
    main([*base, "--say", line, "--action", "The speaker waves."])
    prompt = json.loads(capsys.readouterr().out)["prompt"]
    assert prompt.index(f"<d>[Chinese] {line}</d>") < prompt.index("The speaker waves.")
    assert "<Picture 2>" not in prompt
    main([*base, "--listen", "--turbo-url", "http://localhost/generate"])
    listen = json.loads(capsys.readouterr().out)["prompt"]
    assert "<Picture 2>" in listen and "<d>" not in listen and "lips stay closed" in listen


def test_interruption_preserves_only_the_visible_frame_and_audible_prefix(tmp_path, monkeypatch):
    role = Persona(role="You are a guide.", facts=("The museum closes at six.",), language="English")
    session = AvatarSession("portrait.png", role, identity_reference=True)
    session.begin("a", "When do you close?", 0, "listen.mp4")
    first = session.reply("a", Performance("At six tonight."), 200, "a.mp4", visible_frame="listen.png")
    assert first and first.first_frame == Path("listen.png")
    visible = tmp_path / "visible.png"
    assert session.played("a", "At six", 1500, visible_frame=visible)
    listen = session.begin("b", "And tomorrow?", 1600, "b-listen.mp4")
    assert listen.first_frame == visible
    assert not session.played("a", "At six tonight.", 1700, visible_frame="unseen.png", finished=True)
    assert session.reply("a", Performance("Late"), 1700, "late.mp4", visible_frame="old.png") is None

    def chat(req, timeout):
        body = json.loads(req.data)
        messages = body["messages"]
        assert (body["temperature"], body["max_tokens"], timeout) == (0.7, 180, 8)
        assert role.role in messages[0]["content"]
        request = json.loads(messages[1]["content"])
        assert request["visitor"] == "And tomorrow?"
        assert request["facts"] == list(role.facts)
        assert request["history"] == [{"visitor": "When do you close?", "heard": "At six", "interrupted": True}]
        answer = {"content": '{"line":"At six again.","action":"The guide smiles."}'}
        return BytesIO(json.dumps({"choices": [{"message": answer}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", chat)
    answer = session.plan(Settings("http://localhost", "chat", "", max_tokens=180, timeout=8))
    clip = session.reply("b", answer, 2100, "b.mp4")
    assert clip and clip.first_frame == visible and clip.portrait == Path("portrait.png")
    assert "<d>[English] At six again.</d>" in clip.prompt
    assert role.facts[0] not in clip.prompt


def test_action_model_receives_only_stage_direction(monkeypatch, tmp_path, capsys):
    photo = tmp_path / "portrait.png"
    Image.new("RGB", (32, 32)).save(photo)
    monkeypatch.setenv("AVATAR_CHAT_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("AVATAR_PE_BASE_URL", "http://localhost:8002/v1")
    monkeypatch.setenv("AVATAR_CHAT_API_KEY", "chat-only")
    for key in ("AVATAR_PE_API_KEY", "AVATAR_CHAT_MODEL", "AVATAR_PE_MODEL"):
        monkeypatch.delenv(key, raising=False)

    def urlopen(request, timeout):
        body = json.loads(request.data)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        if request.full_url == "http://localhost:8001/v1/chat/completions":
            assert (body["temperature"], body["max_tokens"], timeout) == (0.7, 110, 5)
            assert request.get_header("Authorization") == "Bearer chat-only"
            assert body["response_format"] == {"type": "json_object"} and body["stream"]
            answer = json.dumps({"a": "wave", "d": ["早上好。"]})
        else:
            assert request.full_url == "http://localhost:8002/v1/chat/completions"
            assert (body["temperature"], body["max_tokens"], timeout) == (0.2, 90, 4)
            assert not request.get_header("Authorization")
            context = json.loads(body["messages"][1]["content"])
            assert context == {"direction": "She waves at the camera with a bright smile", "setting": Persona.setting}
            assert "response_format" not in body and "stream" not in body
            answer = "Line 1: The speaker waves.\nLine 2: Leaves rustle."
        data = {"choices": [{"message": {"content": answer}}]}
        return BytesIO(json.dumps(data).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    main(["avatar", "--portrait", str(photo), "--ask", "你好", "--rewrite-action", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["line"] == "早上好。"
    assert "<d>[Chinese] 早上好。</d> The speaker waves." in plan["prompt"]
    assert "overall_soundscape: Leaves rustle." in plan["prompt"]


def test_local_renderer_reuses_sampler_and_prepares_real_first_frame(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from gwm_elysium.sampling import causal

    jobs = []
    engines = []

    def sampler(checkpoint, options):
        config = SimpleNamespace(data_processing=checkpoint.config["data_processing"])
        engine = SimpleNamespace(
            options=options, checkpoint=checkpoint, receipt={}, config=config, sample_one=jobs.append
        )
        engines.append(engine)
        return engine

    monkeypatch.setattr(causal, "CausalSampler", sampler)
    portrait = tmp_path / "portrait.png"
    visible = tmp_path / "visible.png"
    Image.new("RGB", (480, 832), "blue").save(portrait)
    Image.new("RGB", (480, 832), "red").save(visible)
    local = LocalRenderer(Path(__file__).resolve().parents[2] / "checkpoints" / "GWM-Elysium-v1")
    session = AvatarSession(portrait)
    local(session.begin("a", "你好", 0, tmp_path / "listen.mp4"))
    reply = session.reply("a", Performance("你好。"), 1000, tmp_path / "answer.mp4", visible_frame=visible)
    assert reply
    local(reply)
    assert len(engines) == 1
    assert [job.sample["src_images"] for job in jobs] == [[str(portrait)], [str(visible)]]
    for job in jobs:
        assert job.task.task_id == "ti2va" and job.output_frames == 96
        batch = job.load(engines[0].config.data_processing)
        assert len(batch["src_pixel_values"]) == 1 and not batch["ref_pixel_values"]
