"""The standalone planner and live editor use the same API profile and transport."""

import io
import json
from unittest.mock import Mock

import pytest
from PIL import Image

from gwm_elysium.pe import CoreRequest, Settings, api_client, run_core_request
from gwm_elysium.pe.live import LiveConditioningPlanner, PlannerConfig
from gwm_elysium.pe.task_specs import REFERENCE_EDIT

from .prompt_cases import AUDIO, GEN, SUMMARY, example

_, REFERENCE_REPLY = example(REFERENCE_EDIT, 1)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(api_client, "__file__", str(tmp_path / "gwm_elysium/pe/api_client.py"))
    for name in (
        "PE_BASE_URL",
        "PE_API_KEY",
        "PE_MODEL",
        "PE_API_MODEL",
        "PE_MAX_TOKENS",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(api_client.urllib.request, "urlopen", lambda *_a, **_kw: pytest.fail("Unexpected request"))


def answer(fields):
    payload = {"choices": [{"message": {"content": json.dumps(fields)}}]}
    return io.BytesIO(json.dumps(payload).encode())


def test_gemini_opening_and_five_updates_use_only_released_text(monkeypatch):
    from gwm_elysium import Cue, prepare

    monkeypatch.setenv("PE_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PE_API_KEY", "fixture")
    with pytest.raises(ValueError, match="PE_MODEL"):
        Settings.load()
    assert Settings.for_live().model == "Qwen3-VL-8B-Instruct"
    assert Settings.load(backend="gemini").model == LiveConditioningPlanner(PlannerConfig(mode="gemini")).model
    scene = CoreRequest("text_to_av", "A boat at a pier. Water laps against the hull.")
    cues = tuple(Cue(f"P{i}", i * 30000, f"Turn toward buoy number {i}.") for i in range(1, 6))
    opening = {
        "summary": "A small boat floats beside the pier.",
        "continuation": "In soft morning light, the boat rocks on the gentle waves while the camera watches from the dock.",
        "overall_soundscape": "Water laps against the wooden hull.",
        "non_diegetic_music": "N/A",
    }
    updates = [f"The boat turns toward buoy {i}." for i in range(1, 6)]
    send = Mock(side_effect=[answer(opening), *(answer({"update": text}) for text in updates)])
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)
    rewritten = prepare(scene, "clip.mp4", events=cues, duration_ms=180000, alignment="nearest")
    assert (rewritten["sample_width"], rewritten["sample_height"]) == (1344, 768)
    fixed = CoreRequest("t2va", rewritten["text"])
    original = prepare(fixed, "clip.mp4", events=cues, duration_ms=180000, alignment="nearest", pe="off")
    assert original["text"] == rewritten["text"]
    assert [update["prompt"] for update in original["events"]] == [cue.prompt for cue in cues]
    assert [update["prompt"] for update in rewritten["events"]] == updates
    assert [round(update["at_seconds"] * 24) for update in rewritten["events"]] == [714, 1445, 2159, 2873, 3604]
    assert send.call_count == 6
    for index, call in enumerate(send.call_args_list):
        payload = json.loads(call.args[0].data)
        assert payload["model"] == "gemini-3.8-flash"
        assert set(payload) == {"model", "messages", "max_tokens", "temperature"}
        user = payload["messages"][1]["content"][0]["text"]
        assert scene.original in user and opening["summary"] not in user
        assert [cue.prompt in user for cue in cues] == [i < index for i in range(5)]


def test_saved_opening_still_plans_new_edits_with_the_configured_model(monkeypatch):
    from gwm_elysium import Cue, prepare

    monkeypatch.setenv("PE_MODEL", api_client.QWEN4_MODEL)
    monkeypatch.setenv("PE_BASE_URL", "http://localhost:8100/v1")
    update = "The ball comes to a stop."
    send = Mock(side_effect=[answer(GEN), answer({"update": update}), answer({"update": update})])
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)

    scene = CoreRequest("t2va", SUMMARY)
    opening = run_core_request(scene)["model_prompt"]
    cue = Cue("stop", 1000, "Stop it.")
    compiled = prepare(CoreRequest("t2va", opening), "clip.mp4", events=(cue,))
    saved = prepare(scene, "clip.mp4", fields=GEN, events=(cue,))
    assert compiled == saved
    assert compiled["text"] == opening and compiled["events"][0]["prompt"] == update
    for call in send.call_args_list:
        request = call.args[0]
        payload = json.loads(request.data)
        assert request.full_url == "http://localhost:8100/v1/chat/completions"
        assert payload["model"] == api_client.QWEN4_MODEL and payload["reasoning_effort"] == "none"


def test_event_rewrite_preserves_dialogue_and_interruption(monkeypatch):
    from gwm_elysium import Cue, prepare
    from gwm_elysium.harness import Dialogue
    from gwm_elysium.pe import adapter

    dialogue = Dialogue()
    listen = dialogue.begin("t1", "Where is it?", at_ms=2000)
    speech = dialogue.reply("t1", "Look to your left.", at_ms=3000)
    assert speech is not None
    events = (Cue("camera", 1000, speech.prompt), listen, speech, Cue("quote", 4500, "<d>[English] Hello.</d>"))
    monkeypatch.setattr(adapter, "run_core_request", lambda *a, **kw: {"model_prompt": "P0"})
    update = Mock(return_value="The camera looks toward image-left.")
    monkeypatch.setattr(adapter, "rewrite_event", update)
    settings = Settings("https://example.invalid/v1", "gemini-3.8-flash", "test")
    record = prepare(
        CoreRequest("t2va", "A guide."), "clip.mp4", pe="api", settings=settings, events=events, event_pe="rewrite"
    )
    assert update.call_count == 1
    assert [u["prompt"] for u in record["events"]] == [
        update.return_value,
        listen.prompt,
        speech.prompt,
        events[3].prompt,
    ]


def test_shared_transport_and_system_instructions(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "PE_BASE_URL=https://example.invalid/v1/chat/completions\nPE_MODEL=test-model\nPE_API_KEY=test-credential\n"
    )
    send = Mock(side_effect=[answer(GEN), answer(REFERENCE_REPLY)])
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)
    rewrite = run_core_request(CoreRequest("t2v", SUMMARY), max_attempts=1)
    assert SUMMARY in rewrite["model_prompt"]
    camera = LiveConditioningPlanner(PlannerConfig(mode="api", timeout_s=9))
    image = Image.new("RGB", (32, 32))
    result = camera.compile_live_edit(SUMMARY, image, [{"pil": image}])
    assert result["effective_backend"] == "api"
    assert result["overall_soundscape"] == AUDIO["overall_soundscape"]
    assert send.call_count == 2
    requests = [call.args[0] for call in send.call_args_list]
    for request in requests:
        assert request.full_url == "https://example.invalid/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer test-credential"
        assert "Authorization" not in request.headers
    batch, stream = [json.loads(request.data) for request in requests]
    assert batch["model"] == stream["model"] == "test-model"
    assert (batch["max_tokens"], stream["max_tokens"]) == (8192, 1536)
    assert [call.kwargs["timeout"] for call in send.call_args_list] == [120, 9]
    assert batch["messages"][0] == stream["messages"][0]
    assert "reference_guided_editing" in stream["messages"][1]["content"][0]["text"]


def test_endpoint_override_does_not_inherit_a_different_servers_key(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "PE_BASE_URL=https://first.invalid/v1\nPE_API_KEY=first-credential\nPE_MODEL=first-model"
    )
    monkeypatch.setenv("PE_BASE_URL", "https://second.invalid/v1")
    with pytest.raises(ValueError, match="Missing"):
        Settings.load()
    assert Settings.for_live().api_key == ""
    monkeypatch.setenv("PE_API_KEY", "second-credential")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://legacy.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-credential")
    assert Settings.for_live().api_key == "second-credential"
    assert Settings.for_live(base_url="https://legacy.invalid/v1/").api_key == ""
    send = Mock(return_value=answer(REFERENCE_REPLY))
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)
    client = LiveConditioningPlanner(
        PlannerConfig(mode="api", api_base="http://localhost:8000/v1", api_model="local-vlm")
    )
    result = client.compile_live_edit("Replace the ball.", refs=[{"pil": Image.new("RGB", (32, 32))}])
    assert result["effective_backend"] == "api"
    assert send.call_args.args[0].get_header("Authorization") is None


def test_browser_can_use_source_only_edits_before_an_api_is_configured():
    pe = LiveConditioningPlanner(PlannerConfig(mode="api"))
    assert pe.model is None
    assert pe.compile_live_edit("Make it colder.", strict=True)["effective_backend"] == "template"


def test_reference_target_mismatch_fails_without_automatic_revision(monkeypatch):
    planner = LiveConditioningPlanner(PlannerConfig(mode="api", api_base="https://example.invalid/v1"))
    refs = [{"pil": Image.new("RGB", (32, 32)), "source_target": "the left jacket"}]
    subject = REFERENCE_REPLY["subjects"][0]

    def replacement(target):
        return answer(
            {**REFERENCE_REPLY, "subjects": [{**subject, "operation": "replacement", "source_target": target}]}
        )

    send = Mock(side_effect=[replacement("the right hat"), replacement("the left jacket")])
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)
    with pytest.raises(RuntimeError, match="Reference planning failed"):
        planner.compile_live_edit("Change the jacket.", refs=refs, strict=True)
    assert send.call_count == 1
    result = planner.compile_live_edit("Change the jacket.", refs=refs, strict=True)
    assert send.call_count == 2
    assert "replace the left jacket in <Video 1>" in result["compiled_prompt"]
    assert "the right hat" not in result["compiled_prompt"]


def test_quality_rejects_refusals_and_live_retries_after_safe_fallback(monkeypatch):
    monkeypatch.setenv("PE_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("PE_API_KEY", "test-credential")
    payload = {"choices": [{"message": {"refusal": "test-credential", "content": "declined"}}]}
    send = Mock(side_effect=[io.BytesIO(json.dumps(payload).encode()) for _ in range(2)] + [answer(REFERENCE_REPLY)])
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)
    client = LiveConditioningPlanner(PlannerConfig(mode="api"))
    refs = [{"pil": Image.new("RGB", (32, 32))}]
    with pytest.raises(RuntimeError):
        client.compile_live_edit("Replace the ball.", refs=refs, strict=True)
    result = client.compile_live_edit("Replace the ball.", refs=refs)
    assert result["effective_backend"] == "rule_fallback"
    assert result["fallback_reason"] and "test-credential" not in json.dumps(result)
    assert client.compile_live_edit("Replace the ball.", refs=refs)["effective_backend"] == "api"
    assert send.call_count == 3


def test_qwen4_live_and_offline_share_the_non_thinking_endpoint(monkeypatch):
    from gwm_elysium import prepare

    monkeypatch.setenv("OPENAI_BASE_URL", "https://legacy.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")
    monkeypatch.setenv("PE_MODEL", "previous-model")
    send = Mock(side_effect=[answer(GEN), answer(REFERENCE_REPLY), answer("red ball")])
    monkeypatch.setattr(api_client.urllib.request, "urlopen", send)
    record = prepare(CoreRequest("t2v", SUMMARY), "out.mp4", pe="qwen4")
    assert SUMMARY in record["text"]
    camera = LiveConditioningPlanner(PlannerConfig(mode="qwen4"))
    frame = Image.new("RGB", (48, 32))
    refs = [{"pil": frame}]
    live = camera.compile_live_edit(SUMMARY, frame, refs)
    assert live["effective_backend"] == "qwen4" and live["model"] == api_client.QWEN4_MODEL
    assert camera.compile_live_edit(SUMMARY, frame, refs)["cache_hit"]
    camera.identify_point(frame, 0.5, 0.5)
    requests = [call.args[0] for call in send.call_args_list]
    offline, edit, point = [json.loads(r.data) for r in requests]
    for req, payload in zip(requests, (offline, edit, point), strict=True):
        assert req.full_url == "http://127.0.0.1:8001/v1/chat/completions"
        assert req.get_header("Authorization") is None
        assert payload["model"] == "Qwen/Qwen4-35B-A3B-FP8"
        assert payload["reasoning_effort"] == "none" and payload["top_p"] == 0.85
    assert offline["response_format"] == edit["response_format"] == {"type": "json_object"}
    assert edit["messages"][1]["content"][2]["image_url"]["url"].startswith("data:image/jpeg")
    assert "response_format" not in point


def test_shared_qwen_holds_encoder_locks_and_receives_frames_before_references():
    import threading
    from contextlib import contextmanager

    import torch

    gpu_lock = threading.Lock()
    qwen_lock = threading.Lock()

    @contextmanager
    def full_layers():
        assert gpu_lock.locked() and qwen_lock.locked()
        yield

    processor = Mock()
    processor.return_value.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
    processor.batch_decode.return_value = [json.dumps(REFERENCE_REPLY)]
    model = Mock()
    model.parameters.return_value = iter([torch.zeros(1)])
    model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
    pe = LiveConditioningPlanner(
        PlannerConfig(mode="shared"),
        shared_model=model,
        shared_processor=processor,
        outer_lock=gpu_lock,
        shared_lock=qwen_lock,
        shared_context=full_layers,
    )
    frames = [Image.new("RGB", (24, 24), color) for color in ("red", "blue")]
    refs = [{"pil": Image.new("RGB", (16, 16), "green")}]
    result = pe.compile_live_edit(SUMMARY, frames, refs, strict=True)
    assert not gpu_lock.locked() and not qwen_lock.locked()
    assert result["effective_backend"] == "shared"
    assert result["summary"].endswith(REFERENCE_REPLY["summary"])
    images = processor.call_args.kwargs["images"]
    assert images == [*frames, refs[0]["pil"]]
    assert processor.batch_decode.call_args.args[0].tolist() == [[3, 4]]
