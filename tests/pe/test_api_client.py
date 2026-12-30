"""Chat requests, retry policy, credentials and response repair."""

import io
import json
import urllib.error
from dataclasses import replace
from email.message import Message
from unittest.mock import Mock

import pytest

from gwm_elysium.pe import CoreRequest, Settings
from gwm_elysium.pe import api_client as api
from gwm_elysium.pe.task_specs import CORE_VERSION

from .prompt_cases import GEN, SUMMARY, example

CFG = Settings("http://example.invalid", "mock-model", "mock-credential")


def test_repair_and_backoff(monkeypatch):
    chat = Mock(
        side_effect=[
            TimeoutError(),
            urllib.error.HTTPError("", 503, "busy", Message(), None),
            ("not JSON", "one"),
            ('{"summary":"a"}', "two"),
            (json.dumps(GEN), "three"),
        ]
    )

    sleeps = []
    monkeypatch.setattr(api, "call_chat", chat)
    monkeypatch.setattr(api.time, "sleep", sleeps.append)
    result, meta = api.run_with_validation(CoreRequest("t2v", SUMMARY), "sys", [], CFG)
    assert result.startswith("subject_definitions:")
    assert meta == {
        "model": CFG.model,
        "task_family": "text_to_av",
        "audio_mode": "none",
        "attempts": 5,
        "compiler_version": CORE_VERSION,
        "request_ids": ["one", "two", "three"],
    }
    assert 1 <= sleeps[0] <= 1.5 and 2 <= sleeps[1] <= 2.5
    calls = [call.args[1] for call in chat.call_args_list]
    assert [len(call) for call in calls] == [2, 2, 2, 4, 4]
    assert calls[-1][-2]["role"] == "assistant"
    assert "continuation" in calls[-1][-1]["content"]


def test_reference_repair_names_the_target_field_and_literal_subject_tag(monkeypatch):
    request, valid = example("reference_guided_editing", 2)
    wrong_target = {**valid, "subjects": [{**valid["subjects"][0], "operation": "identity_reference"}]}
    missing_tag = {**valid, "summary": SUMMARY}
    chat = Mock(side_effect=[(json.dumps(row), str(i)) for i, row in enumerate((wrong_target, missing_tag, valid))])
    monkeypatch.setattr(api, "call_chat", chat)

    prompt, meta = api.run_with_validation(request, "sys", [], CFG)
    assert meta["attempts"] == 3
    target, tag = [call.args[1][-1]["content"] for call in chat.call_args_list[1:]]
    assert "source_target" in target and "null" in target
    assert "summary" in tag and "(<Subject 1>)" in tag
    assert valid["summary"] in prompt


def test_chat_request(monkeypatch):
    response = io.BytesIO(json.dumps({"id": "id", "choices": [{"message": {"content": "{}"}}]}).encode())
    urlopen = Mock(return_value=response)
    monkeypatch.setattr(api.urllib.request, "urlopen", urlopen)
    cfg = replace(CFG, base_url="https://example.invalid/v1/")
    assert api.call_chat(cfg, [], 0.2) == ("{}", "id")
    request = urlopen.call_args.args[0]
    urlopen.assert_called_once_with(request, timeout=120)
    assert request.full_url == "https://example.invalid/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer " + cfg.api_key
    assert "Authorization" not in request.headers
    assert cfg.api_key not in repr(cfg)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_permanent_http_errors(monkeypatch, status):
    error = urllib.error.HTTPError("unused", status, CFG.api_key, Message(), None)
    chat = Mock(side_effect=error)
    monkeypatch.setattr(api, "call_chat", chat)
    monkeypatch.setattr(api.time, "sleep", lambda _: pytest.fail("Permanent status retried"))
    with pytest.raises(RuntimeError, match=f"HTTP {status}") as caught:
        api.run_with_validation(CoreRequest("t2v", SUMMARY), "sys", [], CFG)
    assert chat.call_count == 1 and CFG.api_key not in str(caught.value)


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_transient_http_errors(monkeypatch, status):
    headers = Message()
    headers["Retry-After"] = "17"
    error = urllib.error.HTTPError("unused", status, "busy", headers, None)
    chat = Mock(side_effect=[error, (json.dumps(GEN), "id")])
    monkeypatch.setattr(api, "call_chat", chat)
    sleeps = []
    monkeypatch.setattr(api.time, "sleep", sleeps.append)
    _, meta = api.run_with_validation(CoreRequest("t2v", SUMMARY), "sys", [], CFG)
    assert meta["attempts"] == 2 and 17 <= sleeps[0] <= 17.5


def test_retry_after_date(monkeypatch):
    monkeypatch.setattr(api.time, "time", lambda: 0)
    assert 10 <= api.retry_delay(1, {"Retry-After": "Thu, 01 Jan 1970 00:00:10 GMT"}) <= 10.5
    assert 4 <= api.retry_delay(3, {"Retry-After": "invalid"}) <= 4.5


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"choices": []},
        {"choices": {}},
        {"choices": [None]},
        {"choices": [{}]},
        {"choices": [{"message": "unexpected"}]},
        {"choices": [{"message": {"content": None}}]},
    ],
)
def test_invalid_chat_shapes(monkeypatch, payload):
    response = io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr(api.urllib.request, "urlopen", Mock(return_value=response))
    with pytest.raises(ValueError):
        api.call_chat(CFG, [], 0.2)


def test_env_precedence_and_repr(tmp_path, monkeypatch):
    package = tmp_path / "gwm_elysium" / "pe"
    package.mkdir(parents=True)
    monkeypatch.setattr(api, "__file__", str(package / "api_client.py"))
    for name in ("PE_MODEL", "PE_BASE_URL", "PE_API_KEY", "PE_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="PE_BASE_URL"):
        Settings.load()
    assert Settings.load(backend="qwen4") == Settings(api.QWEN4_URL, api.QWEN4_MODEL, "", backend="qwen4")
    (tmp_path / ".env").write_text('PE_MODEL=file\nPE_BASE_URL="https://example.invalid"\nPE_API_KEY=local-fixture')
    monkeypatch.setenv("PE_MODEL", "override")
    cfg = Settings.load()
    assert cfg == Settings("https://example.invalid", "override", "local-fixture")
    assert cfg.api_key not in repr(cfg) and cfg.base_url not in repr(cfg)
    (package / ".env").write_text("PE_MODEL=local\nPE_BASE_URL=https://local.invalid\nPE_API_KEY=local-key")
    for cwd in (tmp_path, package):
        monkeypatch.chdir(cwd)
        assert Settings.load() == Settings("https://local.invalid", "override", "local-key")
    monkeypatch.setenv("PE_BASE_URL", "https://override.invalid")
    monkeypatch.setenv("PE_API_KEY", "env-key")
    monkeypatch.setenv("PE_MAX_TOKENS", "2048")
    assert Settings.load() == Settings("https://override.invalid", "override", "env-key", 2048)


@pytest.mark.parametrize("where", ["id", "content"])
def test_reject_sensitive_response(monkeypatch, where):
    payload = {
        "id": CFG.api_key if where == "id" else "request",
        "choices": [{"message": {"content": CFG.api_key if where == "content" else "{}"}}],
    }
    response = io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr(api.urllib.request, "urlopen", Mock(return_value=response))
    with pytest.raises(RuntimeError, match="sensitive") as caught:
        api.call_chat(CFG, [], 0.2)
    assert CFG.api_key not in str(caught.value)


def test_explicit_profile_and_token_budget(tmp_path, monkeypatch):
    path = tmp_path / ".env.secondary"
    for key in ("PE_BASE_URL", "PE_MODEL", "PE_API_KEY"):
        monkeypatch.setenv(key, "ambient")
    monkeypatch.delenv("PE_MAX_TOKENS", raising=False)
    with pytest.raises(FileNotFoundError):
        Settings.load(env_file=path)
    profile = 'PE_BASE_URL=https://example.invalid\nPE_MODEL="secondary"\n'
    path.write_text(profile)
    with pytest.raises(ValueError, match="Missing"):
        Settings.load(env_file=path)
    profile += "PE_API_KEY=fixture-credential\n"
    path.write_text(profile)
    assert Settings.load(env_file=str(path)) == Settings("https://example.invalid", "secondary", "fixture-credential")
    monkeypatch.setenv("PE_MAX_TOKENS", "3072")
    assert Settings.load(env_file=path).max_tokens == 3072
    path.write_text(profile + "PE_MAX_TOKENS=4096\n")
    cfg = Settings.load(env_file=path)
    assert cfg.api_key not in repr(cfg)
    response = io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())
    urlopen = Mock(return_value=response)
    monkeypatch.setattr(api.urllib.request, "urlopen", urlopen)
    api.call_chat(cfg, [], 0.2)
    assert json.loads(urlopen.call_args.args[0].data)["max_tokens"] == 4096
    for invalid in ("-1", "0", "invalid"):
        path.write_text(profile + f"PE_MAX_TOKENS={invalid}\n")
        with pytest.raises(ValueError, match="PE_MAX_TOKENS") as caught:
            Settings.load(env_file=path)
        assert cfg.api_key not in str(caught.value)


def test_thinking_excluded_from_repair(monkeypatch):
    chat = Mock(side_effect=[("<think>private</think>{}", "one"), (json.dumps(GEN), "two")])
    monkeypatch.setattr(api, "call_chat", chat)
    api.run_with_validation(CoreRequest("t2v", SUMMARY), "sys", [], CFG)
    assert chat.call_args.args[1][-2]["content"] == "{}"


@pytest.mark.parametrize("task", ["live_video_editing", "general_v2v"])
def test_source_only_never_uses_chat(task):
    with pytest.raises(ValueError, match="locally"):
        api.run_with_validation(CoreRequest(task, "Make it rain."), "system", [], CFG)


def test_auto_mode_ignores_non_pe_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "__file__", str(tmp_path / "gwm_elysium/pe/api_client.py"))
    monkeypatch.delenv("PE_BASE_URL", raising=False)
    monkeypatch.delenv("PE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "generic-key")
    assert Settings.auto_mode() == "fast"
    assert Settings.auto_mode("http://localhost:8000/v1") == "api"
    assert Settings.for_live().api_key == ""
    assert Settings.for_live(base_url="https://api.openai.com/v1").api_key == "generic-key"
    assert Settings.for_live(base_url="http://api.openai.com/v1").api_key == ""
    (tmp_path / ".env").write_text("PE_BASE_URL=https://example.invalid/v1\nPE_API_KEY=dedicated-key")
    assert Settings.auto_mode() == "fast"
    assert Settings.for_live().api_key == "dedicated-key"


def test_offline_planner_validates_content_while_live_requires_a_complete_choice(monkeypatch):
    payload = {"choices": [{"finish_reason": "length", "message": {"content": json.dumps(GEN)}}]}
    monkeypatch.setattr(api.urllib.request, "urlopen", lambda *_a, **_kw: io.BytesIO(json.dumps(payload).encode()))
    assert api.call_chat(CFG, [], 0.2)[0] == json.dumps(GEN)
    with pytest.raises(RuntimeError, match="incomplete"):
        api.call_chat(CFG, [], 0.2, require_stop=True)
