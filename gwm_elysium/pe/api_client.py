"""Planner configuration, MLLM requests and diagnostic-guided plan revision."""

import http.client
import json
import os
import random
import time
import urllib.error
import urllib.request
from contextlib import suppress
from dataclasses import dataclass, field, replace
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

from .compiler import compile_response, extract_json_object, strip_thinking
from .task_specs import CORE_VERSION, LIVE_EDIT, CoreRequest

CREDENTIALS = ("PE_BASE_URL", "PE_MODEL", "PE_API_KEY")
GEMINI_MODEL = "gemini-3.8-flash"
QWEN4_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MODELS = {"gemini": GEMINI_MODEL, "qwen4": QWEN4_MODEL}
QWEN4_URL = "http://127.0.0.1:8001/v1"
JSON_OBJECT = {"type": "json_object"}
TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}


def chat_url(base):
    return base.rstrip("/").removesuffix("/chat/completions") + "/chat/completions"


def read_env(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            values[key.strip()] = value.strip().strip("\"'")
    return values


def active_profile():
    """Load a local profile, then apply environment overrides for the selected server."""
    package = Path(__file__).resolve().parent
    root = package.parent.parent
    values = next((read_env(p) for p in (package / ".env", root / ".env") if p.is_file()), {})

    # A new endpoint must supply its own key.
    url = os.getenv("PE_BASE_URL")
    if url and chat_url(url) != chat_url(values.get("PE_BASE_URL", "")):
        values.pop("PE_API_KEY", None)
    values.update({key: os.environ[key] for key in (*CREDENTIALS, "PE_MAX_TOKENS") if os.getenv(key)})
    return values


@dataclass(frozen=True)
class Settings:
    base_url: str = field(repr=False)
    model: str
    api_key: str = field(repr=False)
    max_tokens: int = 8192
    timeout: float = 120
    backend: str = "api"

    @classmethod
    def load(cls, env_file=None, *, backend="api"):
        """Use the configured endpoint or an explicitly selected model preset."""
        profile = read_env(Path(env_file)) if env_file is not None else active_profile()
        if backend == "auto":
            model = profile.get("PE_MODEL") or GEMINI_MODEL
            backend = next((name for name, value in MODELS.items() if value == model), "api")
        limit = profile.get("PE_MAX_TOKENS", os.getenv("PE_MAX_TOKENS", "8192")).strip()
        if not limit.isdecimal() or int(limit) < 1:
            raise ValueError("PE_MAX_TOKENS must be a positive integer")
        settings = cls.from_profile(profile, backend, max_tokens=int(limit))
        if backend != "qwen4" and not settings.api_key:
            raise ValueError("Missing PE_API_KEY for the configured planner endpoint")
        return settings

    @staticmethod
    def auto_mode(base_url=""):
        """Quality mode only sends media to an explicitly configured planner endpoint."""
        return "api" if base_url or os.getenv("PE_BASE_URL") else "fast"

    @classmethod
    def for_live(cls, *, base_url="", model="", api_key="", max_tokens=1536, backend="api"):
        """Custom endpoints can run without a key. Never forward a generic key to them."""
        profile = active_profile()
        if backend == "api":
            base_url = base_url or profile.get("PE_BASE_URL") or os.getenv("OPENAI_BASE_URL", "")
            model = (
                model
                or profile.get("PE_MODEL")
                or os.getenv("PE_API_MODEL")
                or os.getenv("OPENAI_MODEL")
                or "Qwen3-VL-8B-Instruct"
            )
        settings = cls.from_profile(
            profile, backend, base_url=base_url, model=model, api_key=api_key, max_tokens=max_tokens
        )
        endpoint = urlsplit(settings.base_url)
        if (
            endpoint.scheme not in {"https", "http"}
            or not endpoint.hostname
            or endpoint.port == 0
            or any(c.isspace() for c in settings.base_url)
        ):
            raise ValueError("The planner requires an HTTP(S) chat endpoint")
        if not settings.api_key and endpoint.scheme == "https" and endpoint.netloc == "api.openai.com":
            return replace(settings, api_key=os.getenv("OPENAI_API_KEY", ""))
        return settings

    @classmethod
    def from_profile(cls, profile, backend, *, max_tokens, base_url="", model="", api_key=""):
        configured = profile.get("PE_BASE_URL", "")
        selected = MODELS.get(backend) or model or profile.get("PE_MODEL")
        if backend == "qwen4" and profile.get("PE_MODEL") != QWEN4_MODEL:
            configured = ""
        url = base_url or configured or (QWEN4_URL if backend == "qwen4" else "")
        if not url:
            raise ValueError("Missing PE_BASE_URL. Configure a chat endpoint or select --pe off.")
        if not selected:
            raise ValueError("Missing PE_MODEL for the configured planner endpoint")
        if chat_url(url) == chat_url(configured):
            api_key = api_key or profile.get("PE_API_KEY", "")
        return cls(url, selected, api_key, max_tokens, backend=backend)


def assistant_text(data, *, require_stop=True):
    match data:
        case {"choices": [{"message": {"refusal": reason}}, *_]} if reason:
            raise RuntimeError("Chat provider declined the request")
        case {"choices": [{"finish_reason": reason}, *_]} if require_stop and reason not in (None, "stop"):
            raise RuntimeError("Chat provider returned an incomplete response")
        case {"choices": [{"message": {"content": str(text)}}, *_]} if text.strip():
            return text
        case _:
            raise ValueError("Expected assistant text in the first chat choice")


def call_chat(cfg: Settings, messages, temperature, *, timeout=None, response_format=JSON_OBJECT, require_stop=False):
    """Send one chat request. Keep credentials out of redirects and returned metadata."""
    payload = {"model": cfg.model, "messages": messages, "temperature": temperature, "max_tokens": cfg.max_tokens}
    if cfg.backend == "qwen4":
        payload.update(reasoning_effort="none", top_p=0.85)
        if response_format is not None:
            payload["response_format"] = response_format
    request = urllib.request.Request(
        chat_url(cfg.base_url), data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    if cfg.api_key:
        request.add_unredirected_header("Authorization", "Bearer " + cfg.api_key)
    with urllib.request.urlopen(request, timeout=cfg.timeout if timeout is None else timeout) as response:
        data = json.load(response)
        text = assistant_text(data, require_stop=require_stop)
        request_id = str(data.get("id") or getattr(response, "headers", {}).get("x-request-id", ""))
    if cfg.api_key and (cfg.api_key in text or cfg.api_key in request_id):
        raise RuntimeError("Rejected sensitive response")
    return text, request_id


def retry_delay(attempt, headers):
    """Honor Retry-After in seconds or as an HTTP date, otherwise use exponential backoff."""
    value = str((headers or {}).get("Retry-After", "")).strip()
    jitter = random.uniform(0, 0.5)
    if value.isdecimal():
        return int(value) + jitter
    if value:
        with suppress(TypeError, ValueError, OverflowError, OSError):
            return max(0, parsedate_to_datetime(value).timestamp() - time.time()) + jitter
    return min(2 ** (attempt - 1), 30) + jitter


def transport_error(error):
    """Extract safe retry metadata without exposing the server response body."""
    if not isinstance(error, urllib.error.HTTPError):
        return type(error).__name__, None
    error.close()
    if error.code not in TRANSIENT_HTTP:
        raise RuntimeError(f"Non-retryable HTTP {error.code}") from None
    return f"HTTP {error.code}", error.headers


def compile_reply(req, raw, compile_fields):
    try:
        fields = extract_json_object(raw)
    except ValueError:
        return "", ["Return a single valid JSON object without duplicate keys, fences or surrounding prose."]
    return compile_fields(req, fields)


def run_with_validation(
    req: CoreRequest, system: str, content: list, cfg: Settings, max_attempts=5, *, compile_fields=compile_response
):
    """Transport retries and model corrections spend the same attempt budget."""
    family, mode = req.route
    if family == LIVE_EDIT:
        raise ValueError("Live video editing runs locally without an API request")
    original = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    messages = original
    ids = []
    reason = "No attempts"
    for attempt in range(1, max_attempts + 1):
        try:
            raw, rid = call_chat(cfg, messages, 0.2 if attempt == 1 else 0.1)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            reason, headers = transport_error(exc)
            if attempt < max_attempts:
                time.sleep(retry_delay(attempt, headers))
            continue

        ids.append(rid)
        text, errors = compile_reply(req, raw, compile_fields)
        if not errors:
            return text, {
                "model": cfg.model,
                "attempts": attempt,
                "request_ids": ids,
                "task_family": family,
                "audio_mode": mode,
                "compiler_version": CORE_VERSION,
            }

        # Only the latest response and its corrections are needed for the next attempt.
        reason = " / ".join(errors)
        if cfg.api_key:
            reason = reason.replace(cfg.api_key, "[redacted]")
        feedback = f"Validation failed. {reason}\nFix every error while preserving intent. Return only corrected JSON."
        messages = [
            *original,
            {"role": "assistant", "content": strip_thinking(raw)},
            {"role": "user", "content": feedback},
        ]
    raise RuntimeError(f"Failed after {max_attempts} attempts. {reason}")
