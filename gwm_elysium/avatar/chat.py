"""Read an avatar turn from a streaming chat service or a complete chat response."""

import json
import re
import urllib.request
from collections.abc import Generator, Iterator
from contextlib import closing
from http.client import HTTPException
from time import monotonic
from urllib.parse import urlsplit

from gwm_elysium.pe.api_client import JSON_OBJECT, Settings, assistant_text, chat_url

from .phrasing import action_of, is_chinese, split_lines

PREFERRED: dict[tuple[str, ...], str] = {}
ACTION = re.compile(r'"a"\s*:\s*')
FIRST_LINE = re.compile(r'"d"\s*:\s*\[\s*')


def completion_request(url: str, settings: Settings, messages: list, *, dialogue: bool) -> urllib.request.Request:
    payload = {
        "model": settings.model,
        "messages": messages,
        "temperature": 0.7 if dialogue else 0.2,
        "max_tokens": settings.max_tokens,
    }
    if dialogue:
        payload.update(stream=True, response_format=JSON_OBJECT)
    if (urlsplit(url).hostname or "").endswith(".volces.com"):
        payload["thinking"] = {"type": "disabled"}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        chat_url(url), data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    if settings.api_key:
        req.add_unredirected_header("Authorization", "Bearer " + settings.api_key)
    return req


def content_deltas(response) -> Iterator[str]:
    """Read whole event lines before decoding UTF-8, even when TCP splits a character."""
    for raw in response:
        line = raw.strip()
        if line.startswith(b"{"):
            # Some compatible endpoints answer a stream request with ordinary JSON.
            yield assistant_text(json.loads(raw + response.read()))
            return
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        match event:
            case {"choices": [{"delta": {"content": str(text)}}, *_]} if text:
                yield text
            case {"choices": [{"message": _}, *_]}:
                yield assistant_text(event)
            case {"error": _}:
                raise RuntimeError("Avatar chat stream failed")


def completion(settings: Settings, messages: list, *, dialogue: bool) -> Generator[str, None, None]:
    """Prefer the last healthy replica. A timeout or a partial response ends this attempt."""
    urls = tuple(item.strip() for item in settings.base_url.split(",") if item.strip())
    if not urls:
        raise ValueError("Supply an avatar endpoint")
    preferred = PREFERRED.get(urls)
    sent = False
    for url in sorted(urls, key=lambda item: item != preferred):
        req = completion_request(url, settings, messages, dialogue=dialogue)
        deadline = monotonic() + settings.timeout
        try:
            with urllib.request.urlopen(req, timeout=settings.timeout) as response:
                for text in content_deltas(response):
                    if monotonic() > deadline:
                        raise TimeoutError("Avatar chat timed out")
                    sent = True
                    if len(urls) > 1:
                        PREFERRED[urls] = url
                    yield text
            return
        except (OSError, HTTPException) as exc:
            if sent or isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                raise
            error = exc
    raise error


def complete_string(text: str, pattern: re.Pattern) -> str | None:
    """A JSON string is ready only after its unescaped closing quote."""
    match = pattern.search(text)
    if match is None:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text, match.end())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, str) else None


def reply_lines(settings: Settings, messages: list, language: str) -> Generator[tuple[str, str], None, None]:
    """Commit the first playable line once. Never replay it if the stream breaks later."""
    for attempt in range(2):
        first = text = ""
        try:
            with closing(completion(settings, messages, dialogue=True)) as stream:
                for delta in stream:
                    text += delta
                    if settings.api_key and settings.api_key in text:
                        raise RuntimeError("Rejected sensitive response")
                    if first:
                        continue
                    action_id = complete_string(text, ACTION)
                    line = complete_string(text, FIRST_LINE)
                    if action_id is not None and line:
                        lines = split_lines(line, language=language)
                        if lines:
                            action = action_of(action_id)
                            first = lines[0]
                            yield first, action
            data = json.loads(text[text.index("{") : text.rindex("}") + 1])
            lines = split_lines(
                data.get("d", data.get("lines", data.get("reply", data.get("line", "")))), language=language
            )
            if not lines:
                raise ValueError("Avatar chat returned no spoken line")
            if not first:
                action = action_of(data.get("a", data.get("action", "")))
                yield lines[0], action
                rest = lines[1:]
            else:
                full = "".join(lines)
                if is_chinese(language) and full.startswith(first):
                    rest = split_lines(full[len(first) :], language=language)
                else:
                    rest = lines[1:]
            for line in rest[:2]:
                yield line, action
            return
        except (OSError, HTTPException, ValueError, RuntimeError):
            if first:
                return
            if attempt:
                raise
