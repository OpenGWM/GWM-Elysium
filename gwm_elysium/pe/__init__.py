"""Standalone Conditioning Planner and timed updates for GWM-Elysium-v1."""

from importlib import import_module

from .task_specs import CoreRequest

DEFAULT_PE = "auto"
PE_BACKENDS = ("auto", "gemini", "qwen4", "api", "off")

# A local edit needs only the compiler. Keep media and chat clients lazy.
EXPORTS = {
    "Settings": "api_client",
    "rewrite_event": "events",
    "rewrite_reference": "events",
    "rewrite_prompt": "infer",
    "run_core_request": "infer",
}
__all__ = ["CoreRequest", "Settings", "rewrite_event", "rewrite_prompt", "rewrite_reference", "run_core_request"]


def __getattr__(name):
    if name not in EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(f".{EXPORTS[name]}", __name__), name)
