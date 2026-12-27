"""Shared system instructions for GWM-Elysium prompt rewriting."""

from pathlib import Path

PROMPTS = Path(__file__).parent
SYSTEM_PROMPT = (PROMPTS / "core.system.txt").read_text(encoding="utf-8")
