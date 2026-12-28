"""Shared audiovisual planning policy for GWM-Elysium-v1."""

from pathlib import Path

PROMPTS = Path(__file__).parent
SYSTEM_PROMPT = (PROMPTS / "core.system.txt").read_text(encoding="utf-8")
