"""Turn-based portrait video. Rendering a clip does not advance playback."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from gwm_elysium.core.checkpoint import Checkpoint
from gwm_elysium.harness import Dialogue, Reference, Timeline
from gwm_elysium.pe.api_client import Settings
from gwm_elysium.sampling import SamplingOptions, check_output

from .pe import Performance, Persona, compile_prompt, stream_reply


@dataclass(frozen=True)
class Clip:
    portrait: Path
    first_frame: Path
    prompt: str
    output: Path
    duration_ms: int = 4000
    width: int = 480
    height: int = 832

    def request(self, chunk_latents: int) -> dict:
        timeline = Timeline(
            "ti2va", self.duration_ms, self.prompt, (), (Reference("start", "frame"),), alignment="nearest"
        )
        return timeline.request(
            {"frame": str(self.first_frame.resolve())},
            width=self.width,
            height=self.height,
            chunk_latents=chunk_latents,
        ) | {"output_path": str(self.output)}


class LocalRenderer:
    """Keep the same four-step model loaded across turns."""

    def __init__(self, checkpoint: str | Path, *, model_dir=None, device="cuda", seed=42):
        from gwm_elysium.sampling.causal import CausalSampler

        options = SamplingOptions(model_dir=model_dir, device=device, seed=seed)
        self.sampler = CausalSampler(Checkpoint.read(checkpoint), options)

    def __call__(self, clip: Clip) -> Path:
        from gwm_elysium.sampling.requests import Request

        check_output(clip.output, (clip.portrait, clip.first_frame))
        record = clip.request(self.sampler.checkpoint.chunk)
        job = Request.prepare(record, None, clip.output, self.sampler)
        self.sampler.sample_one(job)
        return clip.output


class AvatarSession:
    """Submit fresh turns on the media clock and acknowledge only what was played."""

    def __init__(
        self,
        portrait: str | Path,
        persona: Persona | None = None,
        *,
        first_frame: str | Path | None = None,
        identity_reference: bool = False,
        duration_ms: int = 4000,
        width: int = 480,
        height: int = 832,
    ):
        self.dialogue = Dialogue()
        self.active_turn: str | None = None
        self.persona = persona or Persona()
        self.portrait = Path(portrait)
        self.first_frame = Path(first_frame) if first_frame else self.portrait
        self.identity_reference = identity_reference
        self.duration_ms = duration_ms
        self.width = width
        self.height = height

    def clip(self, part: Performance, output: str | Path) -> Clip:
        prompt = compile_prompt(self.persona, part, identity_reference=self.identity_reference)
        return Clip(self.portrait, self.first_frame, prompt, Path(output), self.duration_ms, self.width, self.height)

    def begin(self, turn_id: str, visitor: str, at_ms: int, output: str | Path) -> Clip:
        """A new utterance stops earlier speech. The caller may render this listening shot."""
        self.dialogue.begin(turn_id, visitor, at_ms)
        self.active_turn = turn_id
        return self.clip(Performance(), output)

    def plan_stream(self, settings: Settings, *, first_only: bool = False) -> Iterator[Performance]:
        """Yield the first spoken line and up to two more, while the turn remains active."""
        if self.active_turn is None:
            raise ValueError("Begin a visitor turn before planning the response")
        history = self.dialogue.history
        turn = history[-1]
        lines = stream_reply(
            self.persona,
            turn.user,
            settings,
            history=history[:-1],
            duration_ms=self.duration_ms,
            first_only=first_only,
        )

        def active_lines():
            while self.active_turn == turn.turn_id:
                part = next(lines, None)
                if part is None or self.active_turn != turn.turn_id:
                    return
                yield part

        return active_lines()

    def plan(self, settings: Settings) -> Performance | None:
        """Return a single line, or None if another turn interrupted the request."""
        return next(self.plan_stream(settings, first_only=True), None)

    def reply(
        self,
        turn_id: str,
        part: Performance | None,
        at_ms: int,
        output: str | Path,
        *,
        visible_frame: str | Path | None = None,
    ) -> Clip | None:
        """Resume from the displayed listening frame if one was shown."""
        if part is None:
            return None
        clip = self.clip(part, output)
        if self.dialogue.reply(turn_id, clip.prompt, at_ms) is None:
            return None
        if visible_frame:
            self.first_frame = Path(visible_frame)
        return replace(clip, first_frame=self.first_frame)

    def played(
        self,
        turn_id: str,
        transcript: str,
        at_ms: int,
        *,
        visible_frame: str | Path,
        finished: bool = False,
    ) -> bool:
        """Use the frame actually shown, even when the remainder of the clip was discarded."""
        if not self.dialogue.played(turn_id, transcript, at_ms, finished=finished):
            return False
        if finished:
            self.active_turn = None
        self.first_frame = Path(visible_frame)
        return True
