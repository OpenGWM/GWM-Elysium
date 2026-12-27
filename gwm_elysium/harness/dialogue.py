"""Turn control independent of the ASR, planner and renderer."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .timeline import Cue


@dataclass(frozen=True)
class Turn:
    turn_id: str
    user: str
    heard: str = ""
    interrupted: bool = False


class Dialogue:
    """One session, driven serially by the caller's media clock.

    A planner sees only playback-confirmed speech. A later user turn invalidates
    both pending plans and queued audio from the previous turn.
    """

    def __init__(self) -> None:
        self._history: list[Turn] = []
        self._ids: set[str] = set()
        self._playing = False
        self._active: str | None = None
        self._time_ms = 0

    @property
    def history(self) -> tuple[Turn, ...]:
        return tuple(self._history)

    def _advance(self, at_ms: int) -> None:
        if type(at_ms) is not int or at_ms < self._time_ms:
            raise ValueError("Dialogue time must increase monotonically")
        self._time_ms = at_ms

    def begin(self, turn_id: str, user: str, at_ms: int) -> Cue:
        """Interrupt outstanding work and tell the renderer to listen."""
        if not turn_id or turn_id in self._ids or not user.strip():
            raise ValueError("Expected a fresh turn ID and a nonempty user utterance")
        self._advance(at_ms)
        if self._active is not None:
            self._history[-1] = replace(self._history[-1], interrupted=True)
        self._active = turn_id
        self._playing = False
        self._ids.add(turn_id)
        self._history.append(Turn(turn_id, user))
        return Cue(f"{turn_id}.listen", at_ms, "Stop speaking and listen attentively.", channel="speech")

    def reply(self, turn_id: str, prompt: str, at_ms: int) -> Cue | None:
        """Accept one render prompt from a planner. Late replies cannot restart playback."""
        if turn_id != self._active:
            return None
        if self._playing or not prompt.strip():
            raise ValueError("Expected one nonempty reply per turn")
        self._advance(at_ms)
        self._playing = True
        return Cue(f"{turn_id}.reply", at_ms, prompt, channel="speech")

    def played(self, turn_id: str, transcript: str, at_ms: int, *, finished: bool = False) -> bool:
        """Replace the cumulative transcript with a playback receipt. Ignore stale receipts."""
        if turn_id != self._active:
            return False
        if not self._playing:
            raise ValueError("Playback cannot precede the reply")
        self._advance(at_ms)
        self._history[-1] = replace(self._history[-1], heard=transcript)
        if finished:
            self._active = None
            self._playing = False
        return True
