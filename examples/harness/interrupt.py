"""A scripted barge-in using playback receipts, with no network or model calls."""

import json
from dataclasses import asdict

from gwm_elysium.harness import Dialogue, Timeline

session = Dialogue()
listen = session.begin("first", "What can we see here?", 0)
answer = session.reply("first", "Say <d>[English] The cup is blue and the lamp is on.</d>", 900)
session.played("first", "The cup is blue", 2600)

# The visitor interrupts before the rest of the sentence plays.
interrupt = session.begin("second", "Just the colour, please.", 2800)
session.played("first", "The cup is blue and the lamp is on.", 3000, finished=True)
follow_up = session.reply("second", "Say <d>[English] Blue.</d>", 3900)
session.played("second", "Blue.", 4800, finished=True)

timeline = Timeline(
    task="text_to_av",
    duration_ms=6000,
    prompt="A museum guide beside a blue cup, facing the visitor.",
    cues=tuple(cue for cue in (listen, answer, interrupt, follow_up) if cue is not None),
)
print(
    json.dumps(
        {
            "mode": "offline_replay",
            "history": [asdict(turn) for turn in session.history],
            "request": timeline.request({}),
        },
        indent=2,
    )
)
