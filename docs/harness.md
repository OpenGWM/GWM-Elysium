# GWM-Elysium-v1 interaction harness

Plan when a prompt can affect the picture, inspect interruptions, and replay
[StreamEval v1 inputs](https://github.com/StreamEval/StreamEval/tree/e3babc20b83457dfc02914e2b64172401cdc833c).
The timeline tools use Python 3.11+ and the source checkout. It loads no weights, starts
no services and sends no data over the network.

## Try it on CPU

Run these commands at the repository root. The [studio scene](../examples/harness/studio.jsonl)
is an original six-second input in the StreamEval case format.

```bash
python -m gwm_elysium timeline examples/harness/studio.jsonl
python -m examples.harness.interrupt
```

The first command prints the offline timeline. At 24 fps and five latent frames
per chunk, a request at 1,000 ms first becomes eligible at frame 34 (1.417 s).
Frame 17 would reveal the change 292 ms early. The second command replays a
scripted interruption and prints the confirmed history and GWM-Elysium-v1 request.

A saved conditioning specification retains its original whitespace through replay. When adding a cue at 0 ms, supply a raw opening or a three-section local edit. For a six-section opening, include the zero-time instruction before planning so it cannot accidentally become part of the music field.

## Export a plan

```bash
python -m gwm_elysium timeline examples/harness/studio.jsonl \
  --out runs/studio
```

The export creates a **new** directory with `timeline.json` and `requests.jsonl`.
To render this timeline with the released adapter, follow the [weight setup](../README.md#prepare-the-weights) and run

```bash
gwm-elysium sample --checkpoint "$CKPT" --model-dir "$GWM_MODEL_ROOT" \
  --requests runs/studio/requests.jsonl --request-canvas --seed 42
```

The silent clip is saved to `runs/studio/output.mp4`. The lamp instruction takes effect at frame 34 and the camera instruction at frame 85. These are conditioning times. The first visible change can occur on a different frame.

## Event timing

Set `--chunk-latents` to the checkpoint's `chunk_latent_frames`. The default is 5.
The harness rounds release times forward on the actual codec grid. It folds
zero-time controls into the opening prompt and combines simultaneous cues in
input order. A named channel keeps only its last command per chunk. The trace
retains every cue. The planner preserves the original text. It never asks a language model to write a reply or alter dialogue.

The model takes a native 17n+5 frame budget. The example requests 158 frames
and covers 153 decoded frames. Use the trace duration when trimming a replay.
A request is one rollout. Source videos must cover the full input budget, and
long cases can exceed the checkpoint's context or device memory.

For [offline generation](../README.md#timed-prompts), select alignment according to the source of the timestamps.

| `generate` option | First eligible boundary for a 1,000 ms cue | Output for `--duration-ms 6000` |
| --- | --- | --- |
| `--alignment causal` (default) | Frame 34, at 1.417 s | 153 frames, covering the final chunk |
| `--alignment nearest` | Frame 17, at 0.708 s | 144 frames, trimmed to 6 s |

Use `nearest` only for prerecorded schedules. It may release instructions early. A nonzero cue that rounds to the opening chunk is rejected. The live server always keeps causal timing. For a comparison that fixes the opening prompt while changing how later cues are written, see [event rewrites](prompts.md#compare-event-rewrites).

## Plug in a planner

```python
from gwm_elysium.harness import Dialogue, Timeline

session = Dialogue()
listen = session.begin("turn-1", "What colour is it?", at_ms=0)
speak = session.reply("turn-1", "Say <d>[English] Blue.</d>", at_ms=900)
session.played("turn-1", "Blue.", at_ms=1700, finished=True)

timeline = Timeline("text_to_av", 3000, "A guide beside a blue cup.", (listen, speak))
request = timeline.request({})
```

Use one `Dialogue` per session and serialize calls on the media clock. Pass
`session.history` to your own planner. Submit its prompt with the originating
turn ID. A new turn interrupts pending work. Discard a `None` reply or a
`False` playback acknowledgement. Stop queued playback in your transport.
Send cumulative transcripts of the audio actually played to `played`. Planned
text never enters history automatically. The [interruption example](../examples/harness/interrupt.py)
includes a late receipt.

## StreamEval inputs

Use your own checkout, manifest and media. Select exactly one case.

```bash
python -m gwm_elysium timeline "$SPLIT/cases.jsonl" \
  --case-id "$CASE_ID" --manifest "$SPLIT/manifest.json" --out runs/case
```

Pass `--data-root "$DATA_ROOT"` to the sampler for relative media paths. Omit
`--out` to inspect the timeline without reading the manifest or any media.

| Input | Adapter behaviour |
|---|---|
| Text / image world | Converts prompts, camera commands and actions. An image update changes the binding on its release chunk. |
| Instruction / reference editing | Keeps the source video and tracks each reference slot across set, patch, remove and reset. |
| Text / audio conversation | Uses the supplied persona, facts and released visitor utterance. The direct path has no answer planner. |
| Avatar performance | Preserves the actor context and visual instructions. Spoken lines need transcript receipts. |

A single sampler request holds fixed media. When a reference changes mid-case,
inspect `from_case(case).segments()` and supply its reference snapshots to a
renderer that can rebuild conditions. Single-request export rejects such
changes before writing outputs.

For a visual renderer that supports replacing active conditions, use
`gwm_elysium.pe.rewrite_reference(opening, instruction, picture, released=history)`.
It produces a full, silent description scoped to one appearance reference.
Bind that picture when the update takes effect. Use
`gwm_elysium.pe.rewrite_event(opening, event, released=history, audio_mode="av")`
for a short text update. Both functions accept the raw opening and only
previously released instructions. Keep exact dialogue, interruptions and
playback receipts in the harness. The [live server](live.md) handles camera
edits with or without reference pictures.

For audio, pass `--receipts audio.json` containing the matching case ID and an
entry for each audio event. All times are milliseconds on the same clock.

```json
{
  "case_id": "example",
  "events": {
    "u1": {
      "asset_id": "speech-1",
      "released_ms": 300,
      "audio_end_ms": 1600,
      "ready_ms": 1810,
      "text": "Which way is the library?"
    }
  }
}
```

A scheduled release uses the case's `at_ms`. A response-triggered release
requires the observed `released_ms`. The transcript becomes eligible only at
`ready_ms`, after the audio has ended. This adapter consumes recordings. It
does not infer trigger times, transcribe audio, run a judge or report live
latency. Use the [StreamEval evaluation protocol](https://github.com/StreamEval/StreamEval/blob/e3babc20b83457dfc02914e2b64172401cdc833c/docs/evaluation.md)
for live evaluation. Keep replay outputs separate from official runs.
