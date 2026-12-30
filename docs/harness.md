# GWM-Elysium-v1 interaction harness

Use the interaction harness to schedule edits, replay interruptions and inspect [StreamEval v1 inputs](https://github.com/StreamEval/StreamEval/tree/e3babc20b83457dfc02914e2b64172401cdc833c) on a shared media clock.

## Try it on CPU

Run both examples offline from the repository root with the [base installation](../README.md#install).

```bash
python -m gwm_elysium timeline examples/harness/studio.jsonl
python -m examples.harness.interrupt
```

The [studio scene](../examples/harness/studio.jsonl) runs for six seconds. At 24 fps, the lamp cue at 1,000 ms first reaches the renderer at frame 34 (1.417 s). The camera cue at 3,500 ms follows at frame 85 (3.542 s).

The [interruption example](../examples/harness/interrupt.py) prints the conversation history and renderer request. Only the words heard before the interruption enter the next turn's history.

## Export a plan

```bash
python -m gwm_elysium timeline examples/harness/studio.jsonl \
  --out runs/studio
```

Choose a new output directory. The export writes `timeline.json` and `requests.jsonl`. After [setting up the weights](../README.md#prepare-the-weights) and [configuring PE](../README.md#configure-prompt-enhancement), render the timeline. The sampler enhances the opening and each released edit before rendering at 1344 × 768.

```bash
gwm-elysium sample --checkpoint "$CKPT" --model-dir "$GWM_MODEL_ROOT" \
  --requests runs/studio/requests.jsonl --request-canvas --seed 42
```

The studio example saves a silent clip to `runs/studio/output.mp4`. Timeline frames mark when the renderer receives each instruction. The visible change may follow later.

## Event timing

The harness aligns each cue to the first chunk boundary at or after its release. The four-step checkpoint uses five latent frames per chunk (`--chunk-latents 5`).

- **Opening.** Cues at 0 ms merge into raw text or a three-section local edit. For six-section specifications, include these cues before planning.
- **Simultaneous cues.** The harness combines cues in input order and keeps the last command per named channel in each chunk. The trace retains every cue.
- **Video input.** A six-second edit needs 144 source or control frames at 24 fps. The renderer repeats the last frame to fill its 158-frame input and trims the output to 144 frames, including the matching audio when present.

For [offline generation](../README.md#timed-prompts), alignment controls when each edit starts. With video input, both modes preserve the requested duration.

| `generate` option | First eligible boundary for a 1,000 ms cue | Output without video input for `--duration-ms 6000` |
| --- | --- | --- |
| `--alignment causal` (default) | Frame 34, at 1.417 s | 153 frames, covering the final chunk |
| `--alignment nearest` | Frame 17, at 0.708 s | 144 frames, trimmed to 6 s |

The live server always uses causal timing. For prerecorded schedules, `nearest` can move cues earlier. Only cues explicitly set to 0 ms may land in the opening chunk. See [timed edits](prompts.md#compare-event-rewrites) to compare raw and planned cues with the same opening.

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

Use one `Dialogue` per session. Process calls in media-clock order, pass `session.history` to your planner and return its prompt with the same turn ID. Call `played` with the cumulative transcript the visitor has heard.

A new turn interrupts the previous one. Stop queued playback and ignore stale replies (`None`) and playback acknowledgements (`False`).

## StreamEval inputs

Set `SPLIT` to the directory containing your cases and manifest, then select one `CASE_ID`.

```bash
python -m gwm_elysium timeline "$SPLIT/cases.jsonl" \
  --case-id "$CASE_ID" --manifest "$SPLIT/manifest.json" --out runs/case
```

Pass `--data-root "$DATA_ROOT"` to the sampler for relative media paths. Omit
`--out` to inspect the timeline without reading the manifest or any media.

| Input | Replay behavior |
|---|---|
| Text / image world | Converts prompts, camera commands and actions. An image update changes the binding on its release chunk. |
| Instruction / reference editing | Keeps the source video and tracks each reference slot across set, patch, remove and reset. |
| Text / audio conversation | Asks the renderer to respond in character using the supplied persona, facts and released visitor utterance. |
| Avatar performance | Preserves the actor context and visual instructions. Spoken lines need transcript receipts. |

A single sampler request uses fixed media. If references change during a case, import `from_case` from `gwm_elysium.harness.streameval`. Use `from_case(case).segments()` to retrieve the active reference IDs at each boundary and pass them to a renderer that supports reference updates.

For each update, supply the original opening and only the instructions already released to the [conditioning planner](rewriter.md).

- `gwm_elysium.pe.rewrite_reference(opening, instruction, picture, released=history)` returns a complete visual description for one appearance reference. Bind the picture when the update takes effect.
- `gwm_elysium.pe.rewrite_event(opening, event, released=history, audio_mode="av")` returns a short text update.

### Audio transcripts

Pass `--receipts audio.json` containing the matching case ID and an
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

Scheduled events use the case's `at_ms`. For response-triggered events, record the observed `released_ms`. The harness uses the supplied transcript from `ready_ms` onward, after the audio ends.

For live evaluation and scoring, follow the [StreamEval evaluation protocol](https://github.com/StreamEval/StreamEval/blob/e3babc20b83457dfc02914e2b64172401cdc833c/docs/evaluation.md).
