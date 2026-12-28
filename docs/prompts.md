# Conditioning specifications and media bindings

`gwm-elysium generate` uses your instruction directly by default. Use `--fields` to compile a saved JSON plan or `--pe` to call the [Standalone Conditioning Planner](rewriter.md).

## Try it offline

After [installation](../README.md#install), run this example on CPU. It prints the compiled specification and saves the original plan to `reply.json` for use with `--fields`.

```python
import json
from pathlib import Path

from gwm_elysium import CoreRequest, prepare

request = CoreRequest("text_to_av", "A pear drops into a glass bowl of water with a splash.")
reply = {
    "summary": "A green pear falls into a clear bowl and bobs to the surface.",
    "continuation": (
        "A fixed close-up frames the glass bowl on a pale wooden table. "
        "The pear enters from the top of the frame and breaks the surface. "
        "A crown of water rises above the rim and falls back in droplets. "
        "The pear floats upright as the ripples fade."
    ),
    "overall_soundscape": "A crisp splash is followed by a few soft drips.",
    "non_diegetic_music": "N/A",
}
record = prepare(request, "outputs/pear.mp4", fields=reply)
print(record["text"])
Path("reply.json").write_text(json.dumps(reply), encoding="utf-8")
```

Preview a timed edit using the saved fields. To render, replace `--dry-run` with `--checkpoint "$CKPT"`.

```bash
gwm-elysium generate --task text_to_av --prompt "A pear drops into a glass bowl of water with a splash." \
  --fields reply.json --output outputs/pear.mp4 --event 1500 "A hand picks up the pear." --dry-run
```

## Use a language model

[Configure Gemini 3.8 Flash](rewriter.md#configure-gemini) to plan the opening from the instruction, reference pictures and sampled video frames.

```bash
gwm-elysium generate --checkpoint "$CKPT" --pe gemini --task reference_guided_editing \
  --video ride.mp4 --picture jacket.jpg --output outputs/ride.mp4 \
  --prompt "Replace the cyclist's jacket with the jacket in the reference."
```

Repeat `--picture` in reference order. To preview the plan, use [`rewrite`](rewriter.md#quick-start). Choose `--pe api` for a custom endpoint or `--pe qwen4` for [local inference](rewriter.md#serve-qwen4).

<a id="compare-event-rewrites"></a>

## Compare raw and planned event instructions

With `--pe gemini`, the planner prepares the opening $P^0$. Choose how to handle later edits.

- `--event-pe raw` (default) keeps each instruction verbatim.
- `--event-pe rewrite` plans each update $P^e$ from the original opening instruction, earlier instructions and the current edit. Future edits stay out of the context.

```bash
gwm-elysium generate --checkpoint "$CKPT" --task text_to_av --pe gemini --event-pe rewrite \
  --prompt "A brass door stands open in a quiet hallway." \
  --event 1800 "The door swings shut with a hollow clang." \
  --output outputs/door.mp4
```

For a controlled comparison, plan the opening once and reuse it for both clips. Both JSONL files use the same opening and timestamps. Only the event text and output paths differ.

```python
import json
from pathlib import Path

from gwm_elysium import CoreRequest, Cue, prepare

scene = CoreRequest("text_to_av", "A fishing boat sits at a pier. Water laps against the hull.")
cues = (
    Cue("P1", 1000, "The boat pulls away, its engine rumbling."),
    Cue("P2", 3500, "The camera follows the boat as the engine fades."),
)
raw = prepare(scene, "raw.mp4", events=cues)
rewritten = prepare(scene, "rewritten.mp4", events=cues, pe="gemini", event_pe="rewrite")
raw["text"] = rewritten["text"]

out = Path("outputs")
out.mkdir(exist_ok=True)
for name, record in (("raw", raw), ("rewritten", rewritten)):
    (out / f"{name}.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
```

Render each request with the same adapter, base model and seed.

```bash
for mode in raw rewritten; do
  gwm-elysium sample --checkpoint "$CKPT" --model-dir "$GWM_MODEL_ROOT" \
    --requests "outputs/$mode.jsonl" --request-canvas --seed 42
done
```

<a id="task-mapping-and-limits"></a>

## Choose the audio mode

For Text-to-AV, Image-and-text-to-AV and reference-guided tasks, `generate` produces audio by default. Describe the sound in your instruction or use `--audio-mode none` for silent video. The [task table](rewriter.md#choose-a-task) lists the sampler IDs for each mode.

- Live video editing (`general_v2v`) produces silent video in benchmark replay. Use [quality mode](quality.md) to generate a new soundtrack.
- Proxy video rendering (`image_proxy_video`) produces silent video. Supply the control video with `--video` and an optional first frame with `--picture`.
