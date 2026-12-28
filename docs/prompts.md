# Conditioning specifications and media bindings

The [generation command](../README.md#run-a-sample) accepts a plain instruction, a structured reply saved locally or an API response. All three routes bind the same input files in order. For single clips, no manifest is needed.

## Try it offline

The following example compiles a sample reply on CPU and saves its fields for the command below. Install with `python -m pip install -e .` from the project root.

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

Use the saved fields to preview a timed edit. To render it with the released adapter, replace `--dry-run` with `--checkpoint "$CKPT"`.

```bash
gwm-elysium generate --task text_to_av --prompt "A pear drops into a glass bowl of water with a splash." \
  --fields reply.json --output outputs/pear.mp4 --event 1500 "A hand picks up the pear." --dry-run
```

## Use a language model

[Configure Gemini 3.8 Flash](rewriter.md#configure-gemini) to plan the opening. The planner sends the instruction, reference images and sampled video frames to the service. Only send material you can share with the endpoint. Future cues remain separate.

```bash
gwm-elysium generate --checkpoint "$CKPT" --pe gemini --task reference_guided_editing \
  --video ride.mp4 --picture jacket.jpg --output outputs/ride.mp4 \
  --prompt "Replace the cyclist's jacket with the jacket in the reference."
```

Input paths resolve relative to your working directory. Repeat `--picture` in the same order as the subject references. To inspect the structured conditioning specification, use `gwm-elysium rewrite`. Use `--pe api` for a custom endpoint or `--pe qwen4` for [local inference](rewriter.md#serve-qwen4). With no `--pe` option, `generate` sends the original instruction directly to the sampler.

<a id="compare-event-rewrites"></a>

## Compare raw and planned event instructions

With `--pe gemini`, the default `--event-pe raw` plans the opening $P^0$ and keeps the text of subsequent events. Use `--event-pe rewrite` to plan a short instruction $P^e$ for each event. Each update sees the original opening, earlier instructions and the current edit. This example asks Gemini to describe a door closing.

```bash
gwm-elysium generate --checkpoint "$CKPT" --task text_to_av --pe gemini --event-pe rewrite \
  --prompt "A brass door stands open in a quiet hallway." \
  --event 1800 "The door swings shut with a hollow clang." \
  --output outputs/door.mp4
```

For a controlled comparison, compile P0 once. The following example saves two requests with the same P0 and timing. Only their output paths and event text differ. Keep both files to replay the exact inputs without another model call.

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

## Task mapping and limits

The command chooses the sampler task from the planner's task family and effective audio mode. For example, `--task t2v --audio-mode av` produces `t2va`, `multi_va_gen` produces `multiref_va_gen`, and `v2v` produces `general_v2v`.

- The `general_v2v` benchmark task produces silent video. For an edited source with generated audio, use [quality mode](quality.md).
- Motion control uses `image_proxy_video`. Pass the control video with `--video` and optionally an opening image with `--picture`. The sampler has no audiovisual proxy task.
- To request sound, describe it in the instruction and select an audiovisual task. The planner and renderer accept text descriptions of sound. Neither accepts audio files.
- For a local input check, run `gwm-elysium rewrite --task text_to_av --prompt "A small splash." --dry-run`. The result has `model_prompt: null` and cannot be sampled.
