# Render a complete source video

Use the [installation and weights](../README.md#quick-start) for the live engine. Supply a local video and an output path. The result contains one output frame per source frame in presentation order, encoded at **24 fps**. If your source is 30 fps, playback takes 25% longer. Convert it to 24 fps first if wall-clock timing matters.

```bash
gwm-elysium live --mode quality --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --input ride.mp4 --output outputs/ride.mp4 \
  --instruction "Change the cyclist's jacket to green." --seed 42
```

The renderer uses the native VAE, removes padding from the last chunk and writes an H.264 MP4 with BT.709 color and CRF 10. It generates 32 kHz stereo audio from the prompt. The input soundtrack is ignored. Use `--audio 0` for silent video. The term *exact* refers to the VAE decoding schedule. The video codec and FP8 projections are lossy.

## Supply references

Without references, the source edit is compiled locally. With references, `--pe auto` selects the configured planning endpoint if `PE_BASE_URL` or `--pe-api-base` is set. Otherwise it uses local assembly. To keep all inputs local, choose `--pe fast`. For model analysis, [configure the endpoint](rewriter.md#configure-gemini) or select a [local model](live.md). Invalid model responses stop a quality run.

```bash
gwm-elysium live --mode quality --gpus 8 --width 832 --height 480 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --input ride.mp4 --output outputs/jacket.mp4 --pe fast \
  --ref "jacket.jpg:clothing:the cyclist's jacket:green rain shell" \
  --instruction "Replace the jacket. Keep the rider and camera motion unchanged."
```

Repeat `--ref` up to four times in picture order. Each argument accepts a path followed by an optional role, target and description separated by colons. A remote vision model receives the first source frame, the instruction and the reference pictures. For benchmark planning with sampled frames, use the [Standalone Conditioning Planner](rewriter.md).

## Inspect and replay

Open the adjacent `.mp4.json` receipt. Check the input and output frame counts, PCM samples per channel before AAC padding, seed, resolution, shifts, backend, precision and compiled prompt. Keep the source, pictures and checkpoint unchanged for replay.

```python
import json
from pathlib import Path

receipt = json.loads(Path("outputs/ride.mp4.json").read_text(encoding="utf-8"))
assert receipt["input_frames"] == receipt["output_frames"]
Path("prompt.txt").write_text(receipt["compiled_prompt"], encoding="utf-8")
```

Replace `--instruction` with `--compiled-prompt prompt.txt` and choose a new output path. Keep any `--ref` arguments in the same order. The deterministic verifier checks the saved specification without a model call. See [timed edits](../README.md#timed-prompts) to schedule changes in an offline generation.
