# Render a complete source video

After [setting up the live engine](live.md#set-up-the-server), run `--mode quality` to render every source frame in presentation order. Output runs at **24 fps**. Convert the input to 24 fps first to preserve its duration.

```bash
gwm-elysium live --mode quality --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --input ride.mp4 --output outputs/ride.mp4 \
  --instruction "Change the cyclist's jacket to green." --seed 42
```

All profiles default to **1344 × 768**. Set both `--width` and `--height` to change the output size. The native VAE uses exact decoding and trims the final padding. The output is an H.264 MP4 (BT.709, default CRF 10) with a new 32 kHz stereo soundtrack generated from the prompt. Use `--audio 0` for silent output.

With the released checkpoint, quality mode clears its generation history every nine chunks (153 frames, 6.375 seconds). The picture can change visibly at that point, especially if the subject faces away from the camera. For longer clips, add `--rope-mode sliding_local` to keep a sliding history without resets. It uses more memory.

## Supply references

Source-only edits use the local fast path. For reference-guided editing, use `--pe fast` to bind pictures locally by role and target.

```bash
gwm-elysium live --mode quality --profile 8gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --input ride.mp4 --output outputs/jacket.mp4 --pe fast \
  --ref "jacket.jpg:clothing:the cyclist's jacket:green rain shell" \
  --instruction "Replace the jacket. Keep the rider and camera motion unchanged."
```

Supply up to four pictures in order with `--ref "path[:role[:target[:description]]]"`.

On a single H200, two or more pictures at 1344 × 768 with `--rope-mode sliding_local` can run out of memory. Add `--fp8-qwen 1` to store the Qwen3-VL conditioner in FP8, or lower `--kv-window`.

The one- and eight-GPU H200 profiles select `--pe fast`. With references, `--pe auto` uses the [configured endpoint](rewriter.md#configure-gemini) when you export `PE_BASE_URL` or pass `--pe-api-base`. Otherwise it plans locally. A remote model receives the first source frame, instruction and pictures. Quality mode stops if the plan fails verification. See [planner options](live.md#choose-the-conditioning-planner) for local models or the [Standalone Conditioning Planner](rewriter.md) for multi-frame inputs.

## Inspect and replay

The `.mp4.json` file records frame and audio counts, render settings and the compiled specification. Save the specification to replay the edit without another model call.

```python
import json
from pathlib import Path

receipt = json.loads(Path("outputs/ride.mp4.json").read_text(encoding="utf-8"))
print(f"{receipt['input_frames']} input frames, {receipt['output_frames']} output frames")
Path("prompt.txt").write_text(receipt["compiled_prompt"], encoding="utf-8")
```

Replace `--instruction` with `--compiled-prompt prompt.txt` and choose a new output path. Keep the same source, checkpoint, settings and `--ref` order. For scheduled changes, see [timed edits](../README.md#timed-prompts).
