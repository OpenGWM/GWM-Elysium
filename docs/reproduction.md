# GWM-Elysium-v1 adapter and reproduction notes

GWM-Elysium-v1 is a modified model based on [MiniMax H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA). This release supplies the changes as one merged Kohya LoRA adapter and inference metadata. The original model weights are available separately. The adapter has 312 projections with rank and alpha 768. Apply it once at strength 1.

### Model terms

Review the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE), including its territorial restrictions and acceptable use policy, and the accompanying NOTICE. The source code license does not grant rights to the model weights.

## Files

Keep these files together in the adapter directory.

| File | Purpose |
| --- | --- |
| `lora_diffusion_pytorch_model.safetensors` | 16,603,276,360 bytes of LoRA weights |
| `resolved_args.json` | Model, conditioning and sampling settings |
| `omni_config.json` | Input geometry, audio layout and token limits |

The SHA-256 of the adapter is `72b4df4ec5316d9ca36b735ccbc149260a782346fd470a36c878717fdc974763`. Compare it with `sha256sum "$CKPT/lora_diffusion_pytorch_model.safetensors"` on Linux. The file check reads headers and metadata. It does not hash the entire file.

Set `GWM_MODEL_ROOT` to the **Ref2VA** subdirectory of MiniMaxAI/MiniMax-H3. The reference files match revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`. Keep the full partition, including all shards and their indexes. No FL2VA weights are needed.

```text
Ref2VA/
  model_index.json
  transformer/
  text_encoder/
  tokenizer/
  processor/
  video_vae/
    config.json
    source/model.safetensors
  audio_vae/
    config.json
    metadata.json
    model.safetensors
```

The native loader reads both noise shifts from `model_index.json`. A converted Diffusers layout instead needs `transformer_ref/`, `vae/`, `audio_vae/`, `text_encoder/`, `processor/`, `tokenizer/`, and `scheduler_config.json` in each of `scheduler/` and `audio_scheduler/`. The reproduction run used the native layout.

## Reproduce the Text-to-AV example

This example sends the supplied text directly to the sampler. It needs no planning endpoint. Ref2VA uses its own Qwen3-VL encoder for conditioning even when [Gemini](rewriter.md#configure-gemini) plans the initial conditions. Planning changes the model input, so the resulting clip can differ from the reference below.

Install the GWM-Elysium-v1 inference package and set `CKPT` to this adapter directory. Run the following from any writable directory. A single H200 was used per clip. For local file checks without CUDA, add `--files-only` to `check`.

```bash
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
mkdir -p outputs
cat > outputs/requests.jsonl <<'EOF'
{"task_id": "t2va", "type": "video", "sample_frames": 158, "sample_width": 832, "sample_height": 480, "output_path": "00_t2va.mp4", "text": "A ceramic cup rests beside a window. A hand pours water into it. Close-up with audible water splashes and quiet room tone."}
EOF
gwm-elysium sample --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --requests outputs/requests.jsonl --request-canvas --seed 42 \
  --fast --encode-batch 2 --sgf-condition-cache
```

## Expected output

Open `outputs/00_t2va.mp4` and inspect `outputs/00_t2va.mp4.json`. The 158-frame input budget leaves 153 decoded frames after alignment to nine 17-frame chunks. Audio sample counts refer to PCM before AAC padding.

| Check | Expected |
| --- | --- |
| Video | H.264, 832 × 480, 24 fps, 153 frames |
| Audio | AAC, 32 kHz, stereo, 204,000 samples per channel |
| Duration | 6.375 seconds |
| `mode`, `num_steps`, `seed` | `sgf`, 4, 42 |
| `chunk_latent_frames`, `window_chunks` | 5, 8 |
| `student_rope_mode`, `final_step_size_scale` | `native_absolute`, 0.5 |
| `video_shift`, `audio_shift` | 12, 3 |
| `sgf_condition_cache` | `true` |

The reference MP4 SHA-256 was `95a88b162393493801021626f6b8f28150d2a4a39a661b17008a38477ff22320`. Different kernels, hardware, codecs and library builds can change individual pixels, audio samples and file hashes. Compare the receipt and streams before investigating a hash difference.

## Validation scope

In the earlier single-prompt comparison (before the live and portrait integration), the original sampler and the public sampler produced byte-identical MP4s for 16 paired inputs across all ten tasks, including ten clips with sound. We used the same H200 hardware, Ref2VA files, adapter, seed and prompts for each pair. The public sampler used the same inference settings as the packaged JSON files. The comparison used Python 3.12.3, PyTorch `2.7.0a0+ecf3bae40a.nv25.02`, torchvision `0.22.0a0`, Diffusers 0.35.2, Transformers 4.57.1, PyAV 18.0.0 and FlashAttention 3.

The installation recipe uses stable PyTorch 2.8.0 and torchvision 0.23.0 wheels. The CPU test suite runs on this combination. GPU bitwise equivalence has only been checked in the reference environment above. FlashAttention is optional for offline inference. The fallback is PyTorch SDPA. Live transformer CUDA graphs need a compatible FlashAttention 3 or FlashAttention 2 KV-cache kernel across workers. Run `gwm-elysium check` for the installed backend. The earlier comparison does not establish parity for the current live or avatar paths.

## Reproduce a timed clip

The released adapter accepts [offline timed edits](../README.md#timed-prompts). Save the exact opening text, event text, timestamps, alignment mode and seed. The [paired example](prompts.md#compare-event-rewrites) saves ready-to-render JSONL files, so subsequent runs do not call the planner.

For a prerecorded 180-second timeline at 1344 × 768, use `--alignment nearest` and `--max-packed-tokens 16000000` with `generate`. The corresponding Python options are `alignment="nearest"` and `max_packed_tokens=16000000`. A request from `prepare` with `duration_ms=180000` and nearest alignment sets `sample_frames=4340` and `output_frames=4320`. To replay a saved JSONL request, pass `--request-canvas --max-packed-tokens 16000000` to `sample`. GPU memory requirements still depend on the resolution, duration and inputs. Start with the [six-second example](../README.md#timed-prompts).

At 24 fps, edits scheduled for 30, 60, 90, 120 and 150 seconds reach the following zero-based frame indices. The two alignment modes represent different assumptions about when a cue becomes available.

| Alignment | P1 | P2 | P3 | P4 | P5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nearest` for prerecorded edits | 714 | 1445 | 2159 | 2873 | 3604 |
| `causal` for edits released during playback | 731 | 1445 | 2176 | 2890 | 3604 |
