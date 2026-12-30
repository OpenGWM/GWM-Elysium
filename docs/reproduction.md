# Reproduce a GWM-Elysium-v1 sample

Use the [four-step adapter](https://huggingface.co/OpenGWM/GWM-Elysium-v1) with [MiniMax H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA). The loader applies the merged Kohya LoRA once at strength 1. The adapter covers 312 projections with rank and alpha both set to 768.

## Model terms

The base model and adapter follow the [MiniMax H3 Community License Agreement](../LICENSE-MiniMax-H3), including its territorial restrictions and acceptable use policy. See [NOTICE](../NOTICE) for attribution.

## Files

Follow [Prepare the weights](../README.md#prepare-the-weights) and keep these three files in `$CKPT`.

| File | Purpose |
| --- | --- |
| `lora_diffusion_pytorch_model.safetensors` | 16,603,276,360 bytes of LoRA weights |
| `resolved_args.json` | Model, conditioning and sampling settings |
| `omni_config.json` | Input geometry, audio layout and token limits |

Verify the adapter on Linux with SHA-256.

```bash
echo "72b4df4ec5316d9ca36b735ccbc149260a782346fd470a36c878717fdc974763  $CKPT/lora_diffusion_pytorch_model.safetensors" | sha256sum -c -
```

Set `GWM_MODEL_ROOT` to the `Ref2VA` directory, including all shards and indexes. The example uses revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`.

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

For a converted Diffusers checkpoint, use `transformer_ref/`, `vae/`, `audio_vae/`, `text_encoder/`, `processor/`, `tokenizer/` and a `scheduler_config.json` in both `scheduler/` and `audio_scheduler/`.

## Reproduce the Text-to-AV example

[Configure prompt enhancement (PE)](../README.md#configure-prompt-enhancement) and run the [cup example](../examples/t2va.jsonl) from the repository root. The sampler enhances the natural-language prompt and uses the 1344 × 768 canvas specified in the request. Add `--files-only` to `check` for a CPU file check.

```bash
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
mkdir -p outputs
cp examples/t2va.jsonl outputs/requests.jsonl
gwm-elysium sample --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --requests outputs/requests.jsonl --request-canvas --seed 42 \
  --fast --encode-batch 2 --sgf-condition-cache
```

The seed controls sampling. To keep the prompt identical across runs, [save the planned request](rewriter.md#save-a-benchmark-input) and replay it with `--pe off --request-canvas`.

## Expected output

The sampler fits nine 17-frame chunks into the 158-frame budget. Compare `outputs/00_t2va.mp4` and its settings in `outputs/00_t2va.mp4.json` with the values below.

| Check | Expected |
| --- | --- |
| Video | H.264, 1344 × 768, 24 fps, 153 frames |
| Audio | AAC, 32 kHz, stereo, 204,000 PCM samples per channel before AAC padding |
| Duration | 6.375 seconds |
| `mode`, `num_steps`, `seed` | `sgf`, 4, 42 |
| `chunk_latent_frames`, `window_chunks` | 5, 8 |
| `student_rope_mode`, `final_step_size_scale` | `native_absolute`, 0.5 |
| `video_shift`, `audio_shift` | 12, 3 |
| `sgf_condition_cache` | `true` |

<a id="validation-scope"></a>

## Inference backends

The [installation commands](../README.md#gpu-requirements) use PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.8. See [requirements.txt](../requirements.txt) for the remaining versions.

- **Offline inference** uses FlashAttention when available and PyTorch SDPA otherwise.
- **Live CUDA graphs** require a FlashAttention 2 or 3 KV-cache kernel on every transformer worker. Run `gwm-elysium check` to inspect the installed backend.

## Reproduce a timed clip

Start with the [six-second timeline](../README.md#timed-prompts). To replay the same edits, save the [planned requests](prompts.md#compare-event-rewrites) and reuse the seed and checkpoint.

For a prerecorded three-minute clip at 1344 × 768, add `--alignment nearest --duration-ms 180000 --max-packed-tokens 16000000` to `generate`. The renderer budgets 4,340 frames and returns 4,320. To replay the planned JSONL, pass `--pe off --request-canvas --max-packed-tokens 16000000` to `sample`.

`--alignment causal` waits for the next eligible boundary. For prerecorded cues, `--alignment nearest` can move an edit earlier. Frame indices below start at zero and use a 24 fps clock.

| Alignment | 30 s | 60 s | 90 s | 120 s | 150 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nearest` for prerecorded edits | 714 | 1445 | 2159 | 2873 | 3604 |
| `causal` for edits released during playback | 731 | 1445 | 2176 | 2890 | 3604 |
