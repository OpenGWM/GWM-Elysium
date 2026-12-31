# Live video editing

Edit a camera feed or a looping MP4 in your browser. The Omni Streaming Renderer generates 17 frames per chunk at 24 fps with a new 32 kHz stereo soundtrack. To render a file once and keep every frame, use [quality mode](quality.md).

## Set up the server

On Linux, [install PyTorch and torchvision](../README.md#gpu-requirements) for your CUDA version and download the [base model and adapter](../README.md#prepare-the-weights). [Download TAEH3 separately](../README.md#live-demo) for the live encoder and decoder. Run the following from the repository root with Python 3.11+ and a PyAV build that supports libx264 and AAC.

```bash
python -m pip install -e '.[inference,live]'
export GWM_MODEL_ROOT=/absolute/path/to/Ref2VA
export CKPT=/absolute/path/to/GWM-Elysium-v1
export TAE=/absolute/path/to/taeh3.safetensors
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" --taeh3-model "$TAE"
```

## Start the interface

```bash
gwm-elysium live \
  --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --taeh3-model "$TAE" --taeh3-encode --decode taeh3
```

Open [localhost:8000](http://localhost:8000) in a browser with Media Source Extensions, H.264 and AAC support. For a remote GPU server, run `ssh -N -L 8000:127.0.0.1:8000 user@gpu-host` on your laptop. Camera access requires localhost or HTTPS.

1. Search the 227 presets or type an edit, such as “Change the background to a rainy street with reflected neon lights.” Select **展开** to browse the full grid.
2. Click **打开摄像头** to start the camera. The **上传参考图** menu accepts up to four images. Assign each one a role for clothing, background, style or subject.
3. Use **生效** to apply another instruction while the session is running. Open **条件 / 监控** to inspect the conditioning specification and timing.
4. Select **结束** to stop the session and **下载 MP4** to save the recording.

Choose **换人** to browse 50 character presets. A three-view portrait uses three of the four reference slots for one person. Select **叠加** to add an outfit or a background in the remaining slot. **组合** includes ready-made pairings. The server loads the 56 built-in images by name.

For **camera input**, the browser sends up to 12 JPEGs per second and leaves the microphone off. The server resamples frames to 24 fps and skips stale frames to keep up.

For **MP4 input**, choose `sample_dance.mp4` or `sample_webcam.mp4` from the server video menu. The player loops the file at 24 fps and discards its audio. Other frame rates change the playback duration. The download holds up to 180 chunks (about two minutes). Check `record_truncated` in the session stats for longer recordings.

Use `--assets-dir /path/to/videos` to serve your own 24 fps H.264 files. Clients can download its MP4 files and use JPEG, PNG or WebP files as references by name. The server skips subdirectories and symlinks.

## Preset prompts

The [preset catalog](../gwm_elysium/live/web/demo_assets/presets.json) stores each card’s edit instruction, reference bindings and final `compiled_prompt`. Selecting one preset sends that prompt directly to the renderer. Editing or combining presets uses the editable instructions and active references.

| Presets | How the prompts were prepared |
| --- | --- |
| 170 text-only edits | Qwen4-35B-A3B refined the visual instruction. The [three-section template](../gwm_elysium/pe/prompts/v2v_template.md) combined it with the original sound and music cues. |
| 57 reference-guided edits | Qwen4-35B-A3B used the [six-section system prompt](../gwm_elysium/pe/prompts/core.system.txt) with grouped references, motion constraints and six frames from the sample clip. |

Both sets were prepared offline with thinking enabled. Using a saved preset requires no Qwen4 service. For optional frame-specific adjustments, see [Choose the conditioning planner](#choose-prompt-enhancement).

## Choose a deployment profile

Live and file editing default to **1344 × 768** on every [deployment profile](../gwm_elysium/live/profiles). Set both `--width` and `--height` for another resolution. Single-GPU inference requires 90 GiB. Multi-GPU inference requires SM80 or newer and at least 40 GiB per GPU. Cards below 70 GiB need row-wise FP8 support for both the transformer and conditioner. Larger cards keep the conditioner in BF16. Use `--fp8-qwen 1` to store it in FP8 as well.

| Launch options | Device layout | Default KV window at 768p |
| --- | --- | ---: |
| `--profile 1gpu_h200` | Host and transformer share one H200 | 6 |
| `--profile 8gpu_h200` | One host and seven workers | 8 |
| `--profile 16gpu_h200` | Two host GPUs and 14 workers on two nodes | 8 |
| `--profile 4gpu_ada` | Two host GPUs and two workers on 48 GB Ada cards | 2 |
| `--gpus 8 --v2v-enc-tiled` | One host and seven workers on 48 GB Ada cards | 4 |
| `--gpus 8 --kv-window 4 --fp8 0 --graph 0 --v2v-enc-tiled` | One host and seven workers on 80 GB A100s | 4 |

- For **VAE decoding**, the default `--dist-vae-decode -1` decodes locally on one or four GPUs and distributes work on eight or sixteen. Use `0` for local decoding or `1` for sharding across multiple workers.
- Check `GET /api/config` for the maximum **KV history** at each resolution. Omit `kv_window` to cap the configured window at the device limit. Requests above the limit return HTTP 422.
- Live sessions use `sliding_local` RoPE and refresh generation history every 15 chunks (10.625 seconds). A manual edit restarts that interval. Use `--refresh-chunks` to change it. With `native_absolute`, the default is nine chunks. Quality mode follows the checkpoint.
- For **reference encoding**, keep `--v2v-enc-tiled` consistent between runs. Tiling can affect image detail.

## Choose a decoder

The demo uses TAEH3 to encode incoming video and decode each output chunk without lookahead. Still references use the native VAE.

| Video path | Launch options |
| --- | --- |
| TAEH3 input and output | `--taeh3-model "$TAE" --taeh3-encode --decode taeh3` |
| Native VAE input and output | `--decode exact` (CLI default). Decoding waits for the next chunk to blend overlapping windows. |

## Launch on two nodes

Install the same package and mount the weights at matching paths on both nodes. Set `TAE` to the downloaded weights on both nodes. Store any input MP4 on node zero. Set `MASTER_ADDR` to a reachable address for node zero and choose a free port. Run the command on both nodes with the corresponding rank.

```bash
export MASTER_ADDR=node0
export NODE_RANK=0  # set to 1 on the second node
gwm-elysium check --gpus 16 --nodes 2 --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" --require-fa3
gwm-elysium live --profile 16gpu_h200 \
  --master-addr "$MASTER_ADDR" --master-port 29500 --node-rank "$NODE_RANK" \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --taeh3-model "$TAE" --taeh3-encode --decode taeh3
```

Each node launches eight processes. Node zero serves the browser. Its first GPU encodes the source and its second handles Qwen3-VL conditioning and media decoding. The remaining 14 GPUs run the transformer with sequence parallelism and can decode VAE tiles.

### Check acceleration

For DiT graph replay on Hopper, install FlashAttention 3 on both nodes. Match the PyTorch and CUDA versions and enable BF16 forward attention and KV-cache support for head dimension 128. See [inference backends](reproduction.md#inference-backends).

```bash
python -m pip install /path/to/matching/flash_attn_3-*.whl
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" --require-fa3
```

The check runs the kernels on each visible GPU. Other attention options include FlashAttention 2 and PyTorch SDPA. Inspect `attention_backend` and `fp8_enabled` in `GET /api/health`. GPUs below 70 GiB use a smaller history and disable graph capture.

<a id="choose-prompt-enhancement"></a>

## Choose the conditioning planner

Live editing shares the [Standalone Conditioning Planner](rewriter.md) policy and verifier with benchmark replay.

- **Source only.** The local fast path inserts the instruction and sound hints into the three-section `live_video_editing` template, even with `--pe gemini`.
- **One to four references.** The planner binds each picture to a subject and operation for `reference_guided_editing`. A model backend receives the instruction, references and at most one visible source frame. A file session can start with frame zero. In fast mode, use `<Picture 1>`, `<Picture 2>` and so on in upload order.

| Option | Reference handling |
| --- | --- |
| `--pe auto` | Selects `fast` for the browser server. |
| `--pe fast` or `--pe off` | Compiles reference roles and descriptions locally. |
| `--pe gemini` | Uses [Gemini 3.8 Flash](rewriter.md#configure-gemini) with `PE_BASE_URL` and `PE_API_KEY`. |
| `--pe qwen4` | Uses [Qwen4-35B-A3B-FP8](rewriter.md#serve-qwen4) with thinking disabled. |
| `--pe api` | Sends one request at temperature 0. Set `PE_BASE_URL`, `PE_MODEL` and `PE_API_KEY`. The live engine falls back to `Qwen3-VL-8B-Instruct` if no model is specified. |
| `--pe shared` | Uses the full Qwen3-VL conditioner on its resident GPU. Requires at least 70 GiB and cannot use `--offload-vlm`. |
| `--pe local --pe-model PATH --pe-device cuda:0` | Loads a separate Qwen3-VL model on the selected GPU. |

All 227 presets ship with compiled prompts. Selecting one applies its saved prompt immediately. With `--pe shared` or `--pe local`, turn on **实时增强** to adapt a single reference preset to the current scene. At startup and when you switch presets, Qwen3-VL reads one source frame and adds constraints for visible details such as hand contact and occlusion. The edit keeps the original reference bindings, source performance and audio plan. Stacked presets and timed edits skip this step.

To **preview and replay** a plan, call `POST /api/pe/compile` and pass `compiled_prompt` unchanged, including newlines, to `/api/session` or `/api/edit/{sid}` with the same references. The verifier checks the specification and any explicit replacement targets without another model call.

The live editor can fall back to local planning if a model request fails. Inspect `pe.effective_backend` and `pe.fallback_reason` in the response. With `--pe gemini --require-pe`, planning failures return HTTP 502 and timed cues must be precompiled.

Select **摄像头快速启动** to start with a local draft while using a model backend. Once playback starts, the browser requests a plan if the instruction is unchanged. Scheduled sessions and strict mode wait for planning before playback.

## Timed edits

Enter a schedule in the prompt panel or include `cues` in the initial `POST /api/session` body.

```json
{"instruction":"Keep the wall white.","cues":[{"at_ms":1000,"prompt":"Make the wall blue."}]}
```

The server validates the schedule at startup and lists planned frames in `meta.cue_frames`. With [causal timing](harness.md#event-timing), a cue at 1 second updates denoising at frame 34, including across history refreshes. Decoder lookahead can shift the first visible change.

- A zero-time cue replaces the opening. The last cue at each boundary wins unless a manual edit takes priority at that boundary. Later cues remain active.
- Plain cues use the local template with the current references. Compiled cues must match the reference count. When a reference change invalidates a cue, the server skips it and records the reason in `meta.last_edit_error`.
- `POST /api/edit/{sid}` replaces the description. Supply a nonempty `refs` array to replace the pictures, omit it or pass `[]` to keep them, or send `"clear_refs": true` to remove them.
- **单选** (`"restart": true`) starts a new generation from the current input with the selected preset. The opening chunk uses eight denoising steps and subsequent chunks use four. Playback, recording and scheduled cue times continue uninterrupted.
- **叠加** combines selected presets and retains generation history. Scheduled cues also retain history. A typed edit resets history without restarting the sampler. To reset just the history, send `"clear_hist": true` on an edit or call `POST /api/refresh_hist/{sid}`.
- **还原** (`"passthrough": true`) clears the edit and references. The stream and recording use the input frames with silence until the next edit or scheduled cue.
- Compare the returned `revision` with `applied_revision` in `GET /api/stats/{sid}` to see when the edit takes effect. A response with `superseded: true` means a newer edit took priority.

For incremental edits to an offline clip, see [timed prompts](../README.md#timed-prompts).

## Measure a running server

The example uses the bundled dance video. The benchmark starts a new session, replacing the active one.

```bash
gwm-elysium benchmark --sample sample_dance.mp4 --chunks 21 --unpaced \
  --prompt "Keep the original scene and motion." \
  --edit "Change the lighting to warm sunset light." --edit-after 4 \
  --json timing.json --output stream.mp4
```

The client checks video and audio counts in the WebSocket stream. Use `--unpaced` for sustained throughput or omit it to feed frames at 24 fps. Warm up each decoder and resolution before comparing runs. To isolate throughput, omit the edit and keep the prompt, seed and media fixed.

| Metric | Interpretation |
| --- | --- |
| First frame | Time from the session request, including initial planning |
| Edit latency | Time until the server reports the new active prompt. The benchmark retains history. Visible changes can arrive later. |
| Output interval (`period_ms`) | Compare p50 and p95 with the 708.3 ms playback budget for 17 frames. Steady-state percentiles exclude the first two chunks and the final decoder flush. |
