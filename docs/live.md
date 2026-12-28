# Live video editing

Use a camera feed or your own MP4 as the source for a live edit. The browser sends frames to the server, where a four-step GWM-Elysium-v1 model generates video and a 32 kHz stereo soundtrack in 17-frame chunks at 24 fps. The camera sends up to 12 JPEGs per second. The server timestamps incoming frames, resamples to 24 fps and skips old frames if inference falls behind. The microphone stays off.

For a complete MP4 with the original frame count and no interactive refresh, use [quality mode](quality.md). For offline benchmark inputs and prompt replay, see the [Standalone Conditioning Planner](rewriter.md).

## Set up the server

Run the commands from the [repository root](../README.md) on Linux. The live server needs both the `inference` and `live` dependencies. Install matching CUDA builds of PyTorch and torchvision first. Use Python 3.11 or later, a supported NVIDIA GPU, and a PyAV build with libx264 and AAC encoding.

```bash
python -m pip install -e '.[inference,live]'
export GWM_MODEL_ROOT=/absolute/path/to/Ref2VA
export CKPT=/absolute/path/to/GWM-Elysium-v1
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
```

Use the [Ref2VA base and the released four-step adapter](../README.md#prepare-the-weights). Keep the following files together in the adapter directory.

- `lora_diffusion_pytorch_model.safetensors`
- `resolved_args.json`
- `omni_config.json`

The live engine uses the base VAE. Supply the weights and any input media separately.

## Start the interface

```bash
gwm-elysium live \
  --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
```

The default address is [http://localhost:8000](http://localhost:8000). For a remote GPU host, keep the service on loopback and run `ssh -N -L 8000:127.0.0.1:8000 user@gpu-host` on your laptop. Use a browser with Media Source Extensions, H.264 and AAC playback. Camera access requires localhost or HTTPS and your permission.

1. Choose a text preset or type an edit, such as “Change the background to a rainy street with reflected neon lights.”
2. Click **打开摄像头** to start the camera. The **上传参考图** menu accepts up to four images. Assign each one a role for clothing, background, style or subject.
3. Use **生效** to apply another instruction while the session is running. Open **条件 / 监控** to inspect the conditioning specification and timing.
4. Select **结束** to stop the session and **下载 MP4** to save the available recording.

To work without a camera, create `demo_assets/` on the server and add a short 24 fps H.264 MP4. Set `--assets-dir` to use a different directory. Refresh the page to see the video selector. The server loops the entire video at 24 fps and ignores its audio. Other input rates will change the playback duration. The live download contains up to 180 chunks (about two minutes). Check `record_truncated` in the session stats for longer runs.

Keep only files you are authorized to share in the assets directory. The video selector and download route serve regular `.mp4` files there. The API can also use `.jpg`, `.jpeg`, `.png` or `.webp` files by name as prompt references. Both paths ignore symlinks and subdirectories.

## Choose a deployment profile

Choose one layout. The [bundled profiles](../gwm_elysium/live/profiles) set resolution, history and worker placement. Start at a lower resolution to assess throughput before increasing the size.

| Launch options | Device layout | Suggested starting resolution |
| --- | --- | --- |
| `--profile 1gpu_h200` | Host and transformer share one H200 | 832 × 480 |
| `--profile 8gpu_h200 --width 1024 --height 576` | One host and seven workers | 1024 × 576, profile defaults to 1344 × 768 |
| `--profile 16gpu_h200 --width 1024 --height 576` | Two host GPUs and 14 workers on two nodes | 1024 × 576, profile defaults to 1344 × 768 |
| `--profile 4gpu_ada` | Two host GPUs and two workers on 48 GB Ada cards | 832 × 480 |
| `--gpus 8 --kv-window 8` | One host and seven workers on 48 GB Ada cards | 832 × 480 |
| `--gpus 8 --kv-window 4 --width 832 --height 480 --fp8 0 --graph 0` | One host and seven workers on 80 GB A100s | 832 × 480 |

By default, `--dist-vae-decode -1` decodes locally on one or four GPUs and distributes decoding across workers on eight or sixteen GPUs. Use `0` to force local decoding or `1` to enable sharding when there are multiple workers.

Single-GPU inference requires at least 90 GiB. Multiple GPUs require SM80 or later and at least 40 GiB per card. Below 70 GiB the engine requires row-wise FP8 support for the transformer and conditioner. An L40S or a modified 48 GB RTX 4090 can serve as a preview device. The standard 24 GB RTX 4090 lacks sufficient memory. These requirements do not guarantee 24 fps.

For example, check a four-card Ada machine before starting a 480p preview.

```bash
gwm-elysium check --gpus 4 --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
gwm-elysium live --gpus 4 --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --width 832 --height 480 --kv-window 4 --fp8 1 --v2v-enc-tiled --dist-vae-decode 0
```

The server advertises the maximum KV history per resolution in `GET /api/config`. Omit `kv_window` to use the configured window capped at the device limit. An explicit request above the limit returns HTTP 422 before starting a session. Keep the encoder settings identical when comparing results. Tiled and full-frame reference encoding can produce different pixels.

## Choose a decoder

| Option | First output | Weights |
| --- | --- | --- |
| `--decode exact` (default) | Waits for the next chunk to blend overlapping windows | Native VAE |
| `--low-latency` | Decodes each chunk immediately using the available context | Native VAE, equivalent to `--decode immediate` |
| `--low-latency --taeh3-model /path/to/taeh3.safetensors` | Runs the small causal decoder without lookahead | Separate TAEH3 weights, equivalent to `--decode taeh3` |

The adapter does not include TAEH3. Both low-latency decoders can change the output. The source video still uses the native encoder unless you explicitly select `--taeh3-encode`.

## Launch on two nodes

Install the same package on both machines. Make the renderer weights available at the same paths. Put the input MP4 on node zero and check that it can reach the [Gemini endpoint](rewriter.md#configure-gemini). Choose a reachable address for node zero and a free rendezvous port. Run the following on both nodes with `NODE_RANK=0` on the first and `NODE_RANK=1` on the second.

```bash
export MASTER_ADDR=node0
export NODE_RANK=0  # set to 1 on the second node
gwm-elysium check --gpus 16 --nodes 2 --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" --require-fa3
gwm-elysium live --profile 16gpu_h200 \
  --master-addr "$MASTER_ADDR" --master-port 29500 --node-rank "$NODE_RANK" \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --pe gemini --require-pe --low-latency
```

Only node zero serves the live interface. Its first GPU encodes source video. Its second runs the Ref2VA Qwen3-VL conditioner and handles media decoding. The remaining GPUs run the transformer with sequence parallelism. Native VAE decoding can also use the transformer workers for spatial tiles. The command launches eight processes per node.

### Check acceleration

FlashAttention 3 is optional for basic use. For DiT graph replay on Hopper, install a build of `flash_attn_3` that matches the installed PyTorch and CUDA runtime on both nodes. The [reference environment](reproduction.md#validation-scope) used a 3.0.0b1 wheel built from the FlashAttention `hopper/` directory. You need BF16 forward attention and KV-cache support for head dimension 128. The regular requirements file leaves this hardware-specific dependency out.

```bash
python -m pip install /path/to/matching/flash_attn_3-*.whl
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" --require-fa3
```

The strict check runs the kernels on each visible GPU. Without FA3, workers can use a compatible FlashAttention 2 or PyTorch SDPA backend. Inspect `attention_backend` and `fp8_enabled` in `GET /api/health` to check the selected kernels. Devices below 70 GiB use a smaller history and disable graph capture.

<a id="choose-prompt-enhancement"></a>

## Choose the conditioning planner

The [live conditioning planner](../gwm_elysium/pe/live.py) shares its planning policy, media labels and deterministic verifier with the [standalone planner](rewriter.md). With no reference images, the server inserts your instruction and optional sound hints into the local `live_video_editing` template. This path needs no model call or video decode, even with `--pe gemini`.

With one to four references, the task is `reference_guided_editing`. Each picture is bound to its subject and operation. The live backend sees at most one source frame, either the current camera image or the visible frame of a video. A file session can use frame zero at startup.

| Option | Reference handling |
| --- | --- |
| `--pe auto` | Selects `fast` for the browser server. |
| `--pe fast` or `--pe off` | Compiles reference roles and descriptions locally. No vision service is contacted. |
| `--pe gemini` | Uses [Gemini 3.8 Flash](rewriter.md#configure-gemini) with `PE_BASE_URL` and `PE_API_KEY`. |
| `--pe qwen4` | Uses [Qwen4-35B-A3B-FP8](rewriter.md#serve-qwen4) with thinking disabled. |
| `--pe api` | Uses a compatible vision endpoint configured with `PE_BASE_URL`, `PE_MODEL` and `PE_API_KEY`. |
| `--pe shared` | Uses the full Qwen3-VL conditioner on its resident GPU. Requires at least 70 GiB and cannot use `--offload-vlm`. |
| `--pe local --pe-model PATH --pe-device cuda:0` | Loads a separate local Qwen3-VL model. Reserve memory for that model. |

The configured service can receive your instruction, camera frame and uploaded images. Choose a trusted provider and obtain consent before sharing media. Keep credentials out of command lines and source files.

Use `POST /api/pe/compile` to preview a prompt. Send the returned `compiled_prompt` unchanged to `/api/session` or `/api/edit/{sid}` with the same references. Keep leading and trailing newlines. The verifier checks the saved specification without running the planner again. In a response, inspect `pe.effective_backend` and `pe.fallback_reason` to see whether a model ran or the local compiler handled a failed rewrite.

Use `--pe gemini --require-pe` to return HTTP 502 on a failed reference-guided planning request. This also requires precompiled cues. Source-only instructions still use the local template.

For a faster camera start with references and a model backend, select **摄像头快速启动**. The first frames use a local draft. After playback begins, the browser requests MLLM planning only if the user has not edited the prompt. Scheduled sessions and strict mode wait for planning at startup.

For multiple pictures in fast mode, use numbered labels such as `<Picture 1>` and `<Picture 2>`. They bind to distinct subjects in picture order. Explicit replacement targets are checked against the returned plan. When a model endpoint is used for reference-guided live or quality editing, the initial request and any revision share two attempts.

## Timed edits

The server checks all cues before starting. If a manual reference change invalidates a later cue, the server skips that cue, reports the reason in `meta.last_edit_error` and continues the session.

Enter a schedule in the prompt panel or include `cues` in the initial `POST /api/session` body.

```json
{"instruction":"Keep the wall white.","cues":[{"at_ms":1000,"prompt":"Make the wall blue."}]}
```

The server always uses [causal timing](harness.md#event-timing). A cue at 1 second changes denoising conditions at frame 34, even across a history refresh. The decoder can use lookahead, so this does not guarantee the first changed pixel. A zero-time cue replaces the opening edit. The last cue on a boundary wins. A manual edit on the same boundary takes precedence and later cues remain active. Plain scheduled prompts use local formatting with the current references. You can also supply a compiled prompt that matches the reference count. The server reports planned frame numbers in `meta.cue_frames`.

Each call to `POST /api/edit/{sid}` replaces the description. A nonempty `refs` array sets new references. Omitting `refs` or passing `[]` keeps the latest accepted images, even if the worker has not applied them yet. Pass `"clear_refs": true` to remove them. The browser sends `clear_hist: true` on manual edits. API clients can retain history with `clear_hist: false`.

A successful edit returns a `revision`. If an earlier slow request finishes after a newer accepted edit, its response reports `superseded: true`. Compare the accepted revision to `applied_revision` in `GET /api/stats/{sid}` to check whether the model has consumed the update. For incremental instructions on an offline clip, use [timed prompts](../README.md#timed-prompts).

## Measure a running server

Put a 24 fps file named `input.mp4` in the server's assets directory. Run this command on the client while the server is idle. It starts a new session and replaces any current session.

```bash
gwm-elysium benchmark --sample input.mp4 --chunks 21 --unpaced \
  --prompt "Keep the original scene and motion." \
  --edit "Change the lighting to warm sunset light." --edit-after 4 \
  --json timing.json --output stream.mp4
```

The client decodes the received WebSocket stream and checks frame and audio counts. First-frame time starts at the session request and includes any initial conditioning planning. The benchmark preserves history on edits. Edit time ends when the server reports the new active prompt. Visible changes can arrive later. The report omits the first two chunks and the final decoder flush from the steady-state percentiles. It includes the per-chunk history, prompt information and peak GPU memory.

For a local server, benchmark HTTP requests to `localhost`, `127.0.0.1` or `::1` bypass proxy settings. Use `--unpaced` to measure sustained throughput. Omit it for a 24 fps input clock. Each 17-frame output covers 708.3 ms of playback. Compare the output interval (`period_ms`) to this budget and inspect both p50 and p95. Warm up once per decoder and resolution before comparing runs. To isolate throughput, omit the edit and use identical compiled prompts, seeds, input media and decoder settings.

### Earlier measurements on 16 H200 GPUs

These historical measurements come from version 0.1.2. The current release has a different prompt path, input handling and playback buffering. Measure your own server with the command above before choosing a latency target.

The test used the [cup example](reproduction.md#reproduce-the-text-to-av-example) at seed 42, a fixed precompiled prompt and the [reference software stack](reproduction.md#validation-scope). Each row pools two unpaced 21-chunk runs on 14 transformer workers with FP8 projections, FA3 and CUDA graphs. The intervals include generation, audio and video decoding and muxing. Model startup, conditioning planning and input pacing were excluded.

| Resolution | Output decoder | p50 interval | p95 interval | Mean throughput |
| --- | --- | ---: | ---: | ---: |
| 1024 × 576 | Native exact | 481 ms | 547 ms | 35.7 fps |
| 1024 × 576 | Native immediate | 480 ms | 527 ms | 36.3 fps |
| 1024 × 576 | TAEH3 | 394 ms | 438 ms | 44.0 fps |
| 1344 × 768 | Native exact | 687 ms | 801 ms | 25.1 fps |
| 1344 × 768 | Native immediate | 673 ms | 796 ms | 25.5 fps |
| 1344 × 768 | TAEH3 | 612 ms | 709 ms | 28.0 fps |

Start at 1024 × 576 for more headroom. At 1344 × 768, all three decoders exceeded the playback budget on some chunks. A new resolution can also trigger graph capture. The two-node server took about three minutes to become ready in this run, including weight loading and warmup. Storage speed and compiler caches affect startup.
