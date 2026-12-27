# GWM-Elysium-v1 prompt rewriter

Turn one instruction and optional local media into a prompt for GWM-Elysium-v1.
Pass the returned `model_prompt` string to inference with the corresponding media
in the same order. The rewriter does not generate video.

The editing and benchmark paths share six task definitions and one compiler. Editing a source without references uses a local template. The other five tasks can use **Gemini 3.8 Flash** to produce six English sections, preserving the language of quoted text and dialogue. The [avatar](avatar.md) has a separate dialogue and direction model.

## Choose a task

These are the six compilation paths in Table 12 of the paper. Use the `--task` value with `rewrite` or `generate`. The last column gives the corresponding sampler IDs for existing benchmark manifests.

| Task | `--task` | Visual inputs | Compilation | Sections | Sampler IDs (AV / video only) |
| --- | --- | --- | --- | ---: | --- |
| Text-to-AV generation | `text_to_av` | None | MLLM | 6 | `t2va` / `t2v` |
| Image-and-text-to-AV generation | `image_and_text_to_av` | One first frame | MLLM | 6 | `ti2va` / `ti2v` |
| Reference-guided generation | `reference_guided_generation` | 1–9 pictures | MLLM | 6 | `multiref_va_gen` / `multiref_video_gen` |
| Reference-guided editing | `reference_guided_editing` | Source video and 1–9 pictures | MLLM | 6 | `multiref_va_edit` / `multiref_video_edit` |
| Proxy video rendering | `proxy_video_rendering` | Control video and optional first frame | MLLM | 6 | — / `image_proxy_video` |
| Live video editing | `live_video_editing` | Source video | Local template | 3 | — / `general_v2v` |

All six paths require text. None accepts audio files. The full prompt contains `subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape` and `non_diegetic_music`. The source-only template contains `subject_definitions`, `edit_instruction` and `summary`.

Use natural language for anatomical directions such as “she raises her right hand.” For placement within the frame, describe the viewer’s perspective when clear. In a [timed edit](prompts.md#compare-event-rewrites), the rewriter sees the original opening, prior released instructions and the current control. It checks explicit actions, phases and durations before accepting the response.

For reference-guided live previews, the optional `--pe fast` mode assembles the same six sections locally from reference roles and descriptions. For offline replay the sampler task controls audio. Use `t2v`, `ti2v`, `multiref_video_gen` or `multiref_video_edit` for silent output. The two video-only tasks keep their original modes. The [file renderer](quality.md) can generate audio for source edits. Live and quality modes accept up to four pictures.

## Quick start

Run these commands from the repository root with Python 3.11 or newer.

```bash
python -m pip install -e .
python -m gwm_elysium rewrite --task text_to_av \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice." --dry-run
```

A dry run checks the task and media locally. It needs no credentials
and returns JSON with `model_prompt: null`, zero attempts and the media counts.

For a source edit without reference pictures, supply an existing file. The rewriter checks its path, skips decoding and inserts the trimmed instruction verbatim. English is recommended. Keep the leading newline and template spacing when saving the result.

```bash
gwm-elysium rewrite --task live_video_editing --video ride.mp4 --prompt "Make the jacket blue."
```

With reference pictures, repeat `--picture` in the same order you will use at inference. File PE samples six frames by default, including both endpoints. Use `--num-frames` to change the count. The live server only passes a visible frame.

```bash
gwm-elysium rewrite --task reference_guided_editing --video ride.mp4 \
  --picture jacket.jpg --prompt "Replace the rider's jacket." --dry-run
```

## Configure Gemini

Use an OpenAI-compatible chat endpoint that serves `gemini-3.8-flash`. Enter your provider's base URL and API key at the Bash prompts. The client appends `/chat/completions`. Only send instructions and media you can share with that provider.

```bash
read -r -p 'PE base URL: ' PE_BASE_URL
read -rs -p 'PE API key: ' PE_API_KEY
export PE_BASE_URL PE_API_KEY
export PE_MODEL=gemini-3.8-flash
gwm-elysium rewrite --task text_to_av \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice." > opening.json
python -m json.tool opening.json
```

Save the returned `model_prompt` if you need to replay the same input. Separate calls can produce different wording. The client requests temperature 0.2 on the first attempt and 0.1 on subsequent attempts. It leaves Gemini's reasoning settings to the endpoint.

The system instructions retain the original `H3-omni` wording used for the reference run. The package name and the checkpoint are GWM-Elysium-v1.

For an editable install, you can copy [`.env.example`](../.env.example) to `.env` in the repository root. Keep the copy private. A wheel install can use environment variables directly.

| Variable | Purpose |
| --- | --- |
| `PE_BASE_URL` | Base URL of the chat service |
| `PE_API_KEY` | Credential for the configured endpoint |
| `PE_MODEL` | Model ID for `rewrite` and `--pe api`. Defaults to `gemini-3.8-flash`. |
| `PE_MAX_TOKENS` | Response token limit for offline rewriting. Defaults to `8192`. |

Use `--pe api` with `generate` or `live` to select another compatible model through `PE_MODEL`. The explicit options `--pe gemini` and `--pe qwen4` select their respective models. Describe sounds in the instruction. Audio reference files are unsupported.

## Serve Qwen4

For local rewriting, run vLLM in a **separate Python environment** with its own GPU memory budget. The renderer and vLLM use different PyTorch and Transformers builds. The tested H200 configuration used vLLM `0.35.0rc1.dev710+g62d07cb8a` with the `qwen4` reasoning parser.

Set `QWEN4_DIR` to a local copy of `Qwen/Qwen4-35B-A3B-FP8`. Review the model code first. The `--trust-remote-code` flag allows it to execute in the serving process.

```bash
export QWEN4_DIR=/path/to/Qwen4-35B-A3B-FP8
CUDA_VISIBLE_DEVICES=0 VLLM_USE_RUST_FRONTEND=0 vllm serve "$QWEN4_DIR" \
  --served-model-name Qwen/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8001 --trust-remote-code \
  --enable-prefix-caching --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.56 \
  --disable-flashinfer-autotune --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --reasoning-parser qwen4
```

Keep the server running. In another terminal, activate the GWM-Elysium environment and configure the local endpoint. Use a separate shell from your Gemini client so that the two services do not share credentials.

```bash
curl -fsS http://127.0.0.1:8001/v1/models
export PE_BASE_URL=http://127.0.0.1:8001/v1
export PE_MODEL=Qwen/Qwen4-35B-A3B-FP8
unset PE_API_KEY
gwm-elysium rewrite --task text_to_av \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice."
```

Use `--pe qwen4` with `generate` or `live`. The Qwen4 client sends `reasoning_effort="none"` to disable thinking. Check `pe_meta.model` in the response from `rewrite`. In a two-node live deployment, node zero is the client.

## Save a benchmark input

The [generation API](prompts.md) binds the final prompt to the input media. Pass a sampler name to select silent or audiovisual output explicitly. Store the returned record in JSONL and replay it with `sample`. Repeated model calls can produce different text.

```python
import json
from pathlib import Path

from gwm_elysium import CoreRequest, prepare

scene = CoreRequest("multiref_video_edit", "Replace the rider's jacket.",
                    video=Path("ride.mp4"), pictures=(Path("jacket.jpg"),))
record = prepare(scene, "edited.mp4", pe="gemini", width=832, height=480)
Path("request.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
```

```bash
gwm-elysium sample --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --requests request.jsonl --request-canvas --seed 42
```

For the same workflow on the command line, `generate --pe gemini` rewrites and samples once. Plain `generate` passes through the supplied text. The standalone `rewrite` command and Python `gwm_elysium.pe.rewrite_prompt` return `model_prompt`, the input task, the PE task family, the sampler audio mode and `pe_meta`. A dry run returns a null prompt.
