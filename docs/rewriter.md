# GWM-Elysium-v1 Standalone Conditioning Planner

For single-turn and offline tasks, `rewrite` converts an instruction and optional visual inputs into the **structured conditioning specification** $P_t$. Pass the returned `model_prompt` to the renderer unchanged, with the same media in the same order. The `generate` and `sample` commands run this prompt enhancement (PE) step automatically and default to 1344 × 768.

The [Omni Planner](../README.md#architecture) uses the same control protocol across turns. See [timed edits](prompts.md#compare-event-rewrites) for successive instructions and [conversational avatars](avatar.md) for dialogue history.

## Choose a task

Use these task names with `rewrite` or `generate`. Each takes a text instruction. Supply one `--video` where indicated and repeat `--picture` in reference order.

| Task | `--task` | Visual inputs | Execution path | Sections | Sampler IDs (AV / video only) |
| --- | --- | --- | --- | ---: | --- |
| Text-to-AV generation | `text_to_av` | None | MLLM planning | 6 | `t2va` / `t2v` |
| Image-and-text-to-AV generation | `image_and_text_to_av` | One first frame | MLLM planning | 6 | `ti2va` / `ti2v` |
| Reference-guided generation | `reference_guided_generation` | 1–9 pictures | MLLM planning | 6 | `multiref_va_gen` / `multiref_video_gen` |
| Reference-guided editing | `reference_guided_editing` | Source video and 1–9 pictures | MLLM planning | 6 | `multiref_va_edit` / `multiref_video_edit` |
| Proxy video rendering | `proxy_video_rendering` | Control video and optional first frame | MLLM planning | 6 | — / `image_proxy_video` |
| Live video editing | `live_video_editing` | Source video | Local fast path | 3 | — / `general_v2v` |

### Local fast path

For source-only live video editing, the local three-section template preserves the instruction verbatim. Use plain English for the edit.

### MLLM planning

The other five tasks share one multimodal large language model (MLLM) policy. The model produces a JSON plan and groups reference pictures by subject and role. Use `identity_reference` to preserve identity, `attribute_transfer` to transfer attributes, or `replacement` with `source_target` to replace a specific subject.

Write in any language. The planner describes the scene in English and keeps dialogue, lyrics and on-screen text in the original language.

Describe sounds in text. The planner accepts pictures and video frames as media inputs. For source edits with generated sound, use [quality mode](quality.md).

### Conditioning specification and verification

The deterministic verifier checks the JSON fields, subject tags, media order, reference coverage and detailed description (20–800 words). For first-frame generation, `observations` guide planning and stay out of $P_t$.

| Path | Sections in $P_t$, in order |
| --- | --- |
| Local fast path | `subject_definitions`, `edit_instruction`, `summary` |
| MLLM planning | `subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music` |

Use `overall_soundscape` for sounds in the scene and `non_diegetic_music` for the score. Use `N/A` for an absent layer. The planner sends verification errors back to the model for correction. `max_attempts` sets the total request budget (default 5).

The [live editor](live.md#choose-the-conditioning-planner) shares the verifier. Its `fast` mode builds a six-section plan locally from the roles of up to four reference pictures.

## Quick start

From the repository root, check a text request on CPU.

```bash
python -m pip install -e .
python -m gwm_elysium rewrite --task text_to_av \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice." --dry-run
```

`--dry-run` prepares the inputs and reports media counts in `pe_meta` without calling a model. `model_prompt` is `null`.

To plan a source-only edit locally, supply a video file.

```bash
gwm-elysium rewrite --task live_video_editing --video ride.mp4 --prompt "Make the jacket blue."
```

For reference-guided editing and proxy rendering, the planner samples six frames from the first to the last timestamp. Set `--num-frames` to change the count (minimum 2). The model receives the frames before the pictures, as RGB JPEGs with long sides capped at 768 and 1024 pixels respectively.

```bash
gwm-elysium rewrite --task reference_guided_editing --video ride.mp4 \
  --picture jacket.jpg --prompt "Replace the rider's jacket." --dry-run
```

A first frame sets the opening composition. A reference picture guides appearance. A proxy video guides motion and layout.

```bash
gwm-elysium rewrite --task image_and_text_to_av --picture start.jpg \
  --prompt "The cyclist turns left and rings the bell." --dry-run

gwm-elysium rewrite --task reference_guided_generation --picture jacket.jpg \
  --prompt "A cyclist in this jacket rides through the market." --dry-run

gwm-elysium rewrite --task proxy_video_rendering --video proxy.mp4 --picture start.jpg \
  --prompt "Follow the cyclist's path through a busy market." --dry-run
```

## Python API

`rewrite_prompt` returns the same fields as the CLI. This edit runs locally.

```python
from gwm_elysium.pe import rewrite_prompt

plan = rewrite_prompt("live_video_editing", "Make the jacket blue.", video="ride.mp4")
print(plan["model_prompt"])
```

Use `pictures` for the first frame or ordered references and `video` for the source or control video. Set `dry_run=True` to inspect the input counts.

## Configure Gemini

Use an OpenAI-compatible endpoint serving `gemini-3.8-flash`. It receives the instruction and any selected frames and pictures. Enter the base URL without `/chat/completions`.

```bash
read -r -p 'PE base URL: ' PE_BASE_URL
read -rs -p 'PE API key: ' PE_API_KEY
export PE_BASE_URL PE_API_KEY
export PE_MODEL=gemini-3.8-flash
gwm-elysium rewrite --task text_to_av \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice." > opening.json
python -m json.tool opening.json
```

The `model_prompt` field in `opening.json` contains the compiled specification.

Set the variables below in your shell or copy [`.env.example`](../.env.example) to `.env` in an editable checkout.

| Variable | Purpose |
| --- | --- |
| `PE_BASE_URL` | Base URL of the chat service |
| `PE_API_KEY` | Credential for the configured endpoint |
| `PE_MODEL` | Model ID for automatic backend selection. Required by `--pe api`. |
| `PE_MAX_TOKENS` | Response token limit for offline planning. Defaults to `8192`. |

`rewrite`, `generate` and `sample` select Gemini 3.8 Flash when `PE_MODEL` is unset or `gemini-3.8-flash`, Qwen4 for `Qwen/Qwen4-35B-A3B-FP8`, and the configured API for other model IDs. With `generate` and `sample`, override the default `--pe auto` with `--pe gemini`, `--pe qwen4` or `--pe api`. The [live editor](live.md#choose-the-conditioning-planner) has its own defaults.

## Serve Qwen4

Run vLLM in a separate Python environment with the `qwen4` reasoning parser. Point `QWEN4_DIR` to a trusted copy of `Qwen/Qwen4-35B-A3B-FP8` because the server runs its custom code.

<details>
<summary>Launch vLLM on one H200</summary>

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

</details>

In a new terminal, activate the GWM-Elysium environment and connect to the local server.

```bash
curl -fsS http://127.0.0.1:8001/v1/models
export PE_BASE_URL=http://127.0.0.1:8001/v1
export PE_MODEL=Qwen/Qwen4-35B-A3B-FP8
unset PE_API_KEY
gwm-elysium rewrite --task text_to_av \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice."
```

`generate` and `sample` recognize this configuration automatically. Select `--pe qwen4` with `live`. The client disables thinking with `reasoning_effort="none"`.

## Save a benchmark input

Use [`prepare`](prompts.md) to bind the specification to the input media. Save the request as JSONL to replay it with `sample`. This example selects silent video.

```python
import json
from pathlib import Path

from gwm_elysium import CoreRequest, prepare

scene = CoreRequest("multiref_video_edit", "Replace the rider's jacket.",
                    video=Path("ride.mp4"), pictures=(Path("jacket.jpg"),))
record = prepare(scene, "edited.mp4")
Path("request.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
```

```bash
gwm-elysium sample --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --requests request.jsonl --request-canvas --pe off --seed 42
```

`--request-canvas` reads `sample_width`, `sample_height` and `sample_frames` from each record. `--pe off` preserves the saved opening and all [timed edits](prompts.md#compare-event-rewrites). For a new request, use `generate` to plan and render in one command.
