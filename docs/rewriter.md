# GWM-Elysium-v1 Standalone Conditioning Planner

The standalone conditioning planner converts one instruction and its optional visual inputs into the **structured conditioning specification** $P_t$. It supports single-turn and offline tasks. The CLI and Python API return $P_t$ as `model_prompt`. Pass this string to the renderer unchanged, with the same media in the same order.

The paper's stateful **Omni Planner** manages interaction memory across turns. It uses the same **Stateful Multimodal Reference Sequence** $\mathcal{R}_t=(P_t,I_t,F_t,V_t,S_t)$. Here $I_t$ denotes reference pictures, $F_t$ the first frame, $V_t$ the source video and $S_t$ the structural control. Only the text component is returned by `rewrite`. See [timed edits](prompts.md#compare-event-rewrites) for successive instructions and [conversational avatars](avatar.md) for turn history.

## Choose a task

All six paths require a nonempty instruction. Supply a single `--video` when required and repeat `--picture` in reference order. The task names also work with `generate`. The last column lists the corresponding IDs for existing benchmark manifests.

| Task | `--task` | Visual inputs | Execution path | Sections | Sampler IDs (AV / video only) |
| --- | --- | --- | --- | ---: | --- |
| Text-to-AV generation | `text_to_av` | None | MLLM planning | 6 | `t2va` / `t2v` |
| Image-and-text-to-AV generation | `image_and_text_to_av` | One first frame | MLLM planning | 6 | `ti2va` / `ti2v` |
| Reference-guided generation | `reference_guided_generation` | 1–9 pictures | MLLM planning | 6 | `multiref_va_gen` / `multiref_video_gen` |
| Reference-guided editing | `reference_guided_editing` | Source video and 1–9 pictures | MLLM planning | 6 | `multiref_va_edit` / `multiref_video_edit` |
| Proxy video rendering | `proxy_video_rendering` | Control video and optional first frame | MLLM planning | 6 | — / `image_proxy_video` |
| Live video editing | `live_video_editing` | Source video | Local fast path | 3 | — / `general_v2v` |

### Local fast path

Source-only live video editing uses a deterministic three-section template. The planner checks that the source file exists and inserts the trimmed instruction verbatim. It needs no video decoding, settings or API key. English is recommended because the instruction is not translated. Omit section headers, Markdown fences and the template placeholder.

### MLLM planning

The remaining five tasks share a single audiovisual policy. The multimodal large language model (MLLM) produces a task-specific JSON plan. It groups pictures by subject and role. A binding can preserve identity (`identity_reference`), transfer attributes (`attribute_transfer`) or replace a named target in the source video (`replacement` with `source_target`).

You can write in any language. The planner requests English scene descriptions and preserves exact on-screen text, dialogue and lyrics in their original language. Use natural anatomical phrasing such as “she raises her right hand.” For positions within the frame, use the viewer's perspective when clear.

The planner accepts no reference audio files. Describe sounds in text. The renderer uses the sampler ID to select audiovisual or silent output. The [file renderer](quality.md) can generate sound for a source edit even though the `general_v2v` benchmark sampler is silent.

### Conditioning specification and verification

The deterministic verifier checks the JSON keys, ordered sections, contiguous media labels and reference coverage. It checks the subject tags in both captions and the 20–800 word limit on the assembled detailed description. For first-frame generation, the planner checks `observations` and leaves them out of $P_t$.

| Path | Sections in $P_t$, in order |
| --- | --- |
| Local fast path | `subject_definitions`, `edit_instruction`, `summary` |
| MLLM planning | `subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music` |

The two sound fields distinguish sounds in the scene from the score. A layer absent throughout the clip is written as `N/A`. On verification failure, the client returns the original request, the previous response and the verifier's diagnostics to the model. The initial call, transport retries and plan revisions share a budget of five attempts by default. In Python, set `max_attempts` to change that budget. Exhaustion raises `RuntimeError`.

The [live editor](live.md#choose-the-conditioning-planner) shares the deterministic verifier. Its `fast` mode also supports a local six-section draft based on reference roles. Live and quality editing accept up to four reference pictures.

## Quick start

Run these commands from the repository root with Python 3.11 or newer.

```bash
python -m pip install -e .
python -m gwm_elysium rewrite --task text_to_av \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice." --dry-run
```

A dry run validates local inputs and prepares the same visual inputs as a full request. It skips the model call and returns `model_prompt: null`, `pe_meta.dry_run: true` and `pe_meta.attempts: 0`.

For a source edit without reference pictures, supply an existing file. Keep the leading newline and template spacing when saving the result.

```bash
gwm-elysium rewrite --task live_video_editing --video ride.mp4 --prompt "Make the jacket blue."
```

With reference pictures, repeat `--picture` in the same order you will use at inference. For reference-guided editing and proxy video rendering, the planner selects the nearest frames to six evenly spaced timestamps, including both endpoints. Set `--num-frames` to change the count (minimum two). Short videos can repeat frames. Video frames precede pictures in the request. Both are RGB JPEGs with long sides capped at 768 and 1024 pixels respectively. The planner skips the video soundtrack. Live sessions pass at most one visible source frame.

```bash
gwm-elysium rewrite --task reference_guided_editing --video ride.mp4 \
  --picture jacket.jpg --prompt "Replace the rider's jacket." --dry-run
```

For generation, the role of a picture depends on the task. A first frame fixes the opening composition. A reference picture anchors the appearance of a subject. A proxy video supplies motion and layout.

```bash
gwm-elysium rewrite --task image_and_text_to_av --picture start.jpg \
  --prompt "The cyclist turns left and rings the bell." --dry-run

gwm-elysium rewrite --task reference_guided_generation --picture jacket.jpg \
  --prompt "A cyclist in this jacket rides through the market." --dry-run

gwm-elysium rewrite --task proxy_video_rendering --video proxy.mp4 --picture start.jpg \
  --prompt "Follow the cyclist's path through a busy market." --dry-run
```

## Python API

Use `rewrite_prompt` to obtain the specification without starting the renderer. This source-only edit runs locally.

```python
from gwm_elysium.pe import rewrite_prompt

plan = rewrite_prompt("live_video_editing", "Make the jacket blue.", video="ride.mp4")
print(plan["model_prompt"])
```

For MLLM planning, pass the first frame or ordered reference pictures in `pictures` and the source or control video in `video`. Use `dry_run=True` to inspect the task and media counts before sending a request.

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

For an editable install, you can copy [`.env.example`](../.env.example) to `.env` in the repository root. Keep the copy private. A wheel install can use environment variables directly.

| Variable | Purpose |
| --- | --- |
| `PE_BASE_URL` | Base URL of the chat service |
| `PE_API_KEY` | Credential for the configured endpoint |
| `PE_MODEL` | Model ID for `rewrite` and `--pe api`. Defaults to `gemini-3.8-flash`. |
| `PE_MAX_TOKENS` | Response token limit for offline planning. Defaults to `8192`. |

Use `--pe api` with `generate` or `live` to select another compatible model through `PE_MODEL`. The explicit options `--pe gemini` and `--pe qwen4` select their respective models. Describe sounds in the instruction. Audio reference files are unsupported.

## Serve Qwen4

For local MLLM planning, run vLLM in a **separate Python environment** with its own GPU memory budget. The renderer and vLLM use different PyTorch and Transformers builds. The tested H200 configuration used vLLM `0.35.0rc1.dev710+g62d07cb8a` with the `qwen4` reasoning parser.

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

For the same workflow on the command line, `generate --pe gemini` plans the input and samples once. Plain `generate` passes through the supplied text. The standalone `rewrite` command and Python `gwm_elysium.pe.rewrite_prompt` return `model_prompt`, the input task, the canonical task family, the sampler audio mode and `pe_meta`. A dry run returns a null prompt.
