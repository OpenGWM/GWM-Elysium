<div align="center">

<img src="assets/gwm-elysium-v1-title.png" width="100%" alt="GWM-Elysium-v1" />

<p align="center"><a id="gwm-elysium-v1-an-agent-driven-real-time-streaming-interactive-world-model"></a><strong>GWM-Elysium-v1: An Agent-Driven Real-Time Streaming Interactive World Model</strong><br/><sub><strong>SII-GWM Team</strong> · Shanghai Innovation Institute</sub></p>

[![Project Page](https://img.shields.io/badge/Project_Page-0A55BD?logo=googlechrome&logoColor=white)](https://opengwm.github.io/GWM-Elysium-v1/) [![Demos](https://img.shields.io/badge/60%2B_Demos-087D72?logo=youtube&logoColor=white)](https://opengwm.github.io/GWM-Elysium-v1/#demos) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-GWM--Elysium--v1-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/OpenGWM/GWM-Elysium-v1) [![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)&nbsp;[![License](https://img.shields.io/badge/Code-Apache_2.0-35465C)](LICENSE)

</div>

**GWM-Elysium-v1** is an agent-driven general world model for next-generation interactive media. Built on a unified <a href="#architecture"><img src="assets/gwm-planner-renderer.svg" alt="Omni Planner–Renderer" height="20" align="center" /></a> architecture, it interprets text, images, video, audio, and 3D proxies or 3DGS to transform evolving interaction signals into continuous audiovisual streams. It unifies **seven diverse generation and interaction tasks** within a single model, delivering <a href="#overview-video"><img src="assets/gwm-video.svg" alt="real-time 720p video" height="20" align="center" /></a> with <a href="#overview-video"><img src="assets/gwm-audio.svg" alt="synchronized audio" height="20" align="center" /></a>.

<a href="#tasks">
  <picture>
    <source media="(max-width: 700px)" srcset="assets/gwm-highlights-mobile.svg">
    <img src="assets/gwm-highlights.svg" width="100%" alt="Seven tasks: T2VA, TI2VA, live editing, reference-guided generation and editing, conversational avatars, spatial video rendering and proxy video rendering. Agent-Driven: Omni Planner with intent, state and memory. Unified: one Omni Renderer for all seven tasks. 4-Step Causal: real-time chunk-wise streaming. Joint Audio-Video: synchronized 720p video and stereo audio." />
  </picture>
</a>

<p align="center">
  <a href="assets/teaser_gwm.pdf" title="Open the full-resolution teaser (PDF)">
    <img src="assets/teaser_gwm.jpg" width="100%" alt="GWM-Elysium-v1 teaser showing live video edits, conversational avatars, spatial exploration, proxy rendering and reference-guided generation. Open the full-resolution PDF." />
  </a>
</p>

<a id="overview-video"></a>

https://github.com/user-attachments/assets/fca3a170-6c67-404e-84af-87ab0804f604

⛵ **GWM-Elysium-v1** generates video and stereo audio as you interact with a scene. Start with a paper boat on a dark desk. A second later, **switch on the lamp**. Then **move the camera closer**. Each instruction changes what happens next while the frames you have already seen stay in place.

🚀 **The four-step inference code is available.** Try the [paper boat example on CPU](#quick-start), [edit a live camera feed](#live-demo), or [render a talking portrait](docs/avatar.md).

📦 Video generation requires the [base model and adapter](#models).

<p align="center">
  <a href="https://opengwm.github.io/GWM-Elysium-v1/#demos"><strong>Explore 60+ demos ↗</strong></a>
  &nbsp; · &nbsp; <a href="#tasks">Tasks</a>
  &nbsp; · &nbsp; <a href="#quick-start">Quick start</a>
  &nbsp; · &nbsp; <a href="#reference">Documentation</a>
</p>

<a id="news"></a>

## 🔥 News

- `2026/12/28` 🚀 Follow the [GWM-Elysium-v1 checkpoint release](https://huggingface.co/OpenGWM/GWM-Elysium-v1) on Hugging Face. Version 0.2.2 updates the [Standalone Conditioning Planner](docs/rewriter.md) and fixes reference selection, timed edits and file replay.
- `2026/12/27` Released the **inference and conditioning planner code** for GWM-Elysium-v1, including the browser demo, timed edits, conversational avatars, and benchmark replay.
- `2026/12/12` Introduced GWM-Elysium-v1 and the [interactive demo gallery](https://opengwm.github.io/GWM-Elysium-v1/#demos).

<a id="architecture"></a>
<a id="highlights"></a>

## ✨ Architecture

![The Omni Planner builds the Stateful Multimodal Reference Sequence for the Omni Streaming Renderer.](assets/architecture.svg)

- **Omni Planner** interprets each request, tracks the scene across turns and updates the conditions affected by an edit.
- **Stateful Multimodal Reference Sequence** $\mathcal{R}_t=(P_t,I_t,F_t,V_t,S_t)$ links the structured conditioning specification $P_t$ to the active reference pictures $I_t$, first frame $F_t$, source video $V_t$ and structural control $S_t$. A task uses only the conditions it needs.
- **Omni Streaming Renderer** jointly denoises video and stereo audio in four steps per chunk. Each chunk spans 17 video frames at 24 fps and the corresponding interval of 32 kHz audio.

For a single request, the [Standalone Conditioning Planner](docs/rewriter.md) produces $P_t$ in `model_prompt`. The remaining conditions come from the media you supply. In a conversation, the [avatar session](docs/avatar.md#handle-interruptions) also tracks which part of a response the visitor actually heard.

<details>
<summary>Four-stage training pipeline</summary>

![Four training stages leading to the four-step streaming renderer.](assets/training_pipeline.svg)

This repository contains inference and conditioning planner code. The diagram shows how the model was trained.

</details>

<a id="tasks"></a>

## 🎨 Tasks

The paper describes seven tasks. The examples below show which inputs to supply and where to run each one. AV stands for audiovisual.

| Task | Visual inputs | How to run |
| --- | --- | --- |
| Text-to-AV | None | [`generate --task text_to_av`](#run-a-sample) |
| Image-and-text-to-AV | First frame | `generate --task image_and_text_to_av --picture start.jpg` |
| Live video editing | Camera or source video | [`live`](#live-demo) or [`live --mode quality`](docs/quality.md) |
| Reference-guided generation and editing | 1–9 pictures, plus a source video for editing | [`reference_guided_generation` and `reference_guided_editing`](docs/rewriter.md#choose-a-task) |
| Conversational avatars | Identity portrait or first frame | [`avatar`](docs/avatar.md) |
| Spatial video rendering | A viewpoint-dependent scene and optional identity reference | Requires an external 3D Gaussian splatting front end, which is outside this release. |
| Proxy video rendering | Control video and optional first frame | `generate --task proxy_video_rendering --video proxy.mp4` |

The [six planning paths](docs/rewriter.md#choose-a-task) separate reference-guided generation and editing according to whether a source video is supplied. Five tasks use multimodal large language model (MLLM) planning and a deterministic verifier. Live video editing without reference pictures takes a local fast path. The live editor and benchmark tools share the same planner and verification rules. [Conversational avatars](docs/avatar.md) use a dedicated dialogue and action planner.

<a id="models"></a>

## 📦 Model Releases

| Component | Size | Availability |
| --- | ---: | --- |
| MiniMax-H3 Ref2VA | 144 GB | [Base model on Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA) |
| GWM-Elysium-v1 four-step LoRA | 16.6 GB | [Checkpoint files on Hugging Face](https://huggingface.co/OpenGWM/GWM-Elysium-v1/tree/main) · [Configuration files](checkpoints/GWM-Elysium-v1) |

All local inference examples use this combination. The optional [Turbo avatar service](docs/avatar.md#use-a-turbo-service) uses a separate deployment. The technical report will be linked here when available.

<a id="quick-start"></a>

## 🚀 Quick Start

### Install

Use Python 3.11 or newer. The following commands install the standalone conditioning planner and timeline tools without downloading any models.

```bash
git clone https://github.com/OpenGWM/GWM-Elysium.git
cd GWM-Elysium
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### Try the paper boat example on CPU

```bash
gwm-elysium timeline examples/harness/studio.jsonl
```

The [six-second scene](examples/harness/studio.jsonl) starts with the lamp off. The timeline shows when each instruction can first affect the generated video. With causal alignment, an edit takes effect at the first chunk boundary at or after its release.

| Instruction | Requested time | First eligible frame |
| --- | ---: | ---: |
| Switch on the desk lamp | 1.0 s | 34 (1.417 s) |
| Move closer to the boat | 3.5 s | 85 (3.542 s) |

This command prints a plan and needs no GPU, weights or API key. You can also [verify a saved JSON plan](docs/prompts.md#try-it-offline) or [simulate an interrupted conversation](docs/harness.md#try-it-on-cpu).

### GPU requirements

- **Offline inference** runs on Linux with an NVIDIA GPU. Our 832 × 480 reference batch used about 97 GiB of allocated memory on a single H200.
- **Live editing** supports [1, 4, 8 and 16 GPU layouts](docs/live.md#choose-a-deployment-profile). Start with one H200 for a preview or eight H200s for higher throughput. A 24 fps playback clock does not guarantee 24 fps generation.
- **Camera access** requires a browser on localhost or HTTPS. You can also [use a local MP4](docs/live.md#start-the-interface).

For the reference environment, install the CUDA 12.8 wheels in the same virtual environment. See [reproduction notes](docs/reproduction.md#validation-scope) for tested versions and optional acceleration.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Prepare the weights

Download the Ref2VA partition and its license. If you already have the base model, set `GWM_MODEL_ROOT` to the directory containing `model_index.json`.

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "Ref2VA/*" LICENSE --local-dir weights/MiniMax-H3
export GWM_MODEL_ROOT="$PWD/weights/MiniMax-H3/Ref2VA"
export CKPT="$PWD/checkpoints/GWM-Elysium-v1"
```

Check the [GWM-Elysium-v1 file list](https://huggingface.co/OpenGWM/GWM-Elysium-v1/tree/main) for `lora_diffusion_pytorch_model.safetensors`. If only the model card and license files are visible, the adapter is not available for download yet. The [CPU example](#quick-start) works without it.

Once the file is available, download it alongside the two JSON files in `$CKPT`.

```bash
hf download OpenGWM/GWM-Elysium-v1 lora_diffusion_pytorch_model.safetensors --local-dir "$CKPT"
```

If you already have the complete adapter directory, point `CKPT` there. Verify the [adapter checksum](docs/reproduction.md#files) and check both model directories before rendering.

```bash
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
```

<a id="live-demo"></a>

## 🎮 Run the Streaming Demo

Launch the server from the repository root. The default planner runs locally.

```bash
gwm-elysium live --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
```

Open [localhost:8000](http://localhost:8000). For a remote server, [forward the port over SSH](docs/live.md#start-the-interface).

1. Select **打开摄像头** to start the camera.
2. Enter *Change the background to a rainy street with reflected neon lights.* Select **生效** to apply the edit.
3. Try a second instruction while the video is playing. Select **结束** to stop and **下载 MP4** to save the recording.

To edit a complete file, use the same engine in [quality mode](docs/quality.md). The renderer preserves the input frame count and generates new audio. Use a 24 fps source to preserve the original duration.

```bash
gwm-elysium live --mode quality --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --input ride.mp4 --output outputs/ride.mp4 \
  --instruction "Change the cyclist's jacket to green."
```

<a id="run-a-sample"></a>

## 🎥 Run a Sample

Generate a clip with synchronized sound from the [included request](examples/t2va.jsonl). This example uses a fixed seed and does not call a prompt service.

```bash
mkdir -p outputs
cp examples/t2va.jsonl outputs/requests.jsonl
gwm-elysium sample --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --requests outputs/requests.jsonl --request-canvas --seed 42 \
  --fast --encode-batch 2 --sgf-condition-cache
```

The [reference output](docs/reproduction.md#expected-output) has 153 frames at 832 × 480 and 32 kHz stereo audio. Look for `outputs/00_t2va.mp4` and its receipt, `outputs/00_t2va.mp4.json`.

### Timed prompts

Render the paper boat scene with two instructions on the same timeline. Replace `--checkpoint "$CKPT"` with `--dry-run` to inspect the request on CPU.

```bash
gwm-elysium generate --task text_to_av --checkpoint "$CKPT" \
  --prompt "A folded paper boat sits beside an unlit brass desk lamp on a walnut desk." \
  --event 1000 "The lamp clicks on. Warm light falls on the paper boat." \
  --event 3500 "Move in slowly toward the illuminated boat." \
  --duration-ms 6000 --width 832 --height 480 --output outputs/boat.mp4
```

By default `generate` passes the text directly to the renderer. To plan the initial instruction $P^0$, [configure Gemini 3.8 Flash](docs/rewriter.md#configure-gemini) and add `--pe gemini`. With `--event-pe rewrite`, the planner prepares each event instruction $P^e$ using the opening, previously released instructions and the current edit. The renderer encodes each event separately as a suffix to the opening.

<a id="reference"></a>

## ⚙️ Configuration and Reference

| Guide | What it covers |
| --- | --- |
| [Reproducing a sample](docs/reproduction.md) | Weight layout, checksums, frame counts and reference settings |
| [Live editing](docs/live.md) | Hardware profiles, camera input, the HTTP API and latency measurement |
| [File editing](docs/quality.md) | Ordered references, MP4 export and exact prompt replay |
| [Standalone Conditioning Planner](docs/rewriter.md) | MLLM planning, local fast path, verification and repair |
| [Timed edits](docs/prompts.md#compare-event-rewrites) | Compare raw and planned event instructions while holding the opening fixed |
| [Conversational avatars](docs/avatar.md) | Scripted speech, listening, dialogue and interrupted turns |
| [Interaction harness](docs/harness.md) | StreamEval inputs, event timing and JSONL replay |

<details>
<summary>Run the CPU test suite</summary>

After installing the inference dependencies, run the following from the repository root. The tests require no model downloads, camera or API credentials.

```bash
python -m pip install -e '.[test]'
OMP_NUM_THREADS=1 python -m pytest -q
```

</details>

<a id="team"></a>

## 👥 Team

**SII-GWM Team** — *General World Model Research Team, Shanghai Innovation Institute (SII)*

- **Core Contributors**: Dianyi Wang<sup>†</sup>, Leheyi De, Shu Yao, Wenhan Wang, Wenhao Fan, Xiangzhao Hao, Xiaotian Yang, Zhiyue Zhao, Zhongyao Wang, Zongbao Zhang
- **Contributors**: Bo Peng, Chaofan Ma, Ji Zhao, Junshu Pan, Qian Yu, Xianghao Yu, Gengxiong Zhuang, Xuehai Bai, Yan Hu, Yuanyang Yin, Yuhan Zhang, Ziyang Chu, Zongyang Qiu
- **Advisors**: Huipeng Deng, Bin Fu, Qiaosheng Zhang, Kaipeng Zhang, Tong Wu<sup>†&#42;</sup>, Yu Qiao<sup>&#42;</sup>

<em><sup>†</sup> Project Leads &nbsp;&nbsp;&middot;&nbsp;&nbsp; <sup>&#42;</sup> Corresponding Authors</em><br/>
<em>Core Contributors and Contributors are sorted alphabetically by first name, excluding advisors.</em>

## 🤝 Acknowledgements

GWM-Elysium-v1 builds on [MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun). The interaction harness supports [StreamEval](https://github.com/StreamEval/StreamEval) inputs.

## 📜 License

The project code is released under the [Apache License 2.0](LICENSE). MiniMax H3 and its model derivatives are subject to the [MiniMax H3 Community License Agreement](LICENSE-MiniMax-H3). Review the [NOTICE](NOTICE) and the [model terms](docs/reproduction.md#model-terms) before use or distribution.
