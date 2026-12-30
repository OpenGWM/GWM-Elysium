<div align="center">

<img src="assets/gwm-elysium-v1-title.png" width="100%" alt="GWM-Elysium-v1" />

<p align="center"><a id="gwm-elysium-v1-an-agent-driven-real-time-streaming-interactive-world-model"></a><strong>GWM-Elysium-v1: Towards Agent&#8209;Driven World&nbsp;Models
for&nbsp;Real&#8209;Time Omni&nbsp;Streaming&nbsp;Interaction</strong><br/><sub><strong>SII-OpenGWM&nbsp;Elysium&nbsp;Team&nbsp;· Shanghai&nbsp;Innovation&nbsp;Institute</strong></sub></p>

<p align="center">
  <a href="https://opengwm.github.io/GWM-Elysium-v1/"><img src="https://img.shields.io/badge/Project_Page-0A55BD?logo=googlechrome&amp;logoColor=white" alt="Project Page" height="19" /></a>
  <a href="https://arxiv.org/abs/2612.45408"><picture><source media="(max-width: 398px)" srcset="https://img.shields.io/badge/arXiv-B31B1B?logo=arxiv&amp;logoColor=white" /><img src="https://img.shields.io/badge/arXiv-2612.45408-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv 2612.45408" height="19" /></picture></a>
  <a href="https://opengwm.github.io/GWM-Elysium-v1/#demos"><img src="https://img.shields.io/badge/60%2B_Demos-087D72?logo=youtube&amp;logoColor=white" alt="Demos" height="19" /></a>
  <a href="https://huggingface.co/OpenGWM/GWM-Elysium-v1"><picture><source media="(max-width: 462px), (min-width: 611px) and (max-width: 767px), (min-width: 875px) and (max-width: 1140px)" srcset="https://img.shields.io/badge/Hugging%20Face-555?logo=huggingface&amp;logoColor=FFD21E" /><img src="https://img.shields.io/badge/Hugging%20Face-GWM--Elysium--v1-FFD21E?logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face" height="19" /></picture></a>
  <a href="https://modelscope.cn/models/OpenGWM/GWM-Elysium"><picture><source media="(max-width: 462px), (min-width: 611px) and (max-width: 767px), (min-width: 875px) and (max-width: 1140px)" srcset="https://img.shields.io/badge/ModelScope-624aff?logo=modelscope&amp;logoColor=white" /><img src="https://img.shields.io/badge/ModelScope-GWM--Elysium-624aff?logo=modelscope&amp;logoColor=white" alt="ModelScope" height="19" /></picture></a>
</p>

</div>

**GWM-Elysium-v1** is an agent-driven omni streaming world model for next-generation interactive media. Built on a unified <a href="#architecture"><img src="assets/gwm-planner-renderer.svg" alt="Omni Planner–Renderer" height="20" align="texttop" /></a> architecture, it interprets text, images, video, audio, and 3D proxies or 3DGS to transform evolving interaction signals into continuous audiovisual streams. It unifies <a href="#tasks" title="seven generation, editing, rendering, and interactive tasks"><img src="assets/gwm-tasks-generation.svg" alt="seven generation," height="20" align="texttop" /></a> <a href="#tasks"><img src="assets/gwm-tasks-editing.svg" alt="editing, rendering," height="20" align="texttop" /></a> <a href="#tasks"><img src="assets/gwm-tasks-interactive.svg" alt="and interactive tasks" height="20" align="texttop" /></a> in a single model, delivering <a href="#overview-video"><img src="assets/gwm-video.svg" alt="real-time 720p video" height="20" align="texttop" /></a> with <a href="#overview-video"><img src="assets/gwm-audio.svg" alt="synchronized audio" height="20" align="texttop" /></a>.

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

https://github.com/user-attachments/assets/eaa270ba-8ff3-4948-85c3-db3a6d679304

<p align="center">
  ⛵ <strong>GWM-Elysium-v1</strong> generates video and stereo audio as you interact&nbsp;with&nbsp;a&nbsp;scene.<br/>
  Start with a paper boat on a dark desk. A&nbsp;second&nbsp;later, <strong>switch&nbsp;on&nbsp;the&nbsp;lamp</strong>. Then&nbsp;<strong>move&nbsp;the&nbsp;camera&nbsp;closer</strong>.<br/>
  Each instruction changes what happens next while the frames you have already seen stay&nbsp;in&nbsp;place.
</p>

<p align="center">
  🚀 <strong>The four-step inference code&nbsp;is&nbsp;available.</strong><br/>
  Try the <a href="#quick-start">paper&nbsp;boat&nbsp;example&nbsp;on&nbsp;CPU</a>, <a href="#live-demo">edit&nbsp;a&nbsp;live&nbsp;camera&nbsp;feed</a>, or&nbsp;<a href="docs/avatar.md">render&nbsp;a&nbsp;talking&nbsp;portrait</a>.
</p>

<p align="center">
  📦 Video generation requires the <a href="#models">base&nbsp;model&nbsp;and&nbsp;adapter</a>.
</p>

<p align="center">
  <a href="https://opengwm.github.io/GWM-Elysium-v1/#demos">🎬&nbsp;<strong>Explore&nbsp;60+&nbsp;demos&nbsp;↗︎</strong></a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<a href="#tasks">🎯&nbsp;<strong>Tasks</strong></a>&nbsp;&nbsp;
  &nbsp;&nbsp;<a href="#quick-start">⚡&nbsp;<strong>Quick&nbsp;start</strong></a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<a href="#reference">📚&nbsp;<strong>Documentation</strong></a>
</p>

<a id="news"></a>

## 🔥 News

- `2026/12/30` 📦 The [**GWM-Elysium-v1 checkpoint**](https://modelscope.cn/models/OpenGWM/GWM-Elysium) is now available on ModelScope. [Download the weights](#prepare-the-weights)
- `2026/12/30` 📄 We've published our [**paper**](https://arxiv.org/abs/2612.45408) on arXiv, introducing **GWM-Elysium-v1**, an agent-driven world model for real-time audiovisual interaction.
- `2026/12/28` 🚀 We're releasing the [**GWM-Elysium-v1 model checkpoints**](https://huggingface.co/OpenGWM/GWM-Elysium-v1) on Hugging Face. [Try it!](#quick-start)
- `2026/12/27` Released the **inference and conditioning planner code** for GWM-Elysium-v1, including the browser demo, living edits, and conversational avatars.
- `2026/12/12` Introduced GWM-Elysium-v1 and the [interactive demo gallery](https://opengwm.github.io/GWM-Elysium-v1/#demos).

<a id="architecture"></a>
<a id="highlights"></a>

## ✨ Architecture

![The Omni Planner builds the Stateful Multimodal Reference Sequence for the Omni Streaming Renderer.](assets/architecture.svg)

- **Omni Planner** interprets each request, tracks the scene across turns and updates the conditions affected by an edit.
- **Stateful Multimodal Reference Sequence** $\mathcal{R}_t=(P_t,I_t,F_t,V_t,S_t)$ pairs the structured conditioning specification $P_t$ with the active reference pictures $I_t$, first frame $F_t$, source video $V_t$ and structural control $S_t$.
- **Omni Streaming Renderer** jointly denoises video and stereo audio in four steps per chunk. Live editing uses eight steps for the first chunk of each new generation. Each chunk contains 17 frames at 24 fps and matching 32 kHz audio.

For a single request, the [Standalone Conditioning Planner](docs/rewriter.md) returns $P_t$ as `model_prompt`. During a conversation, the [avatar session](docs/avatar.md#handle-interruptions) tracks how much of each response the listener heard.

<details>
<summary>Four-stage training pipeline</summary>

![Four training stages leading to the four-step streaming renderer.](assets/training_pipeline.svg)

</details>

<a id="tasks"></a>

## 🎨 Tasks

All seven tasks take a text instruction. AV stands for audiovisual.

| Task | Visual inputs | How to run |
| --- | --- | --- |
| Text-to-AV | None | [`generate --task text_to_av`](#run-a-sample) |
| Image-and-text-to-AV | First frame | `generate --task image_and_text_to_av --picture start.jpg` |
| Live video editing | Camera or source video | [`live`](#live-demo) or [`live --mode quality`](docs/quality.md) |
| Reference-guided generation and editing | 1–9 pictures, plus a source video for editing | [`reference_guided_generation` and `reference_guided_editing`](docs/rewriter.md#choose-a-task) |
| Conversational avatars | Portrait or last displayed frame | [`avatar serve`](docs/avatar.md#browser-demo) for conversation, [`avatar --portrait`](docs/avatar.md#script-a-clip) for a scripted clip. |
| Spatial video rendering | Viewpoint-dependent scene and optional identity reference | Requires an external 3D Gaussian splatting front end. |
| Proxy video rendering | Control video and optional first frame | `generate --task proxy_video_rendering --video proxy.mp4` |

Live editing and generation share [one planner](docs/rewriter.md#choose-a-task). Source-only edits use a local template. [Conversational avatars](docs/avatar.md) pair dialogue and gestures with a local scene template.

https://github.com/user-attachments/assets/08a3185a-b583-4d4c-afc1-d5269eac6a5a

<a id="models"></a>

## 📦 Model Releases

| Component | Size | Availability |
| --- | ---: | --- |
| MiniMax-H3 Ref2VA | 144 GB | [Base model on Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA) |
| GWM-Elysium-v1 four-step LoRA | 16.6 GB | [Hugging Face](https://huggingface.co/OpenGWM/GWM-Elysium-v1/tree/main) · [ModelScope](https://modelscope.cn/models/OpenGWM/GWM-Elysium/files) · [Configuration files](checkpoints/GWM-Elysium-v1) |
| TAEH3 for live editing and conversational avatars | 22.7 MB | [Original weights](https://github.com/madebyollin/taehv/tree/62f7591f59dfbb4c3c02b7a621d180a9eeaba26c/safetensors) · [Hugging Face mirror](https://huggingface.co/OzzyGT/taeh3) |

Local rendering requires Ref2VA and the four-step LoRA. The camera demo uses TAEH3 for video input and output. The [avatar web app](docs/avatar.md#browser-demo) uses it for video decoding. Offline rendering uses the native VAE. [Turbo avatars](docs/avatar.md#use-a-turbo-service) run on a separate service.

<a id="quick-start"></a>

## 🚀 Quick Start

For offline generation, start with a natural-language prompt. Both `generate` and `sample` run **prompt enhancement (PE)** and render at **1344 × 768** by default. For [timed edits](#timed-prompts), the planner enhances the opening and each new instruction in order.

### Install

Install the planner and timeline tools with Python 3.11 or newer.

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

In this [six-second scene](examples/harness/studio.jsonl), each edit takes effect at the first chunk boundary at or after its requested time.

| Instruction | Requested time | First eligible frame |
| --- | ---: | ---: |
| Switch on the desk lamp | 1.0 s | 34 (1.417 s) |
| Move closer to the boat | 3.5 s | 85 (3.542 s) |

The command prints the schedule. You can also [verify a saved plan](docs/prompts.md#try-it-offline) or [simulate an interruption](docs/harness.md#try-it-on-cpu) on CPU.

### GPU requirements

- **Offline inference** runs on Linux with an NVIDIA GPU.
- **Live editing** supports [1, 4, 8 or 16 GPUs](docs/live.md#choose-a-deployment-profile). Start with one H200 for a preview or eight for higher throughput.
- **Camera access** requires localhost or HTTPS. You can also [use an MP4](docs/live.md#start-the-interface).

Install the CUDA 12.8 wheels in the same environment. See [inference backends](docs/reproduction.md#inference-backends) for acceleration options.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Prepare the weights

Download Ref2VA and its license. Set `GWM_MODEL_ROOT` to the directory containing `model_index.json`.

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include "Ref2VA/*" LICENSE --local-dir weights/MiniMax-H3
export GWM_MODEL_ROOT="$PWD/weights/MiniMax-H3/Ref2VA"
export CKPT="$PWD/checkpoints/GWM-Elysium-v1"
```

Download the four-step LoRA adapter from either source into `$CKPT` alongside the two JSON files.

**[Hugging Face](https://huggingface.co/OpenGWM/GWM-Elysium-v1)**

```bash
hf download OpenGWM/GWM-Elysium-v1 config.json lora_diffusion_pytorch_model.safetensors --local-dir "$CKPT"
```

**[ModelScope](https://modelscope.cn/models/OpenGWM/GWM-Elysium)**

```bash
python -m pip install -U modelscope
modelscope download OpenGWM/GWM-Elysium lora_diffusion_pytorch_model.safetensors --local-dir "$CKPT"
```

Verify the [adapter checksum](docs/reproduction.md#files) and check the installation.

```bash
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
```

### Configure prompt enhancement

The planner selects a backend from `PE_MODEL`, defaulting to [Gemini 3.8 Flash](docs/rewriter.md#configure-gemini). For Gemini, enter the base URL of an OpenAI-compatible endpoint and its API key. The planner sends your instruction and any reference pictures or sampled video frames to that endpoint.

```bash
read -r -p 'PE base URL: ' PE_BASE_URL
read -rs -p 'PE API key: ' PE_API_KEY
export PE_BASE_URL PE_API_KEY
export PE_MODEL=gemini-3.8-flash
```

Render a 768p clip with synchronized sound.

```bash
gwm-elysium generate --task text_to_av --checkpoint "$CKPT" \
  --prompt "A bicycle coasts down a cobbled lane. Its bell rings twice." \
  --output outputs/bicycle.mp4
```

For local PE, follow the [Qwen4 setup](docs/rewriter.md#serve-qwen4) in a new terminal. You can also [render a batch](#run-a-sample) or [replay a saved plan](docs/rewriter.md#save-a-benchmark-input).

<a id="live-demo"></a>

## 🎮 Run the Streaming Demo

https://github.com/user-attachments/assets/305fec14-716f-45a1-973f-af7d9a99bd40

Download TAEH3 separately for the camera and avatar demos. Run these commands from the repository root.

```bash
hf download OzzyGT/taeh3 --revision 1b25d92b4791bcadf87a690543800a52b75ee1fb \
  taeh3.safetensors LICENSE --local-dir weights/TAEH3
export TAE="$PWD/weights/TAEH3/taeh3.safetensors"
echo "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13  $TAE" | sha256sum -c -
```

Video editing defaults to **1344 × 768** for both live sessions and complete files. The [227 live presets](docs/live.md#preset-prompts) include ready-to-use prompts and 56 reference images.

```bash
gwm-elysium live --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --taeh3-model "$TAE" --taeh3-encode --decode taeh3
```

Open [localhost:8000](http://localhost:8000). For a remote server, [forward the port over SSH](docs/live.md#start-the-interface). Browse 227 presets, including 50 under **换人** (character changes), or combine up to four reference images.

1. Select **打开摄像头** to start the camera.
2. Enter *Change the background to a rainy street with reflected neon lights.* Select **生效** to apply the edit.
3. Try a second instruction while the video is playing. Select **结束** to stop and **下载 MP4** to save the recording.

Use [quality mode](docs/quality.md) to edit an entire MP4 with new audio. It preserves the frame count and writes at 24 fps.

```bash
gwm-elysium live --mode quality --profile 1gpu_h200 \
  --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --input ride.mp4 --output outputs/ride.mp4 \
  --instruction "Change the cyclist's jacket to green."
```

<a id="run-a-sample"></a>

## 🎥 Run a Sample

After [configuring PE](#configure-prompt-enhancement), render the [cup example](examples/t2va.jsonl) with seed 42. The JSONL file contains the original instruction. `sample` enhances it before rendering, and `--request-canvas` uses the dimensions and frame budget in each record.

```bash
mkdir -p outputs
cp examples/t2va.jsonl outputs/requests.jsonl
gwm-elysium sample --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT" \
  --requests outputs/requests.jsonl --request-canvas --seed 42 \
  --fast --encode-batch 2 --sgf-condition-cache
```

The [expected output](docs/reproduction.md#expected-output) has 153 frames at 1344 × 768 and 32 kHz stereo audio. The video and its settings are saved as `outputs/00_t2va.mp4` and `outputs/00_t2va.mp4.json`.

### Timed prompts

Render the paper boat scene at 768p. The planner enhances the opening first, then [each edit](docs/prompts.md#compare-event-rewrites) using only instructions released so far. The second edit builds on the illuminated scene.

```bash
gwm-elysium generate --task text_to_av --checkpoint "$CKPT" \
  --prompt "A folded paper boat sits beside an unlit brass desk lamp on a walnut desk." \
  --event 1000 "The lamp clicks on. Warm light falls on the paper boat." \
  --event 3500 "Move in slowly toward the illuminated boat." \
  --duration-ms 6000 --output outputs/boat.mp4
```

Replace `--checkpoint "$CKPT"` with `--dry-run` to inspect the schedule on CPU without calling PE. For a comparison, `--event-pe raw` keeps the later instructions verbatim and `--pe off` skips PE for the entire request.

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

Run from the repository root after installing the inference dependencies.

```bash
python -m pip install -e '.[test]'
OMP_NUM_THREADS=1 python -m pytest -q
```

</details>

<a id="team"></a>

## 👥 Team

**SII-OpenGWM Elysium Team** — *General World Model Research Team, Shanghai Innovation Institute (SII)*

- **Core Contributors**: Dianyi Wang<sup>†</sup>, Leheyi De, Shu Yao, Wenhan Wang, Wenhao Fan, Xiangzhao Hao, Xiaotian Yang, Zhiyue Zhao, Zhongyao Wang, Zongbao Zhang
- **Contributors**: Bo Peng, Chaofan Ma, Gengxiong Zhuang, Ji Zhao, Junshu Pan, Qian Yu, Xianghao Yu, Xuehai Bai, Yan Hu, Yuanyang Yin, Yuhan Zhang, Ziyang Chu, Zongyang Qiu
- **Advisors**: Huipeng Deng, Bin Fu, Qiaosheng Zhang, Kaipeng Zhang, Tong Wu<sup>†&#42;</sup>, Yu Qiao<sup>&#42;</sup>

<em><sup>†</sup> Project Leads &nbsp;&nbsp;&middot;&nbsp;&nbsp; <sup>&#42;</sup> Corresponding Authors</em><br/>
<em>Core Contributors and Contributors are sorted alphabetically by first name, excluding advisors.</em>

## 🤝 Acknowledgements

We thank the [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3) and [Qwen](https://github.com/QwenLM) teams for sharing their models and research, and the [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) team for the open-source framework we use in GWM-Elysium-v1.

Our interaction harness accepts inputs in the [StreamEval](https://github.com/StreamEval/StreamEval) format.

## 📜 License

The project code is released under the [Apache License 2.0](LICENSE). MiniMax H3 and its model derivatives are subject to the [MiniMax H3 Community License Agreement](LICENSE-MiniMax-H3). Review the [NOTICE](NOTICE) and the [model terms](docs/reproduction.md#model-terms) before use or distribution.
