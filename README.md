<div align="center">

<img src="assets/gwm-elysium-v1-title.png" width="100%" alt="GWM-Elysium-v1" />

# GWM-Elysium-v1: An Agent-Driven Real-Time Streaming Interactive World Model

**SII-GWM Team** · Shanghai Innovation Institute

[![Project Page](https://img.shields.io/badge/Project_Page-0A55BD?logo=googlechrome&logoColor=white)](https://opengwm.github.io/GWM-Elysium-v1/)
[![Demos](https://img.shields.io/badge/60%2B_Demos-087D72?logo=youtube&logoColor=white)](https://opengwm.github.io/GWM-Elysium-v1/#demos)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-GWM--Elysium--v1-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/OpenGWM/GWM-Elysium-v1)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/Code-Apache_2.0-35465C)](LICENSE)

</div>

**GWM-Elysium-v1** generates video and stereo audio as you interact with a scene. Start with a paper boat on a dark desk. A second later, switch on the lamp. Then move the camera closer. Each instruction changes what happens next while the frames you have already seen stay in place.

🚀 **The four-step inference code is available.** Try the [paper boat example on CPU](#quick-start), [edit a live camera feed](#live-demo), or [render a talking portrait](docs/avatar.md). Video generation requires the [base model and adapter](#models).

<a id="overview-video"></a>

https://github.com/user-attachments/assets/fca3a170-6c67-404e-84af-87ab0804f604

<p align="center">
  <a href="https://opengwm.github.io/GWM-Elysium-v1/#demos"><strong>Explore 60+ demos ↗</strong></a>
  &nbsp; · &nbsp; <a href="#tasks">Tasks</a>
  &nbsp; · &nbsp; <a href="#quick-start">Quick start</a>
  &nbsp; · &nbsp; <a href="#reference">Documentation</a>
</p>

<a id="news"></a>

## 🔥 News

- `2026/12/28` 🚀 We're releasing the [**GWM-Elysium-v1 model checkpoints**](https://huggingface.co/OpenGWM/GWM-Elysium-v1) on Hugging Face. [Try it!](#quick-start)
- `2026/12/27` Released the **inference and prompt rewriting code** for GWM-Elysium-v1, including the browser demo, timed edits, conversational avatars, and benchmark replay.
- `2026/12/12` Introduced GWM-Elysium-v1 and the [interactive demo gallery](https://opengwm.github.io/GWM-Elysium-v1/#demos).

<a id="architecture"></a>
<a id="highlights"></a>

## ✨ Architecture

![The Omni Planner organizes incoming conditions for the shared audiovisual renderer.](assets/architecture.svg)

- **Omni Planner** keeps track of the scene and the user's instructions. For a timed edit, it uses the opening and the instructions released so far.
- **Multimodal Reference Sequence** gives each input a role. A first frame fixes the opening composition, a reference picture guides appearance, and a source video carries the performance.
- **Omni Streaming Renderer** generates 17 frames at a time with four denoising steps per chunk. Video and 32 kHz stereo audio share a clock. Each chunk covers about 0.71 seconds of playback at 24 fps.

<details>
<summary>Four-stage training pipeline</summary>

![Four training stages leading to the four-step streaming renderer.](assets/training_pipeline.svg)

This repository contains inference and prompt rewriting code. The diagram shows how the model was trained.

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

The [prompt rewriter](docs/rewriter.md#choose-a-task) distinguishes reference-guided generation from editing by the presence of a source video. A source edit without reference pictures uses a local template. Live editing and benchmark preparation share one compiler. [Conversational avatars](docs/avatar.md) use a separate dialogue and action planner.

<a id="models"></a>

## 📦 Model Releases

| Component | Size | Availability |
| --- | ---: | --- |
| MiniMax-H3 Ref2VA | 144 GB | [Base model on Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA) |
| GWM-Elysium-v1 four-step LoRA | 16.6 GB | [Checkpoint on Hugging Face](https://huggingface.co/OpenGWM/GWM-Elysium-v1) · [Configuration files](checkpoints/GWM-Elysium-v1) |

All local inference examples use this combination. The optional [Turbo avatar service](docs/avatar.md#use-a-turbo-service) uses a separate deployment. The technical report will be linked here when available.

<a id="quick-start"></a>

## 🚀 Quick Start

### Install

Use Python 3.11 or newer. The following commands install the prompt rewriter and timeline tools without downloading any models.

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

This command prints a plan and needs no GPU, weights or API key. You can also [compile a saved model response](docs/prompts.md#try-it-offline) or [simulate an interrupted conversation](docs/harness.md#try-it-on-cpu).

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

Download the [four-step LoRA adapter](https://huggingface.co/OpenGWM/GWM-Elysium-v1) and place `lora_diffusion_pytorch_model.safetensors` alongside the two JSON files in `$CKPT`. The base model alone cannot run the examples below. Check the [adapter checksum](docs/reproduction.md#files) and validate the installation before loading the model.

```bash
gwm-elysium check --model-dir "$GWM_MODEL_ROOT" --checkpoint "$CKPT"
```

<a id="live-demo"></a>

## 🎮 Run the Streaming Demo

Launch the server from the repository root. The default live prompt mode runs locally.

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

By default `generate` uses your text directly. To rewrite the opening, [configure Gemini 3.8 Flash](docs/rewriter.md#configure-gemini) and add `--pe gemini`. Add `--event-pe rewrite` to rewrite each new instruction using only the opening and previously released instructions.

<a id="reference"></a>

## ⚙️ Configuration and Reference

| Guide | What it covers |
| --- | --- |
| [Reproducing a sample](docs/reproduction.md) | Weight layout, checksums, frame counts and reference settings |
| [Live editing](docs/live.md) | Hardware profiles, camera input, the HTTP API and latency measurement |
| [File editing](docs/quality.md) | Ordered references, MP4 export and exact prompt replay |
| [Prompt rewriting](docs/rewriter.md) | Six compilation paths, local templates, Gemini and Qwen |
| [Timed edits](docs/prompts.md#compare-event-rewrites) | Compare raw and rewritten edits while holding the opening fixed |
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
