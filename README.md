<div align="center">

<p>
  <img src="assets/gwm-elysium-v1-title.png" alt="GWM-Elysium-v1" width="100%"/>
</p>

<p>
  <strong>GWM-Elysium-v1: An Agent-Driven Real-Time Streaming Interactive World Model</strong>
</p>

<p>
  <strong>🌍 One world model. Seven tasks. Continuous audiovisual interaction.</strong>
</p>

<p>
  <em>SII-GWM Team &middot; Shanghai Innovation Institute (SII)</em>
</p>

<p>
  <a href="https://opengwm.github.io/GWM-Elysium-v1/">
    <img src="https://img.shields.io/badge/Project%20Page-GWM--Elysium--v1-0A55BD?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"/>
  </a>
  <a href="#overview-video">
    <img src="https://img.shields.io/badge/Overview%20Video-02%3A14%20HD-087D72?style=for-the-badge&logo=youtube&logoColor=white" alt="Overview Video"/>
  </a>
  <a href="#news">
    <img src="https://img.shields.io/badge/Technical%20Report-Coming%20Soon-7564A6?style=for-the-badge&logo=arxiv&logoColor=white" alt="Technical Report"/>
  </a>
  <a href="#news">
    <img src="https://img.shields.io/badge/Model%20Weights-Coming%20Soon-D97706?style=for-the-badge&logo=huggingface&logoColor=white" alt="Model Weights"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-27272A?style=for-the-badge" alt="License"/>
  </a>
</p>

<p>
  🧠 <strong>Agent-Driven</strong> &nbsp;·&nbsp;
  🎯 <strong>7 Tasks, 1 Model</strong> &nbsp;·&nbsp;
  ⚡ <strong>4-Step Causal Streaming</strong> &nbsp;·&nbsp;
  🔊 <strong>720p Audio-Video</strong>
</p>

<p>
  <a href="#highlights">✨ Highlights</a> &nbsp;·&nbsp;
  <a href="#tasks">🎨 Capabilities</a> &nbsp;·&nbsp;
  <a href="#architecture">🧩 Architecture</a> &nbsp;·&nbsp;
  <a href="#team">👥 Team</a>
</p>

</div>

<a id="overview-video"></a>

## 🎬 See Elysium in Action

https://github.com/user-attachments/assets/fca3a170-6c67-404e-84af-87ab0804f604

<p align="center">
  <strong><a href="https://opengwm.github.io/GWM-Elysium-v1/#demos">🎮 Explore 60+ Demos on the Project Page &rarr;</a></strong>
</p>

---

<a id="news"></a>

## 📣 News

- 🌐 **[2026]** Released the **[GWM-Elysium-v1 Project Page](https://opengwm.github.io/GWM-Elysium-v1/)** with 60+ streaming audio-visual demos across 7 unified interactive tasks.
- 🚀 **[Upcoming]** Code, model checkpoints, and technical report will be available on **December 20** — stay tuned!

---

<a id="highlights"></a>

## ✨ Highlights

**GWM-Elysium-v1** is an **agent-driven general world model** for real-time streaming generation and next-generation interactive media. It turns evolving text, image, video, audio, and 3D proxy / 3DGS inputs into **continuous audiovisual streams** through a unified **Omni Planner–Renderer** architecture.

Change an outfit, turn an office into a voxel world, interact with a conversational avatar, or explore a scene through a headset — **one model brings these experiences together.**

- 🧠 **An agent that plans the world**: Understands multimodal user inputs, tracks intent, world state, and interaction memory, and compiles composable conditions on the fly.
- 🎯 **Seven tasks, one model**: A single shared generative DiT unifies **7 diverse generation and interaction tasks** through one composable Multimodal Reference Sequence.
- ⚡ **Four steps, continuous interaction**: Real-time chunk-wise causal generation (17-frame / ~0.71 s chunks with KV prefix caching) distilled via Projected DMD for low-latency interaction.
- 🔊 **See and hear the world together**: Native synchronized 720p video and stereo audio generation on a shared 3D RoPE clock.

---

<a id="tasks"></a>

## 🎨 One Model, Seven Capabilities

| | Capability | What you can do |
|:--:|:---|:---|
| ✍️ | **Text-to-Audiovisual Generation** | Describe a scene and generate video with audio. |
| 🖼️ | **Image-and-Text-to-Audiovisual Generation** | Bring an image to life with a text prompt. |
| 🎬 | **Live Video Editing** | Change clothing, subjects, backgrounds, and visual styles. |
| 🧸 | **Reference-Guided Generation & Editing** | Use reference images to guide appearance, objects, and scene content. |
| 💬 | **Conversational Avatars** | Talk with a digital companion and interact with reference objects. |
| 🥽 | **Spatial Video Rendering** | Explore interactive spaces through headset-driven viewpoints. |
| 🧱 | **Proxy Video Rendering** | Turn structured 3D proxy conditions into rendered video. |

<p align="center">
  <strong>Composable multimodal conditions → One shared renderer → Continuous audiovisual streams</strong><br/>
  <a href="https://opengwm.github.io/GWM-Elysium-v1/#demos">🌍 Discover the demos &rarr;</a>
</p>

---

<a id="architecture"></a>

## 🧩 How It Works

**Plan → Compose → Render → Interact.**

- 🧠 **Omni Planner** interprets multimodal inputs, plans interactions, and maintains intent, world state, and memory.
- 🧩 **Multimodal Reference Sequence** brings structured text, reference images, first frames, reference RGB video, pose, depth, semantic maps, and proxies into **one composable interface**.
- 🌊 **Omni Streaming Renderer** uses a shared generative DiT to turn these conditions into **continuous audiovisual streams**.
- 🔁 **Real-time feedback** — speech, motion, and controls — closes the loop for continuous planning, rendering, and interaction.

<p align="center">
  <img src="assets/architecture.svg" alt="GWM-Elysium-v1 Real-Time Streaming Inference Architecture" width="100%"/>
</p>

### 🏋️ Four-Stage Progressive Training Pipeline

<p align="center">
  <img src="assets/training_pipeline.svg" alt="Four-Stage Progressive Training Pipeline" width="100%"/>
</p>

---

<a id="team"></a>

## 👥 Team

**SII-GWM Team** — *General World Model Research Team, Shanghai Innovation Institute (SII)*

- **Core Contributors**: Dianyi Wang<sup>†</sup>, Leheyi De, Shu Yao, Wenhan Wang, Wenhao Fan, Xiangzhao Hao, Xiaotian Yang, Zhiyue Zhao, Zhongyao Wang, Zongbao Zhang
- **Contributors**: Bo Peng, Chaofan Ma, Ji Zhao, Junshu Pan, Qian Yu, Xianghao Yu, Gengxiong Zhuang, Xuehai Bai, Yan Hu, Yuanyang Yin, Yuhan Zhang, Ziyang Chu, Zongyang Qiu
- **Advisors**: Huipeng Deng, Bin Fu, Qiaosheng Zhang, Kaipeng Zhang, Tong Wu<sup>†&#42;</sup>, Yu Qiao<sup>&#42;</sup>

<em><sup>†</sup> Project Leads &nbsp;&nbsp;&middot;&nbsp;&nbsp; <sup>&#42;</sup> Corresponding Authors</em><br/>
<em>Core Contributors and Contributors are sorted alphabetically by first name, excluding advisors.</em>

---

## 📜 License

This project is released under the [Apache License 2.0](LICENSE).
