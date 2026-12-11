<div align="center">

<p>
  <img src="assets/gwm-elysium-v1-title.png" alt="GWM-Elysium-v1" width="100%"/>
</p>

<p>
  <strong>GWM-Elysium-v1: An Agent-Driven Real-Time Streaming Interactive World Model</strong>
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
  <code>T2VA</code> &middot;
  <code>TI2VA</code> &middot;
  <code>Live Edit</code> &middot;
  <code>Reference Gen &amp; Edit</code> &middot;
  <code>Conversational Avatar</code> &middot;
  <code>Spatial Video Rendering</code> &middot;
  <code>Proxy Video Rendering</code>
</p>

</div>

<a id="overview-video"></a>

https://github.com/user-attachments/assets/fca3a170-6c67-404e-84af-87ab0804f604

<p align="center">
  <strong><a href="https://opengwm.github.io/GWM-Elysium-v1/#demos">Explore 60+ Demos on Project Page &rarr;</a></strong>
</p>

---

## News

- **[2026]** Released the **[GWM-Elysium-v1 Project Page](https://opengwm.github.io/GWM-Elysium-v1/)** with 60+ streaming audio-visual demos across 7 unified interactive tasks.
- **[Upcoming]** Code, model checkpoints, and technical report will be available on **December 20** — stay tuned!

---

## Overview

**GWM-Elysium-v1** is an agent-driven general world model for real-time streaming generation and next-generation interactive media. Built on a unified **Omni Planner–Renderer** architecture, it interprets text, images, video, audio, and 3D proxies / 3DGS to transform evolving interaction signals into continuous audiovisual streams.

- **Agent-Driven**: Understands multimodal user inputs, tracks intent, world state, and interaction memory, and compiles composable conditions on the fly.
- **Unified**: A single shared generative DiT unifies **7 diverse generation and interaction tasks** through one composable Multimodal Reference Sequence.
- **4-Step Causal Streaming**: Real-time chunk-wise causal generation (17-frame / ~0.71 s chunks with KV prefix caching) distilled via Projected DMD for low-latency interaction.
- **Joint Audio-Video**: Native synchronized 720p video and stereo audio generation on a shared 3D RoPE clock.

---

## Architecture

GWM-Elysium-v1 connects an **Omni Planner** with a shared **Omni Streaming Renderer** via a composable **Multimodal Reference Sequence** (structured text, reference images, first frames, reference RGB video, pose, depth, semantic maps, and proxies). Real-time user feedback (speech, motion, controls) closes the loop for continuous planning, rendering, and interaction.

<p align="center">
  <img src="assets/architecture.svg" alt="GWM-Elysium-v1 Real-Time Streaming Inference Architecture" width="100%"/>
</p>

### Four-Stage Progressive Training Pipeline

<p align="center">
  <img src="assets/training_pipeline.svg" alt="Four-Stage Progressive Training Pipeline" width="100%"/>
</p>

---

## Team

**SII-GWM Team** — *General World Model Research Team, Shanghai Innovation Institute (SII)*

- **Core Contributors**: Dianyi Wang<sup>†</sup>, Leheyi De, Shu Yao, Wenhan Wang, Wenhao Fan, Xiangzhao Hao, Xiaotian Yang, Zhiyue Zhao, Zhongyao Wang, Zongbao Zhang
- **Contributors**: Bo Peng, Chaofan Ma, Ji Zhao, Junshu Pan, Qian Yu, Xianghao Yu, Xiong Geng, Xuehai Bai, Yan Hu, Yuanyang Yin, Yuhan Zhang, Ziyang Chu, Zongyang Qiu
- **Advisors**: Huipeng Deng, Bin Fu, Qiaosheng Zhang, Kaipeng Zhang, Tong Wu<sup>†&#42;</sup>, Yu Qiao<sup>&#42;</sup>

<em><sup>†</sup> Project Leads &nbsp;&nbsp;&middot;&nbsp;&nbsp; <sup>&#42;</sup> Corresponding Authors</em><br/>
<em>Core Contributors and Contributors are sorted alphabetically by first name, excluding advisors.</em>

---

## License

This project is released under the [Apache License 2.0](LICENSE).
