<div align="center">

<a href="https://iganramdani.github.io/Jumpvex/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_banner_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero_banner_light.svg" />
    <img alt="Jumpvex — Offline AI Freestyle Jump Rope Counter &amp; Video VAR Studio for Android" src="docs/assets/hero_banner_dark.svg" width="100%" />
  </picture>
</a>

<br/>

[![Latest Release](https://img.shields.io/github/v/release/iganramdani/Jumpvex?style=flat-square&color=2EE59D&labelColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases/latest)
[![GitHub Downloads](https://img.shields.io/github/downloads/iganramdani/Jumpvex/total?style=flat-square&color=38BDF8&labelColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases)
[![Android ABI](https://img.shields.io/badge/Android-arm64--v8a%20(16%20KB)-2EE59D?style=flat-square&logo=android&logoColor=0D1321&labelColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases/latest)
[![Rust SSoT](https://img.shields.io/badge/Rust_Core-26_JNI_%2F_23_PyO3-DEA584?style=flat-square&logo=rust&logoColor=0D1321&labelColor=0D1321)](docs/ARCHITECTURE.md)
[![Interactive Diagram](https://img.shields.io/badge/Architecture-Interactive_Diagram-38BDF8?style=flat-square&labelColor=0D1321)](https://gitdiagram.com/iganramdani/jumpvex)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-2EE59D?style=flat-square&labelColor=0D1321)](LICENSE)

<h1>Jumpvex — Offline AI Freestyle Jump Rope Counter &amp; VAR Studio</h1>

<p>
  <strong>Jumpvex</strong> is a 100% offline AI freestyle jump rope counter and slow-motion VAR studio for Android — counting jumps, combos, and freestyle tricks using only your phone's camera and microphone (no smartwatch, smart handles, or cloud subscription required).
  Powered by on-device MediaPipe pose estimation, ONNX Runtime, 200 Hz audio DSP, and a shared 16 KB-aligned Rust core (<code>26 JNI / 23 PyO3</code> bindings), <strong>v9.0.0</strong> achieves <strong>94.57% Strict Accuracy with 0 false positives</strong> on a 26-video hold-out benchmark while running smoothly on a budget Xiaomi Redmi Note 9 (Helio G85).
  Prop your phone 2 meters away, raise one hand to start hands-free, or scrub any recorded freestyle clip frame-by-frame in the built-in Slow-Mo VAR Studio.
</p>

<br/>

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/iganramdani/Jumpvex/releases/latest">
        <strong>Download Latest APK (GitHub Releases)</strong>
      </a><br/>
      <sub>Android 7.0+ (<code>arm64-v8a</code>, 16 KB aligned) • 100% Offline • Free GPLv3</sub>
    </td>
    <td align="center">
      <a href="https://iganramdani.github.io/Jumpvex/">
        <strong>Try Live Telemetry Lab in Browser</strong>
      </a><br/>
      <sub>Interactive Neural VAR Oscilloscope &amp; Session Inspector (No Install)</sub>
    </td>
  </tr>
</table>

<br/>

[Live Preview](#-app-preview) •
[Comparison](#-how-jumpvex-compares) •
[60-Second Quick Start](#-quick-start-60-seconds) •
[Architecture &amp; Benchmarks](docs/ARCHITECTURE.md) •
[Download APK](#-download-latest-apk)

</div>

---

## App Preview

Crafted with a high-contrast **Deep Midnight (`#0D1321`) + Ice Mint (`#2EE59D`)** interface for 2–3 meter glanceability, ergonomic `>= 48.dp` touch targets, and a clean 3-tab workflow (*Workout • Video • History*):

<div align="center">
<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/assets/ui_live_ring_hud.jpg" width="240" alt="Jumpvex 1-Tap Live Cockpit HUD"/><br/>
      <b>Live Workout Cockpit</b><br/>
      <sub>Hands-free Hand-Raise &amp; Double-Clap start, real-time SPM/tricks, audio pacemaker &amp; freestyle workout modes</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/ui_video_studio.jpg" width="240" alt="Jumpvex Sticky Neural VAR Studio"/><br/>
      <b>Slow-Mo Neural VAR Studio</b><br/>
      <sub>Pinned <code>0.2x</code> playback, frame-by-frame VAR probability, Mini-VAR wrist verification &amp; Media3 HUD export</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/ui_history_stats.jpg" width="240" alt="Jumpvex History &amp; Consistency Heatmap"/><br/>
      <b>History &amp; Skill Progress</b><br/>
      <sub>12-week consistency heatmap, Personal Records, cable wear tracking &amp; 1-tap CSV telemetry backup</sub>
    </td>
  </tr>
</table>
</div>

---

## How Jumpvex Compares

| Capability | **Jumpvex v9.0.0 (100% Phone-Only)** | Cloud AI Apps | Watch / Smart Rope Apps |
| :--- | :---: | :---: | :---: |
| **Hardware Required** | **Any Android Phone (`arm64-v8a`)** | Phone Camera | $119+ Smart Handles / Watch |
| **100% Offline & Private** | **Zero Uploads, Zero Account** | Cloud Video Processing | Account / Cloud Sync |
| **Verified Hold-Out Accuracy** | **94.57% StrictAcc, 0 FP (26-Video Hold-Out)** | Unverified | Wrist-only IMU |
| **Training-Serving Parity** | **Shared Rust SSoT (`26 JNI / 23 PyO3`)** | Proprietary Cloud | Closed Firmware |
| **Muted / Loud Music Resilience** | **24-ch JVF8 Vision + 200 Hz HPSS + Mini-VAR** | Cloud-only | Accelerometer noise |
| **Slow-Mo VAR & Browser Lab** | **[Interactive Web Lab](https://iganramdani.github.io/Jumpvex/)** | None | None |
| **Price & License** | **100% Free & Open-Source (GPLv3)** | Subscription | Paid Hardware / App |

---

## Proven on Budget Hardware

Jumpvex is engineered and benchmarked daily on a **Xiaomi Redmi Note 9 (MediaTek Helio G85, Android 12, 4 GB RAM, `arm64-v8a`)**:

- **Live Causal Mode (`live_causal_v22.jvxmodel`, `95.3 KB`):** `0.02–0.17 ms` model inference per frame, `13–32 MB` heap usage, and `0` dropped frames during live freestyle sessions.
- **Pro Precision VAR Studio (`24-ch JVF8` + `studio_ensemble_v20.onnx` + Mini-VAR):** **`94.57%` Strict Accuracy with `0` false positives** on the 26-video Hold-Out benchmark (`0.9638` OOF-185 AUROC MobileNetV3-Small wrist-handle verification, `82.27%` OOF-170 StrictAcc) and exact **`105/105`** ground-truth parity on golden regression clips.
- **Shared Rust Core (`libjumpvex_core.so`):** 16 KB page-aligned `arm64-v8a` native binary unifying DSP, 24-channel kinematic extraction, and offline Viterbi temporal decoding across Android (`26` JNI bindings) and Python training (`23` PyO3 bindings).
- **Zero-Install Web Demo:** Inspect live session telemetry and neural VAR waveforms right now in the **[Web Telemetry Lab](https://iganramdani.github.io/Jumpvex/)**.

---

## Quick Start (60 Seconds)

1. **Install** the latest signed `arm64-v8a` APK from **[GitHub Releases](https://github.com/iganramdani/Jumpvex/releases/latest)**.
2. **Prop your phone** 2–3 meters away so your full body (head to shoes) fits inside the frame.
3. **Start hands-free:** Raise **one hand** for `1.2 seconds` (or use **Double-Clap** in Settings) to begin without touching the screen.
4. **Analyze or Export:** Review any freestyle clip in **Video Studio** with `0.2x` slow-mo VAR scrubbing, or export a live-counter HUD video.

---

## Deep Technical Architecture & Training

All deep-dive engineering documentation — including the **Pure Freestyle v9.0.0 Dual-Tier Engine (`24-ch JVF8` + `ONNX` + `Mini-VAR`)**, **16 KB-Aligned Rust SSoT Core (`26 JNI / 23 PyO3`)**, **200 Hz STFT/HPSS Audio DSP**, **Hold-Out & OOF Benchmark Tables**, **PyTorch Training Pipeline**, and **Build-from-Source Instructions** — lives in dedicated docs:

- **[Interactive Architecture Diagram (GitDiagram)](https://gitdiagram.com/iganramdani/jumpvex)** — Clickable map of Capture & Analysis, Rust SSoT Decoding Core, Session State, and VAR Studio
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Full v9.0.0 Pure Freestyle architecture, Rust SSoT pipeline diagram, benchmarks & build commands
- **[`app/README.md`](app/README.md)** — Android Kotlin / Jetpack Compose / Rust JNI / Media3 module guide
- **[`training/README.md`](training/README.md)** — Reproducible PyTorch training, Mini-VAR calibration & golden-vector parity pipeline
- **[`docs/designs/SITEMAP.md`](docs/designs/SITEMAP.md)** — Formal Engineering & Governance Design Documents

---

## Download Latest APK

Official Android builds are distributed **exclusively via GitHub Releases** with permanent deterministic signing (`jumpvex-oss.jks`) and `SHA256SUMS.txt` verification:

- **[Download Latest Release APK (GitHub Releases)](https://github.com/iganramdani/Jumpvex/releases/latest)**
- **[Try Live Telemetry Lab in Browser (No Install)](https://iganramdani.github.io/Jumpvex/)**
- **[Report a Bug](https://github.com/iganramdani/Jumpvex/issues/new?template=bug_report.yml)** • **[Contributing](CONTRIBUTING.md)** • **[Security & Signing](SECURITY.md)**

---

## License & Credits

**Jumpvex** is Free and Open-Source Software licensed under the **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**.
Copyright © 2026 **Igan Ramdani** ([`@iganramdani`](https://github.com/iganramdani)). Full open-source attributions are maintained in [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE).
