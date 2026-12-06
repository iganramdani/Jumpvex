<div align="center">

<a href="https://iganramdani.github.io/Jumpvex/?sample=ijru30s">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_banner_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero_banner_light.svg" />
    <img alt="Jumpvex — Offline AI Jump Rope Counter &amp; Video VAR Studio for Android" src="docs/assets/hero_banner_dark.svg" width="100%" />
  </picture>
</a>

<br/>

[![Latest Release](https://img.shields.io/github/v/release/iganramdani/Jumpvex?style=flat-square&color=2EE59D&labelColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases/latest)
[![GitHub Downloads](https://img.shields.io/github/downloads/iganramdani/Jumpvex/total?style=flat-square&color=38BDF8&labelColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases)
[![Android ABI](https://img.shields.io/badge/Android-arm64--v8a-2EE59D?style=flat-square&logo=android&logoColor=0D1321&labelColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases/latest)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-2EE59D?style=flat-square&labelColor=0D1321)](LICENSE)

<h1>Jumpvex — Offline AI Jump Rope Counter &amp; VAR Studio</h1>

<p>
  <strong>Jumpvex</strong> is a 100% offline computer vision skipping tracker for Android that counts jumps, tricks, and IJRU speed sprints using only your phone's camera and microphone — no smartwatch, smart handles, or cloud subscription required.
  Powered by on-device MediaPipe pose estimation, ONNX Runtime Android, and 200 Hz audio DSP, it achieves <strong>99.60% volume accuracy</strong> across 64 real-world videos while running smoothly on budget phones like the Xiaomi Redmi Note 9 (Helio G85).
  Drop your phone 2 meters away, raise one hand to start hands-free, or inspect any recorded clip frame-by-frame in the built-in Slow-Mo VAR Studio.
</p>

<br/>

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/iganramdani/Jumpvex/releases/latest">
        <strong>⬇️ Download Latest APK (GitHub Releases)</strong>
      </a><br/>
      <sub>Android 7.0+ (<code>arm64-v8a</code>) • 100% Offline • Free GPLv3</sub>
    </td>
    <td align="center">
      <a href="https://iganramdani.github.io/Jumpvex/?sample=ijru30s">
        <strong>🔬 Try Live Sample Session in Browser</strong>
      </a><br/>
      <sub>Instant IJRU 30s Sprint + Neural VAR Oscilloscope (No Install)</sub>
    </td>
  </tr>
</table>

<br/>

[📱 Live Preview](#-app-preview) •
[🆚 Comparison](#-how-jumpvex-compares) •
[🚀 60-Second Quick Start](#-quick-start-60-seconds) •
[🧠 Architecture &amp; Benchmarks](docs/ARCHITECTURE.md) •
[📦 Download APK](#-download-latest-apk)

</div>

---

## 📱 App Preview

Crafted with a high-contrast **Deep Midnight (`#0D1321`) + Ice Mint (`#2EE59D`)** interface for 2–3 meter glanceability, ergonomic `>= 48.dp` touch targets, and a clean 3-tab workflow (*Workout • Video • History*):

<div align="center">
<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/assets/ui_live_ring_hud.jpg" width="240" alt="Jumpvex 1-Tap Live Cockpit HUD"/><br/>
      <b>🟢 Live Workout Cockpit</b><br/>
      <sub>Hands-free Hand-Raise &amp; Double-Clap start, real-time SPM/tricks, audio pacemaker &amp; 7 workout modes</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/ui_video_studio.jpg" width="240" alt="Jumpvex Sticky Neural VAR Studio"/><br/>
      <b>🎬 Slow-Mo Neural VAR Studio</b><br/>
      <sub>Pinned <code>0.2x</code> playback, frame-by-frame VAR probability, sub-foot rope pass tracking &amp; Media3 HUD export</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/ui_history_stats.jpg" width="240" alt="Jumpvex History &amp; Consistency Heatmap"/><br/>
      <b>📈 History &amp; Skill Progress</b><br/>
      <sub>12-week consistency heatmap, Personal Records, cable wear tracking &amp; 1-tap CSV telemetry backup</sub>
    </td>
  </tr>
</table>
</div>

---

## 🆚 How Jumpvex Compares

| Capability | **Jumpvex (100% Phone-Only)** | Cloud AI Apps | Watch / Smart Rope Apps |
| :--- | :---: | :---: | :---: |
| **Hardware Required** | ✅ **Any Android Phone (`arm64-v8a`)** | ✅ Phone Camera | ❌ \$119+ Smart Handles / Watch |
| **100% Offline & Private** | ✅ **Zero Uploads, Zero Account** | ❌ Cloud Video Processing | ⚠️ Account / Cloud Sync |
| **Verified 64-Video Accuracy** | ✅ **99.60% VolAcc (3,752 / 3,767)** | ⚠️ Unverified | ⚠️ Wrist-only IMU |
| **Muted / Loud Music Resilience** | ✅ **Sub-Foot Rope Vision + 200 Hz HPSS** | ❌ | ⚠️ Accelerometer noise |
| **Slow-Mo VAR & Browser Lab** | ✅ **[Interactive Web Lab](https://iganramdani.github.io/Jumpvex/?sample=ijru30s)** | ❌ | ❌ |
| **Price & License** | ✅ **100% Free & Open-Source (GPLv3)** | 💰 Subscription | 💰 Paid Hardware / App |

---

## 📲 Proven on Budget Hardware

Jumpvex is engineered and benchmarked daily on a **Xiaomi Redmi Note 9 (MediaTek Helio G85, Android 12, `arm64-v8a`)**:

- **Live & Studio Fast (`ML Kit NV21`):** `19.65 ms/frame` pose latency and **`0.73x` RealtimeFactor** (finishes a 36s IJRU sprint video in `26.2 s`).
- **Heavy VAR Studio (`MediaPipe Full + ONNX`):** **`99.60%` Volume Accuracy** across 64 real videos at **`56.7 µs/frame`** AI CPU latency.
- **Zero-Install Web Demo:** Inspect a real Redmi Note 9 IJRU 30s Sprint session right now in the **[Web Telemetry Lab](https://iganramdani.github.io/Jumpvex/?sample=ijru30s)**.

---

## 🚀 Quick Start (60 Seconds)

1. **Install** the latest signed `arm64-v8a` APK from **[GitHub Releases](https://github.com/iganramdani/Jumpvex/releases/latest)**.
2. **Prop your phone** 2–3 meters away so your full body (head to shoes) fits inside the frame.
3. **Start hands-free:** Raise **one hand** for `1.2 seconds` (or use **Double-Clap** in Settings) to begin without touching the screen.
4. **Analyze or Export:** Review any clip in **Video Studio** with `0.2x` slow-mo VAR scrubbing, or export a live-counter HUD video.

---

## 🧠 Deep Technical Architecture & Training

All deep-dive engineering documentation — including the **Hybrid Pose + Dual-Tier AI Engine (`JVX8` + `ONNX`)**, **200 Hz STFT/HPSS Audio DSP**, **64-Video Benchmark Tables**, **VM-Only PyTorch Training Pipeline**, and **Build-from-Source Instructions** — lives in dedicated docs:

- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Full AI Engine v18.1 architecture, Mermaid pipeline diagram, benchmarks & build commands
- **[`app/README.md`](app/README.md)** — Android Kotlin / Jetpack Compose / Media3 module guide
- **[`training/README.md`](training/README.md)** — Reproducible Linux VM PyTorch training & golden-vector parity pipeline
- **[`docs/designs/SITEMAP.md`](docs/designs/SITEMAP.md)** — Formal Engineering & Governance Design Documents

---

## 📦 Download Latest APK

Official Android builds are distributed **exclusively via GitHub Releases** with permanent deterministic signing (`jumpvex-oss.jks`) and `SHA256SUMS.txt` verification:

- **[⬇️ Download Latest Release APK (GitHub Releases)](https://github.com/iganramdani/Jumpvex/releases/latest)**
- **[🔬 Try Live Sample Session in Browser (No Install)](https://iganramdani.github.io/Jumpvex/?sample=ijru30s)**
- **[🐛 Report a Bug](https://github.com/iganramdani/Jumpvex/issues/new?template=bug_report.yml)** • **[🤝 Contributing](CONTRIBUTING.md)** • **[🔐 Security & Signing](SECURITY.md)**

---

## ⚖️ License & Credits

**Jumpvex** is Free and Open-Source Software licensed under the **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**.
Copyright © 2026 **Igan Ramdani** ([`@iganramdani`](https://github.com/iganramdani)). Full open-source attributions are maintained in [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE).
