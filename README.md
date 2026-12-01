<div align="center">

<a href="https://iganramdani.github.io/Jumpvex/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_banner_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero_banner_light.svg" />
    <img alt="Jumpvex v8.1.1 — AI Engine v18.1 Hybrid Pose Backbone, JVX8 + Ephemeral ONNX VAR &amp; 99.60% 64-Video Benchmark" src="docs/assets/hero_banner_dark.svg" width="100%" />
  </picture>
</a>

<br/><br/>

[![Launch Web Telemetry Lab](https://img.shields.io/badge/🔬_Launch_Web_Telemetry_Lab-2EE59D?style=for-the-badge&logoColor=0D1321)](https://iganramdani.github.io/Jumpvex/)
[![Download Release APK](https://img.shields.io/badge/⬇️_Download_v8.1.1_APK-38BDF8?style=for-the-badge&logo=android&logoColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases/tag/v8.1.1)
[![PyTorch VM Pipeline](https://img.shields.io/badge/🔥_PyTorch_VM_Pipeline-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](training/README.md)
[![GitHub Downloads](https://img.shields.io/github/downloads/iganramdani/Jumpvex/total?style=for-the-badge&color=2EE59D&labelColor=151D2E&logo=github)](https://github.com/iganramdani/Jumpvex/releases)
[![GitHub Stars](https://img.shields.io/github/stars/iganramdani/Jumpvex?style=for-the-badge&color=2EE59D&labelColor=151D2E&logo=github)](https://github.com/iganramdani/Jumpvex/stargazers)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-2EE59D?style=for-the-badge&logo=gnu&logoColor=0D1321)](LICENSE)

<br/>

[🔬 Web Telemetry Lab](https://iganramdani.github.io/Jumpvex/) •
[📂 Sub-Modules](#-interactive-repository--sub-module-navigator) •
[✨ Why Jumpvex](#-why-jumpvex-built-by-athletes-engineered-for-var-precision) •
[📱 UI Gallery](#-modern-two-tone-ui-gallery) •
[📊 Benchmarks](#-official-64-real-video--redmi-note-9-benchmarks) •
[📐 Design Docs](docs/designs/SITEMAP.md) •
[📦 Download](#-download-apk-release--debug)

<br/>

> 💡 **Interactive Community Tools:**
> [🔬 Inspect Your CSV in Browser](https://iganramdani.github.io/Jumpvex/#telemetry-lab) &nbsp;•&nbsp;
> [📐 Design Documents Index](docs/designs/SITEMAP.md) &nbsp;•&nbsp;
> [🎯 Submit Calibration CSV](https://github.com/iganramdani/Jumpvex/issues/new?template=calibration_contribution.yml) &nbsp;•&nbsp;
> [🐛 Report a Bug](https://github.com/iganramdani/Jumpvex/issues/new?template=bug_report.yml) &nbsp;•&nbsp;
> [🤝 Contributing](CONTRIBUTING.md)

</div>

---

## 📂 Interactive Repository & Sub-Module Navigator

Every module in **Jumpvex** has its own dedicated documentation, architecture diagrams, and verified benchmarks — click any folder below to explore:

| Module | Stack | Highlights & Docs |
| :--- | :---: | :--- |
| **[`app/`](app/README.md)** | Kotlin • Compose • Media3 • ONNX | **AI Engine v18.1**: Hybrid Pose Backbone (zero-copy ML Kit Fast NV21 + MediaPipe Full 9 MB GPU/CPU fallback), `LiveCausalJvx8Core` + ephemeral `StudioOnnxTemporalCore`, 5-slot `Channel` Heavy VAR (`<= 1.2x`), `arm64-v8a` only |
| **[`training/`](training/README.md)** | Python • PyTorch • ONNX | VM-Only PyTorch training & verification pipeline (`sync_drive.py`, `extract_poses.py`, `train_v18.py`, `export_and_verify.py`) producing `live_causal_v18.jvxmodel` & `studio_temporal_v18.onnx` |
| **[`training/dataset/`](training/dataset/README.md)** | `JVX8` Binary (`4.4 MB`) | Pre-extracted 64 real videos (`53,785` frames), `features_v18.jvxbin` 20-channel schema & zero-leakage 5-fold splits |
| **[`docs/`](docs/README.md)** | HTML5 • Canvas • Design Docs | Live **[Web Telemetry Lab](https://iganramdani.github.io/Jumpvex/)** + formal EGM Design Documents ([`docs/designs/SITEMAP.md`](docs/designs/SITEMAP.md)) |

---

## ✨ Why Jumpvex: Built by Athletes, Engineered for VAR Precision

> **Every jump rope & shuffle athlete deserves competition-grade VAR analytics — without paying \$120–\$500 for smart handles, wearables, or cloud subscriptions.**
>
> Born from daily training sessions on a budget **Xiaomi Redmi Note 9 (Helio G85)** and verified across **64 real-world videos (`3,767` human-verified jumps/steps)**, **Jumpvex `v8.1.1`** combines a **Hybrid Pose Backbone** (zero-copy ML Kit Fast NV21 for Live/Studio Fast + MediaPipe Full 9 MB GPU/CPU for Heavy VAR) with **AI Engine v18** (`JVX8` Live Causal MS-TCN + ephemeral `ONNX` Studio BiGRU + MS-TCN) inside one **100% offline, open-source GPLv3** Android `arm64-v8a` app.

| 🎯 Tier 2: Heavy VAR Studio (`v8.1.1` • ONNX v18) | ⚡ Tier 1: Real-Time Live Cockpit (`v8.1.1` • JVX8 v18) |
| :--- | :--- |
| 🚀 **MediaPipe Full 9 MB (GPU/CPU) + 5-Slot `Channel` Pipeline** — single-thread `Delegate.GPU` with automatic CPU fallback, direct `<= 320px` sequential YUV→ARGB + native rotation, inline `IdleFrameGate` (8×8 block-max luma + 200 Hz audio flux), and budget-aware `PoseStrideInterpolator`, followed by ephemeral `studio_temporal_v18.onnx` (**99.60% VolAcc @ 56.7 µs/frame**). | ⚡ **Zero-Copy ML Kit Fast NV21 + `LiveCausalJvx8Core` (`live_causal_v18.jvxmodel`)** — native `MediaImage` / `NV21` zero-copy (`19.65 ms/frame` pose on Redmi Note 9, `0.73x` Studio Fast) paired with 20-channel `KinematicSignalExtractor` and `TrickClassifier` v18 (`19` moves, `EB_CROSS` removed). |
| 👁️ **Sub-Foot & Overhead Visual Rope Tracker (`OpticalRopeTracker`)** — zero-copy `0°/90°/180°/270°` `NV21` portrait cable-streak detector counts physical rope passes under your shoes & over your head — even on **muted videos**, verifying Double/Triple Unders visually. | 🎛️ **High-Usability Sweaty-Hand Cockpit (`>= 48.dp`)** — **1-Tap Sensor Pill** (*Fusion AI / Pocket IMU / Audio Eco / Camera*), auto-hiding **Pre-Workout Quick Dock** (*Pace • Ghost • rPPG HR • 2P Battle*), and **3-Category Settings** with haptic feedback. |
| 🎬 **Edge-Anchored Top-Left Logo Watermark & Sticky Slow-Mo Studio** — Golden-Ratio `JV` logo pinned to top-left across `720p/1080p/4K` & `9:16/16:9/1:1`, compact expandable slow-mo player, **4 Sub-Tabs**, and **1-Tap Batch `.ZIP` Logs** with full `pose_ms` & `RealtimeFactor` telemetry. | 🔐 **Permanent Deterministic Signing + 100% Offline `arm64-v8a` APK** — signed with `jumpvex-oss.jks` + side-by-side `.debug` builds ([`SECURITY.md`](SECURITY.md)). |

---

## 🆚 How Jumpvex Compares (100% Phone-Only)

| Capability | **Jumpvex (`v8.1.1` AI v18.1)** | YaoYao | Crossrope AMP | JRC AI | JustJump |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **100% Phone-Only (Zero Watch / Zero Smart Rope)** | ✅ **99.60% (64 Videos)** | ❌ Watch / AirPods | ❌ \$119+ Handles | ✅ Camera only | ❌ Manual |
| **Hybrid Pose + Dual-Tier AI (ONNX VAR + JVX8 Live)** | ✅ **1-Tap Toggle** | ❌ IMU only | ❌ Hall sensor | ⚠️ Fast 2D only | ❌ |
| **Visual Sub-Foot Rope Pass + HPSS Audio Isolation** | ✅ **Works Muted / EDM** | ❌ | ❌ | ❌ | ❌ |
| **Sticky `0.2x` Slow-Mo + 4-Tab Telemetry Studio** | ✅ **Synced Scrubbing** | ❌ | ❌ | ❌ | ❌ |
| **Trick & Shuffle Dance Classifier** | ✅ **19 Moves + Combos** | ⚠️ Double Under | ❌ | ❌ | ❌ Catalog only |
| **Hands-Free Control (Hand-Raise + 5m Double-Clap)** | ✅ **Dual Touchless** | ✅ Watch/Voice | ❌ | ✅ Raise Hand | ❌ |
| **Rear-Lens + Torch rPPG Heart Rate & HRR-60** | ✅ **Live PPG Chart** | ❌ Requires Watch | ❌ | ❌ | ❌ |
| **Live Animated Counter Video Export** | ✅ **Media3 GPU HUD** | ❌ | ❌ | ❌ | ❌ |
| **Browser CSV Telemetry & VAR Oscilloscope** | ✅ **[Web Lab](https://iganramdani.github.io/Jumpvex/)** | ❌ | ❌ | ❌ | ❌ |
| **Price, Privacy & Open-Source** | ✅ **100% Free GPLv3** | 💰 Paid | 💰 \$119/yr | 💰 Freemium | 💰 Freemium |

---

## 📱 Modern Two-Tone UI Gallery

Crafted with a clean futuristic two-tone palette — **Deep Midnight (`#0D1321`)** + **Ice Mint (`#2EE59D`)** — ergonomic `>= 48.dp` touch targets, and a clutter-free **3-Tab Navigation** (*Workout • Video • History*):

<div align="center">
<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/assets/ui_live_ring_hud.jpg" width="240" alt="Jumpvex Dynamic Ring HUD"/><br/>
      <b>🟢 Tab 1: 1-Tap Live Cockpit</b><br/>
      <sub>1-Tap Sensor Pill, Auto-Hiding Quick Dock (Pace • Ghost • rPPG HR • 2P Battle), Hand-Raise &amp; Double-Clap, Pocket IMU</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/ui_video_studio.jpg" width="240" alt="Jumpvex Video Studio"/><br/>
      <b>🎬 Tab 2: Sticky Neural VAR Studio</b><br/>
      <sub>Pinned 0.2x Slow-Mo Player with live VAR % &amp; Cable Pass HUD, Heavy VAR / Fast 30fps toggle, 4 Sub-Tabs &amp; 1-Tap .ZIP Logs</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/assets/ui_history_stats.jpg" width="240" alt="Jumpvex History &amp; Weekly Stats"/><br/>
      <b>📈 Tab 3: History, Heatmap &amp; Skills</b><br/>
      <sub>12-week consistency heatmap, Rope Cable Wear, 5-Tier AI Skill Academy, Personal Records &amp; 1-tap CSV backup</sub>
    </td>
  </tr>
</table>
</div>

---

## 📊 Official 64-Real-Video & Redmi Note 9 Benchmarks

Continuously verified by [`RealVideosBenchmarkTest.kt`](app/src/test/java/com/jumpropeai/benchmark/RealVideosBenchmarkTest.kt) against **64 real-world videos** ([`ground_truth_all_videos.csv`](ground_truth_all_videos.csv), **`53,785` frames**, **`3,767` human-verified jumps/steps**) and trained via our **VM PyTorch Pipeline** ([`training/README.md`](training/README.md)):

### Head-to-Head: Heavy VAR v18 (`JVX8 + ONNX`) vs Heavy VAR v17 (`NeuralVarEngine`)

| Engine Tier (64 Real Videos, `GT = 3,767`) | Detected | Volume Accuracy | Strict Accuracy | IJRC Speed-Sprint | AI CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Heavy v18 (`LiveCausalJvx8Core` + `StudioOnnxTemporalCore`)** | **`3,752`** | **`99.60%`** | **`90.26%`** | **`97.50%`** | **`56.7 µs/frame` (-23.5%)** |
| Heavy v17 (`NeuralVarEngine` `var_bitemporal_v7.jvxmodel`) | `3,805` | `98.99%` | `90.39%` | `97.50%` | `74.1 µs/frame` |
| Redmi Note 9 Empirical (`Fast 30fps` • `MLKIT_FAST_NV21`) | `190` / 36s IJRC | `MeanPose = 19.65 ms` | `Wall = 26.2 s` | **`RealtimeFactor = 0.73x`** | `ai_us < 0.4 ms` |

<div align="center">
  <img src="docs/assets/real_64_video_benchmark.svg" alt="Jumpvex 64-Real-Video Benchmark and Dual-Tier Neural VAR Chart" width="100%" />
</div>

<p align="center">
  🔬 <b>Want to inspect a real Redmi Note 9 session frame-by-frame?</b>
  <a href="https://iganramdani.github.io/Jumpvex/#telemetry-lab">Open it live in the Jumpvex Web Telemetry Lab →</a>
</p>

---

## 🧠 AI Engine v18.1 Hybrid Pose & Dual-Tier Architecture

```mermaid
flowchart LR
    CAM["📷 Live CameraX (Zero-Copy MediaImage)<br/>& Video Studio Fast (Zero-Copy NV21)"] --> T1["⚡ Tier 1: ML Kit Pose Fast (STREAM_MODE)<br/>+ LiveCausalJvx8Core (JVX8 • 99.68% LiveVolAcc)"]
    VID["🎬 Video Studio Heavy VAR<br/>(5-Slot Channel + <=320px Direct ARGB + IdleFrameGate)"] --> T2["🔬 Tier 2: MediaPipe Pose Landmarker Full (9 MB)<br/>(Single-Thread GPU -> Auto CPU Fallback + StrideInterp)"]
    MIC["🎙️ AudioRecord / Parallel 200 Hz PCM"] --> HPSS["🎵 StftAudioEngine + NeuralAudioRopeIsolator<br/>(17-Frame HPSS EDM Stripper + 2.5s Local MAD)"]
    T1 --> SIG["📐 KinematicSignalExtractor (20-Ch)<br/>+ TrickClassifier v18 (19 Moves)"]
    T2 --> SIG
    HPSS --> SIG
    SIG --> VAR["🧠 Ephemeral StudioOnnxTemporalCore<br/>(BiGRU + MS-TCN • 99.60% VolAcc @ 56.7 µs/f)"]
    SIG --> IJRC["🏆 IjrcSpeedSprintEngine + OpticalRopeTracker<br/>(Right-Foot Judge • Sub-Foot Cable Pass • 5s Splits)"]
    VAR --> UI["🟢 1-Tap Live Cockpit • Sticky 4-Tab VAR Studio<br/>• Edge-Anchored Media3 HUD • Batch .ZIP Logs"]
    IJRC --> UI
```

---

## 🎛️ Interactive Feature Explorer (Click to Expand)

<details>
<summary><b>🚀 Quick Start &amp; Best Setup Guide (60 Seconds)</b></summary>
<br/>

1. **Prop your phone** 2–3 meters away so both your head and feet fit inside the frame *(check your exact room distance in the [Web Framing Calculator](https://iganramdani.github.io/Jumpvex/#physics-calc))*.
2. Check the **Smart Framing pill** at the top of the screen — once it turns Ice Mint (`Full body locked • Raise 1 hand to start`), you're aligned.
3. **Hands-Free Start:** Raise **one hand** for `1.2 seconds` (or enable **5m+ Double-Clap Start/Pause** in Settings) to start without walking back to your phone.
4. **Calibrate Your Profile:** Open **Settings (⚙️)** to set **Body Weight (`35–150 kg`)**, **Rope Type**, **100–420 SPM Audio Pacemaker**, **Ghost Rival**, or **Camera rPPG Heart Rate Recovery**.

</details>

<details>
<summary><b>🏋️ 7 Workout &amp; Official IJRU Competition Modes</b></summary>
<br/>

- **🔥 Free Mode:** Custom session name + custom audio milestone interval (`5 – 1,000` jumps).
- **🎯 Target Jumps:** Quick presets or any custom count (`1 – 99,999` jumps) synced to the dynamic ring gauge.
- **⏱️ Target Time:** Quick presets or custom **Minutes + Seconds** countdown timer.
- **⚡ HIIT Interval:** Custom **Work**, **Rest**, and **Rounds** with live total duration preview and automatic English TTS phase cues.
- **🕺 Shuffle & Tricks:** Counts both jump rope tricks (`19` calibrated moves) and rhythmic Melbourne Shuffle / Ropeless Boxing steps synced to Music BPM.
- **🏆 IJRU 30s Sprint:** Official competition 30-second speed-sprint benchmark powered by 200 Hz bare-wire STFT + AC leg-drive tracking.
- **🏆 IJRU 3m Endurance:** Official competition 3-minute endurance test tracking sustained cadence, form stability, and trips.

</details>

<details>
<summary><b>🎬 4-Mode Video Studio, Hybrid Pose &amp; Edge-Anchored Live HUD</b></summary>
<br/>

- **4 Specialist Studio Modes:** Choose **Auto Hybrid**, **IJRC Speed**, **Freestyle**, or **Shuffle** for single or unlimited batch videos at full native 30/60 FPS.
- **v8.1.1 Hybrid Pose Speedup:** Zero-copy NV21 ML Kit Pose Fast (`0.73x` video duration on Redmi Note 9) for Fast 30fps, and single-thread MediaPipe Full 9 MB (GPU → auto CPU fallback) + 5-slot `Channel` double-buffering + `<= 320px` direct YUV→ARGB + inline `IdleFrameGate` + `PoseStrideInterpolator` + ephemeral `studio_temporal_v18.onnx` for Heavy VAR.
- **Edge-Anchored Live HUD Video Exporter:** Golden-Ratio `JV` logo pinned strictly to the top-left corner across `720p/1080p/4K` & `9:16/16:9/1:1` with lowered jump counters and Media3 GPU rendering.

</details>

<details>
<summary><b>🛠️ Build from Source &amp; Run Unit Tests</b></summary>
<br/>

```bash
# Clone the official Jumpvex repository
git clone https://github.com/iganramdani/Jumpvex.git
cd Jumpvex

# Run AI Engine v18.1 unit tests + Heavy v18 vs v17 64-video benchmark
./gradlew testDebugUnitTest --tests "com.jumpropeai.ai.*" --tests "com.jumpropeai.ProV6EngineTest" --tests "com.jumpropeai.benchmark.RealVideosBenchmarkTest.benchmarkHeavyV18VsV17On64RealVideos"

# Build R8-minified, arm64-v8a offline Release APK (signed with permanent jumpvex-oss.jks)
./gradlew assembleRelease

# Build side-by-side Debug APK (com.jumpropeai.debug)
./gradlew assembleDebug
```

</details>

---

## 🗺️ Phone-Only Pro Roadmap (`v3.0` → `v8.1.1`)

**100% Smartphone-Native & 100% Offline** — zero smartwatch, zero smart rope, zero cloud required. Want to build with us? [Open an Issue or PR](CONTRIBUTING.md)!

- [x] **v3.0–v3.3:** Zero-GC `O(log N)` Vision + 100 Hz STFT Fusion, Heel-to-Toe Foot-Triangle, Shuffle Dance & Batch Video Studio
- [x] **v4.0–v5.0 — Phone-Only Pro Suite & Arena:** Touchless Hand-Raise & 5m+ Double-Clap, Pocket 100 Hz IMU Mode, Rear-Camera + Torch rPPG Heart Rate & 60s HRR, Virtual Force-Plate (`Height cm`, `GCT ms`, `RSI`), Ghost Rival Pacer, 2P Split-Screen Battle & Web Telemetry Lab
- [x] **v6.0–v6.1 (`v6.1.1`):** ART Baseline Profiles, `ThermalGovernor`, `IjrcSpeedSprintEngine` (`200 Hz` steel-wire STFT + IJRU horn + Right-Foot Judge Score), `RopeAngularVelocityEngine` & `100–420 SPM` Pacemaker
- [x] **v7.0–v7.1 (`v7.1.3`):** Dual-Tier Neural VAR, Sub-Foot Visual Rope Tracker, Pipelined Video Studio, Edge-Anchored HUD Watermark & Permanent Deterministic Signing (`jumpvex-oss.jks`)
- [x] **v8.0–v8.1 (`v8.1.1` Current) — AI Engine v18.1 Hybrid Pose, JVX8 + Ephemeral ONNX & VM PyTorch Pipeline:**
  - **Hybrid Pose Backbone:** Zero-copy ML Kit Pose Fast (`MediaImage`/`NV21`, `19.65 ms/frame` on Redmi Note 9) for Live & Studio Fast + `pose_landmarker_full.task` (9 MB, single-thread `Delegate.GPU` → auto CPU fallback) for Heavy VAR
  - **Active AI Engine v18 (`99.60%` VolAcc @ `56.7 µs/frame`):** 20-channel `KinematicSignalExtractor`, `LiveCausalJvx8Core` (`live_causal_v18.jvxmodel`), ephemeral `StudioOnnxTemporalCore` (`studio_temporal_v18.onnx`), and `TrickClassifier` (`19` moves, `EB_CROSS` removed)
  - **`<= 1.2x` Heavy VAR Pipeline:** 5-slot `Channel` double-buffering, direct `<= 320px` sequential YUV→ARGB + native rotation, inline `IdleFrameGate`, `PoseStrideInterpolator`, early `poseProvider.close()`, and full `pose_ms` / `RealtimeFactor` CSV diagnostics
  - **VM-Only PyTorch Pipeline (`training/vm_pipeline/`):** Replaced on-phone Termux/Rust trainer with reproducible PyTorch training and golden-vector `JVX8`/`ONNX` parity verification

---

## 🔥 Train with the Community (VM-Only PyTorch Pipeline)

All feature extraction, multi-head PyTorch training, and `JVX8` / `ONNX` golden-vector parity verification run on any Linux VM using the bundled [`training/dataset/features_v18.jvxbin`](training/dataset/README.md) (`4.4 MB`, 64 real videos, 20-channel schema):

```bash
git clone https://github.com/iganramdani/Jumpvex.git
cd Jumpvex
pip install -r training/vm_pipeline/requirements.txt
python3 training/vm_pipeline/train_v18.py --epochs 40
python3 training/vm_pipeline/export_and_verify.py --check
```

See [`training/README.md`](training/README.md) and [`docs/designs/SITEMAP.md`](docs/designs/SITEMAP.md) for full architecture and dataset specifications.

---

## ❓ Interactive FAQ

<details>
<summary><b>Do I need a smartwatch, AirPods, or a smart jump rope?</b></summary>
<br/>
<b>No!</b> Jumpvex is <b>100% Phone-Only</b>. Your smartphone's built-in camera, microphone, rear LED torch (for rPPG heart rate), IMU sensors, and speaker do everything — zero wearables or paid hardware required.
</details>

<details>
<summary><b>Does Jumpvex upload my camera feed, videos, or CSV logs to the internet?</b></summary>
<br/>
<b>Never.</b> 100% of pose detection (ML Kit Fast &amp; MediaPipe Full), Visual Rope Tracking, AI Engine v18 (<code>JVX8</code> &amp; <code>ONNX</code>), HPSS audio DSP, trick classification, video rendering, and our <a href="https://iganramdani.github.io/Jumpvex/">Web Telemetry Lab</a> run strictly on your own device. Internet permission is used <i>only</i> for the optional GitHub Releases update check.
</details>

<details>
<summary><b>Will Jumpvex run smoothly on older / budget Android phones?</b></summary>
<br/>
Yes! Verified on a <b>Xiaomi Redmi Note 9 (Helio G85, Android 12, arm64-v8a)</b>: Live Camera &amp; Studio Fast run zero-copy <code>MLKIT_FAST_NV21</code> (<code>19.65 ms/frame</code> pose, <code>0.73x</code> Studio Fast wall time), while Heavy VAR runs <code>pose_landmarker_full.task</code> (9 MB, single-thread GPU with automatic CPU fallback) + <code>IdleFrameGate</code> + ephemeral <code>ONNX</code> (<code>56.7 µs/frame</code> AI CPU).
</details>

---

## 🙏 Open-Source Credits & Respect

**Jumpvex** stands on the shoulders of extraordinary open-source engineers, researchers, and jump rope athletes. Full license attributions are maintained in [`CREDITS.md`](CREDITS.md) — huge respect and gratitude to:

| Project / Organization | Role in Jumpvex | License |
| :--- | :--- | :--- |
| **[JetBrains & Kotlin Contributors](https://github.com/JetBrains/kotlin)** | Kotlin `2.0.21` language & `kotlinx.coroutines` structured concurrency | Apache-2.0 |
| **[Google AndroidX / Jetpack Team](https://github.com/androidx/androidx)** | Jetpack Compose, Material 3, CameraX `1.4.0`, Lifecycle & Core KTX | Apache-2.0 |
| **[AndroidX Media3 Team](https://github.com/androidx/media)** | Hardware-accelerated `Media3 Transformer` & `BitmapOverlay` OpenGL video export | Apache-2.0 |
| **[Google ML Kit & MediaPipe Teams](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)** | Hybrid Pose Backbone: zero-copy ML Kit Pose Fast (`18.0.0-beta5`) & MediaPipe Pose Landmarker Full (`0.10.14`) | ML Kit Terms / Apache-2.0 |
| **[Microsoft ONNX Runtime Team](https://github.com/microsoft/onnxruntime)** | Ephemeral on-device `onnxruntime-android` (`1.19.2`) inference for `studio_temporal_v18.onnx` | MIT |
| **[PyTorch Team](https://github.com/pytorch/pytorch)** | VM-only multi-head training & ONNX export pipeline (`training/vm_pipeline/`) | BSD-3-Clause |
| **[JUnit Team](https://github.com/junit-team/junit4)** | Unit & 64-video regression benchmark testing framework | EPL-1.0 |
| **[Gradle & Android Gradle Plugin Teams](https://github.com/gradle/gradle)** | Build automation, R8 code shrinking & resource optimization | Apache-2.0 |
| **DSP & Sports Science Standards** | Cooley–Tukey FFT, HPSS (Fitzgerald), Dilated MS-TCN / BiGRU, ACSM MET, & [IJRU](https://ijru.sport) competition rules | Public Standards |
| **Jump Rope & Footwork Community** | Athletes & creators including `@D.LEE___1` (IJRC 30s stage sprint), `@cenxiaolin1` (competition speed-sprint), `@alwaysghadi` (boxing footwork), and the `r/jumprope` & Melbourne Shuffle communities | Community Credit |

---

## 📦 Download APK (Release & Debug)

<div align="center">

[![Download Release APK](https://img.shields.io/badge/⬇️_Download_v8.1.1_Release_APK-2EE59D?style=for-the-badge&logo=android&logoColor=0D1321)](https://github.com/iganramdani/Jumpvex/releases/tag/v8.1.1)
&nbsp;
[![View All Releases](https://img.shields.io/badge/📦_All_Releases_%26_Checksums-151D2E?style=for-the-badge&logo=github&logoColor=2EE59D)](https://github.com/iganramdani/Jumpvex/releases)

<sub>Android 7.0+ (API 24+, <code>arm64-v8a</code>) • 100% On-Device Offline • Permanent Consistent Signing • Free &amp; Open-Source • <a href="https://github.com/iganramdani/Jumpvex/releases/tag/v8.1.1">View Release Notes &amp; SHA-256 Checksums</a></sub>

</div>

---

## ⚖️ Open-Source License, Copyright & Anti-Plagiarism

**Jumpvex** is released as **Free and Open-Source Software** under the strict **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** so everyone worldwide can benefit, learn, and contribute — **while firmly protecting original authorship against closed-source plagiarism**:

> **Copyright © 2026 Igan Ramdani ([`@iganramdani`](https://github.com/iganramdani)). All rights reserved under GNU GPL v3.0.**

- ✅ **Allowed:** Free use, study, modification, and community Pull Requests.
- 📜 **Attribution Required:** Any copy or fork **must preserve the original copyright notice** ([`NOTICE`](NOTICE)) and [`CREDITS.md`](CREDITS.md), and clearly document all modifications.
- 🔒 **Anti-Plagiarism (*Strong Copyleft*):** Repackaging or monetizing **Jumpvex** (including AI Engine v18.1, `.jvxmodel` / `.onnx` weights, STFT/HPSS DSP, or UI) as a closed-source / proprietary app is strictly prohibited. All derivative works **must remain open-source under the same GPL-3.0 license**.
- 🛡️ **Brand Protection:** The **Jumpvex** name and official visual identity belong to the original author; unofficial forks must use a distinct app name and package ID.
