# Jumpvex Architecture & Engineering Deep Dive

This document contains the full technical architecture, dual-tier AI engine specifications, 200 Hz audio DSP pipeline, 64-video benchmark methodology, and VM PyTorch training workflow moved out of the main [`README.md`](../README.md).

---

## 1. Repository & Sub-Module Map

| Module | Stack | Highlights & Docs |
| :--- | :---: | :--- |
| **[`app/`](../app/README.md)** | Kotlin • Compose • Media3 • ONNX | **AI Engine v18.1**: Hybrid Pose Backbone (zero-copy ML Kit Fast NV21 + MediaPipe Full 9 MB GPU/CPU fallback), `LiveCausalJvx8Core` + ephemeral `StudioOnnxTemporalCore`, 5-slot `Channel` Heavy VAR (`<= 1.2x`), `arm64-v8a` only |
| **[`training/`](../training/README.md)** | Python • PyTorch • ONNX | VM-Only PyTorch training & verification pipeline (`sync_drive.py`, `extract_poses.py`, `train_v18.py`, `export_and_verify.py`) producing `live_causal_v18.jvxmodel` & `studio_temporal_v18.onnx` |
| **[`training/dataset/`](../training/dataset/README.md)** | `JVX8` Binary (`4.4 MB`) | Pre-extracted 64 real videos (`53,785` frames), `features_v18.jvxbin` 20-channel schema & zero-leakage 5-fold splits |
| **[`docs/`](../docs/README.md)** | HTML5 • Canvas • Design Docs | Live **[Web Telemetry Lab](https://iganramdani.github.io/Jumpvex/?sample=ijru30s)** + formal EGM Design Documents ([`docs/designs/SITEMAP.md`](designs/SITEMAP.md)) |

---

## 2. AI Engine v18.1 Hybrid Pose & Dual-Tier Architecture

```mermaid
flowchart LR
    CAM["📷 Live CameraX (Zero-Copy MediaImage)<br/>& Video Studio Fast (Zero-Copy NV21)"] --> T1["⚡ Tier 1: ML Kit Pose Fast (STREAM_MODE)<br/>+ LiveCausalJvx8Core (JVX8 • 99.68% LiveVolAcc)"]
    VID["🎬 Video Studio Heavy VAR<br/>(5-Slot Channel + <=320px Direct ARGB)"] --> T2["🔬 Tier 2: MediaPipe Pose Landmarker Full (9 MB)<br/>(Single-Thread GPU -> Auto CPU Fallback)"]
    MIC["🎙️ AudioRecord / Parallel 200 Hz PCM"] --> HPSS["🎵 StftAudioEngine + NeuralAudioRopeIsolator<br/>(17-Frame HPSS EDM Stripper + 2.5s Local MAD)"]
    T1 --> SIG["📐 KinematicSignalExtractor (20-Ch)<br/>+ TrickClassifier v18 (19 Moves)"]
    T2 --> SIG
    HPSS --> SIG
    SIG --> VAR["🧠 Ephemeral StudioOnnxTemporalCore<br/>(BiGRU + MS-TCN • 99.60% VolAcc @ 56.7 µs/f)"]
    SIG --> IJRC["🏆 IjrcSpeedSprintEngine + OpticalRopeTracker<br/>(Right-Foot Judge • Sub-Foot Cable Pass • 5s Splits)"]
    VAR --> UI["🟢 1-Tap Live Cockpit • Sticky 4-Tab VAR Studio<br/>• Edge-Anchored Media3 HUD • Batch .ZIP Logs"]
    IJRC --> UI
```

### Dual-Tier Runtime Breakdown

| Tier 2: Heavy VAR Studio (`ONNX v18`) | Tier 1: Real-Time Live Cockpit (`JVX8 v18`) |
| :--- | :--- |
| **MediaPipe Full 9 MB (GPU/CPU) + 5-Slot `Channel` Pipeline** — single-thread `Delegate.GPU` with automatic CPU fallback and direct `<= 320px` sequential YUV→ARGB + native rotation, followed by ephemeral `studio_temporal_v18.onnx` (**99.60% VolAcc @ 56.7 µs/frame**). | **Zero-Copy ML Kit Fast NV21 + `LiveCausalJvx8Core` (`live_causal_v18.jvxmodel`)** — native `MediaImage` / `NV21` zero-copy (`19.65 ms/frame` pose on Redmi Note 9, `0.73x` Studio Fast) paired with 20-channel `KinematicSignalExtractor` and `TrickClassifier` v18 (`19` moves). |
| **Sub-Foot & Overhead Visual Rope Tracker (`OpticalRopeTracker`)** — zero-copy `0°/90°/180°/270°` `NV21` portrait cable-streak detector counts physical rope passes under shoes and over head, verifying Double/Triple Unders even on muted videos. | **200 Hz Audio DSP (`StftAudioEngine`)** — 5 ms hop STFT with 17-frame Harmonic-Percussive Source Separation (HPSS) and 2.5 s local MAD thresholding to isolate bare-wire rope whips under EDM/gym music. |
| **Edge-Anchored Media3 HUD & Sticky Slow-Mo Studio** — Golden-Ratio `JV` logo across `720p/1080p/4K` & `9:16/16:9/1:1`, compact expandable slow-mo player, 4 sub-tabs, and 1-tap batch `.ZIP` logs with full `pose_ms` & `RealtimeFactor` telemetry. | **Deterministic Signing & Zero-GC Hot Path** — `arm64-v8a` offline APK signed with `jumpvex-oss.jks`, ART Baseline Profiles, and `ThermalGovernor` thermal management ([`SECURITY.md`](../SECURITY.md)). |

---

## 3. Official 64-Real-Video & Redmi Note 9 Benchmarks

Continuously verified by [`RealVideosBenchmarkTest.kt`](../app/src/test/java/com/jumpropeai/benchmark/RealVideosBenchmarkTest.kt) against **64 real-world videos** (**`53,785` frames**, **`3,767` human-verified jumps/steps**) and trained via our **VM PyTorch Pipeline** ([`training/README.md`](../training/README.md)):

| Engine Tier (64 Real Videos, `GT = 3,767`) | Detected | Volume Accuracy | Strict Accuracy | IJRC Speed-Sprint | AI CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Heavy v18 (`LiveCausalJvx8Core` + `StudioOnnxTemporalCore`)** | **`3,752`** | **`99.60%`** | **`90.26%`** | **`97.50%`** | **`56.7 µs/frame` (-23.5%)** |
| Heavy v17 (`NeuralVarEngine` `var_bitemporal_v7.jvxmodel`) | `3,805` | `98.99%` | `90.39%` | `97.50%` | `74.1 µs/frame` |
| Redmi Note 9 Empirical (`Fast 30fps` • `MLKIT_FAST_NV21`) | `190` / 36s IJRC | `MeanPose = 19.65 ms` | `Wall = 26.2 s` | **`RealtimeFactor = 0.73x`** | `ai_us < 0.4 ms` |

<div align="center">
  <img src="assets/real_64_video_benchmark.svg" alt="Jumpvex 64-Real-Video Benchmark and Dual-Tier Neural VAR Chart" width="100%" />
</div>

---

## 4. VM-Only PyTorch Training Pipeline (Replaced Legacy Termux/Rust Trainer)

All feature extraction, multi-head PyTorch training, and `JVX8` / `ONNX` golden-vector parity verification run on any Linux VM using the bundled [`training/dataset/features_v18.jvxbin`](../training/dataset/README.md) (`4.4 MB`, 64 real videos, 20-channel schema):

```bash
git clone https://github.com/iganramdani/Jumpvex.git
cd Jumpvex
pip install -r training/vm_pipeline/requirements.txt
python3 training/vm_pipeline/train_v18.py --epochs 40
python3 training/vm_pipeline/export_and_verify.py --check
```

- **Live Model (`live_causal_v18.jvxmodel`)**: `29 KB` causal MS-TCN exported to `JVX8` binary format.
- **Studio Model (`studio_temporal_v18.onnx`)**: `178 KB` bidirectional BiGRU + MS-TCN exported to ONNX Runtime Android (`1.19.2`).
- **Cross-Runtime Parity**: Automated golden-vector check (`atol <= 1e-4`, verified `< 1e-5` diff between PyTorch and JVM/Android).

---

## 5. Build from Source & Run Unit Tests

```bash
# Clone the official Jumpvex repository
git clone https://github.com/iganramdani/Jumpvex.git
cd Jumpvex

# Run AI Engine v18.1 unit tests + Heavy v18 vs v17 64-video benchmark
./gradlew testDebugUnitTest \
  --tests "com.jumpropeai.ai.*" \
  --tests "com.jumpropeai.ProV6EngineTest" \
  --tests "com.jumpropeai.benchmark.RealVideosBenchmarkTest.benchmarkHeavyV18VsV17On64RealVideos"

# Build R8-minified, arm64-v8a offline Release APK (signed with jumpvex-oss.jks)
./gradlew assembleRelease

# Build side-by-side Debug APK (com.jumpropeai.debug)
./gradlew assembleDebug
```

---

## 6. Evolution & Phone-Only Roadmap (`v3.0` → Current)

- **v3.0–v3.3:** Zero-GC `O(log N)` Vision + 100 Hz STFT Fusion, Heel-to-Toe Foot-Triangle, Shuffle Dance & Batch Video Studio.
- **v4.0–v5.0:** Touchless Hand-Raise & 5m+ Double-Clap, Pocket 100 Hz IMU Mode, Rear-Camera + Torch rPPG Heart Rate & 60s HRR, Virtual Force-Plate (`Height cm`, `GCT ms`, `RSI`), Ghost Rival Pacer, 2P Split-Screen Battle & Web Telemetry Lab.
- **v6.0–v6.1:** ART Baseline Profiles, `ThermalGovernor`, `IjrcSpeedSprintEngine` (`200 Hz` steel-wire STFT + IJRU horn + Right-Foot Judge Score), `RopeAngularVelocityEngine` & `100–420 SPM` Pacemaker.
- **v7.0–v7.1:** Dual-Tier Neural VAR, Sub-Foot Visual Rope Tracker, Pipelined Video Studio, Edge-Anchored HUD Watermark & Permanent Deterministic Signing (`jumpvex-oss.jks`).
- **v8.x (AI Engine v18.1):** Hybrid Pose Backbone (zero-copy ML Kit Fast NV21 + MediaPipe Full 9 MB GPU/CPU), `LiveCausalJvx8Core` (`JVX8`), ephemeral `StudioOnnxTemporalCore` (`ONNX`), and VM-only PyTorch pipeline replacing the legacy on-phone Termux/Rust trainer.

For formal Engineering & Governance Design Documents, see [`docs/designs/SITEMAP.md`](designs/SITEMAP.md).
