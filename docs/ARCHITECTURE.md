# Jumpvex v9.0.0 Architecture & Engineering Deep Dive

This document details the **Pure Freestyle v9.0.0** architecture, the shared 16 KB-aligned Rust Single-Source-of-Truth (`SSoT`) core (`26 JNI / 23 PyO3`), the dual-tier AI + Mini-VAR pipeline, verified Hold-Out and Redmi Note 9 (Helio G85) benchmarks, and build-from-source workflows.

---

## 1. Repository & Sub-Module Map

| Module | Stack | Highlights & Docs |
| :--- | :---: | :--- |
| **[`app/`](../app/README.md)** | Kotlin • Compose • Media3 • ONNX • JNI | **v9.0.0 Pure Freestyle**: Hybrid Pose Backbone (zero-copy ML Kit Fast NV21 + MediaPipe Full 9 MB GPU/CPU), `LiveCausalJvx9Core` (`95.3 KB`), ephemeral `StudioOnnxTemporalCore` (`2.45 MB`) + Mini-VAR (`3.92 MB` + `248.1 KB`), 5-slot `Channel` Studio, `arm64-v8a` 16 KB aligned |
| **[`rust_core/`](../rust_core/)** | Rust • JNI • PyO3 | **Shared SSoT Core (`libjumpvex_core.so`)**: DSP, 24-ch `JVF8` kinematics, and offline Viterbi temporal decoding compiled to both Android `arm64-v8a` (`26` JNI bindings) and Python (`23` PyO3 bindings) to guarantee zero training-serving skew |
| **[`training/`](../training/README.md)** | Python • PyTorch • ONNX | Reproducible PyTorch training, 4-Referee Global Teacher (`JGT`) verification, Mini-VAR calibration, and golden-vector parity pipeline |
| **[`docs/`](../docs/README.md)** | HTML5 • Canvas • Design Docs | Live **[Web Telemetry Lab](https://iganramdani.github.io/Jumpvex/)** + formal Engineering Design Documents ([`docs/designs/SITEMAP.md`](designs/SITEMAP.md)) |

---

## 2. v9.0.0 Pure Freestyle & Rust SSoT Architecture

```mermaid
flowchart LR
    CAM["Live CameraX (Zero-Copy MediaImage)<br/>& Video Studio Quick Scan (Zero-Copy NV21)"] --> T1["Tier 1: ML Kit Pose Fast (STREAM_MODE)<br/>+ LiveCausalJvx9Core (95.3 KB, 0.02-0.17 ms)"]
    VID["Video Studio Pro Precision<br/>(5-Slot Channel + <=320px Direct ARGB)"] --> T2["Tier 2: MediaPipe Pose Landmarker Full (9 MB)<br/>(Single-Thread GPU -> Auto CPU Fallback)"]
    MIC["AudioRecord / Parallel 200 Hz PCM"] --> HPSS["StftAudioEngine + NeuralAudioRopeIsolator<br/>(17-Frame HPSS EDM Stripper + 2.5s Local MAD)"]
    T1 --> SIG["KinematicSignalExtractor (24-Ch JVF8)<br/>+ Shared Rust Core (26 JNI / 23 PyO3)"]
    T2 --> SIG
    HPSS --> SIG
    SIG --> VAR["Ephemeral StudioOnnxTemporalCore (2.45 MB)<br/>+ Mini-VAR Wrist Verifier (0.9638 AUROC)<br/>+ Rust Offline Viterbi Decoder"]
    VAR --> UI["1-Tap Live Cockpit • Sticky Slow-Mo VAR Studio<br/>• Edge-Anchored Media3 HUD • Batch .ZIP Logs"]
```

### Dual-Tier Runtime Breakdown

| Tier 2: Pro Precision VAR Studio (`ONNX v20` + `Mini-VAR`) | Tier 1: Real-Time Live Cockpit (`JVX9 v22`) |
| :--- | :--- |
| **MediaPipe Full 9 MB (GPU/CPU) + 5-Slot `Channel` Pipeline** — single-thread `Delegate.GPU` with automatic CPU fallback, direct `<= 320px` YUV→ARGB + native rotation, `IdleFrameGate`, and `PoseStrideInterpolator`, followed by ephemeral `studio_ensemble_v20.onnx` (`2.45 MB`), Mini-VAR wrist-handle verification (`jgt_v13_referee2_v2.onnx`, `3.92 MB`, `0.9638` AUROC), and Rust offline Viterbi decoding (**`94.57%` Hold-Out StrictAcc, `0` FP**). | **Zero-Copy ML Kit Fast NV21 + `LiveCausalJvx9Core` (`live_causal_v22.jvxmodel`, `95.3 KB`)** — native `MediaImage` / `NV21` zero-copy feeding the 24-channel `JVF8` Rust-backed extractor for **`0.02–0.17 ms/frame`** causal inference, **`13–32 MB`** heap usage, and **`0` dropped frames** on Redmi Note 9 (Helio G85). |
| **Sub-Foot & Overhead Visual Rope Tracker (`OpticalRopeTracker`)** — zero-copy `0°/90°/180°/270°` `NV21` cable-streak detector counts physical rope passes under shoes and overhead, keeping freestyle counts accurate even on muted clips. | **200 Hz Audio DSP (`StftAudioEngine`)** — 5 ms hop STFT with 17-frame Harmonic-Percussive Source Separation (HPSS) and 2.5 s local MAD thresholding to isolate rope whips under loud music. |
| **Edge-Anchored Media3 HUD & Sticky Slow-Mo Studio** — Golden-Ratio `JV` logo across `720p/1080p/4K` & `9:16/16:9/1:1`, compact expandable `0.2x` slow-mo player, and 1-tap `.ZIP` diagnostics. | **Deterministic Signing & 16 KB Alignment** — `arm64-v8a` offline APK signed with `jumpvex-oss.jks`, 16 KB ELF page alignment for Android 15+, ART Baseline Profiles, and `ThermalGovernor` ([`SECURITY.md`](../SECURITY.md)). |

---

## 3. Verified v9.0.0 Benchmarks (Hold-Out, OOF & Redmi Note 9)

| Evaluation Scope | Configuration / Model | Key Verified Result |
| :--- | :--- | :---: |
| **26-Video Hold-Out Benchmark** | `exp-077a` + Ref2 `v3` (`shield_018`, `thr=0.65`, `lift=0.0`) | **`94.57%` StrictAcc / `0` FP** |
| **OOF-170 Pure Freestyle CV** | 24-ch `JVF8` Ensemble (`studio_ensemble_v20.onnx`) | **`82.27%` StrictAcc** |
| **Mini-VAR Ref2 `v3` (OOF-185)** | `MobileNetV3-Small` FP32 (`jgt_v13_referee2_v2.onnx`, `3.92 MB`) | **`0.9638` AUROC** |
| **Redmi Note 9 Hard Negatives** | 3/3 non-jump stress videos on physical Helio G85 | **`0` FP (3/3 clean)** |
| **Redmi Note 9 Golden Regression** | `bug_test_video.mp4` (`GT = 105`) in Pro Precision | **`105 / 105` exact parity** |
| **Redmi Note 9 Live Runtime** | `live_causal_v22.jvxmodel` (`95.3 KB`) + `RustCore: nativeLoaded=true` | **`0.02–0.17 ms/frame`, `13–32 MB` heap, `0` dropped** |

---

## 4. Training & Rust SSoT Parity Pipeline

All 24-channel `JVF8` feature extraction, multi-head PyTorch training, Mini-VAR calibration, and cross-runtime parity checks share the exact same Rust core (`rust_core/`) via PyO3 (`23` bindings) and JNI (`26` bindings):

- **Live Model (`live_causal_v22.jvxmodel`):** `95.3 KB` causal temporal model in custom `JVX9` binary format.
- **Studio Temporal Ensemble (`studio_ensemble_v20.onnx`):** `2.45 MB` bidirectional ensemble running on ONNX Runtime Android.
- **Mini-VAR Verifiers:** `jgt_v13_referee2_v2.onnx` (`3.92 MB`, `0.9638` AUROC) and `jgt_v13_referee3.onnx` (`248.1 KB`).
- **Deterministic Parity:** Automated unit & parity gates verify Rust JNI, Rust PyO3, and Kotlin/Python outputs stay locked across commits.

---

## 5. Build from Source & Run Unit Tests

```bash
# Clone the official Jumpvex repository
git clone https://github.com/iganramdani/Jumpvex.git
cd Jumpvex

# Run Rust SSoT core tests
cargo test --manifest-path rust_core/Cargo.toml

# Run Android unit tests
./gradlew testDebugUnitTest

# Build R8-minified, arm64-v8a (16 KB aligned) offline Release APK
./gradlew assembleRelease

# Build side-by-side DevRelease APK (com.jumpropeai.dev) with diagnostics
./gradlew assembleDevRelease

# Build side-by-side Debug APK (com.jumpropeai.debug)
./gradlew assembleDebug
```

---

## 6. Evolution & Phone-Only Roadmap (`v3.0` → `v9.0.0`)

- **v3.0–v5.0:** Zero-GC vision + audio fusion, touchless Hand-Raise & Double-Clap start, Pocket IMU mode, rPPG heart rate, virtual force-plate metrics, and Web Telemetry Lab.
- **v6.0–v7.1:** ART Baseline Profiles, `ThermalGovernor`, Dual-Tier Neural VAR, Sub-Foot Visual Rope Tracker, Edge-Anchored Media3 HUD Watermark, and deterministic signing (`jumpvex-oss.jks`).
- **v8.x:** Hybrid Pose Backbone (zero-copy ML Kit Fast NV21 + MediaPipe Full 9 MB GPU/CPU), ephemeral ONNX Runtime VAR, and VM PyTorch training pipeline.
- **v9.0.0 (Current — Pure Freestyle + Rust SSoT):** Full transition to **Pure Freestyle** (`24-ch JVF8`), 16 KB-aligned shared Rust core (`26 JNI / 23 PyO3`, including offline Viterbi decoding), `live_causal_v22.jvxmodel` (`95.3 KB`), `studio_ensemble_v20.onnx` (`2.45 MB`), and Mini-VAR (`0.9638` AUROC) hitting **`94.57%` StrictAcc / `0` FP** on the 26-video Hold-Out benchmark.

For formal Engineering & Governance Design Documents, see [`docs/designs/SITEMAP.md`](designs/SITEMAP.md).
