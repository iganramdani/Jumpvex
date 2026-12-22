<div align="center">

# Jumpvex Android App (`app/`)

[![Kotlin 2.0](https://img.shields.io/badge/Kotlin-2.0-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white)](../README.md)
[![Jetpack Compose](https://img.shields.io/badge/Jetpack_Compose-Material_3-2EE59D?style=for-the-badge&logo=jetpackcompose&logoColor=0D1321)](../README.md)
[![Min SDK 24](https://img.shields.io/badge/Android-7.0%2B_(API_24--35)_arm64--v8a_16KB-38BDF8?style=for-the-badge&logo=android&logoColor=0D1321)](../README.md)
[![v9.0.0 Pure Freestyle](https://img.shields.io/badge/v9.0.0-Pure_Freestyle_%2B_Rust_SSoT-2EE59D?style=for-the-badge)](../docs/ARCHITECTURE.md)

**[Back to Root Repo](../README.md)** • **[PyTorch Pipeline](../training/README.md)** • **[Web Telemetry Lab](https://iganramdani.github.io/Jumpvex/)**

</div>

---

## Module Architecture (`src/main/java/com/jumpropeai/`)

```mermaid
flowchart LR
    CAM["camera/PoseAnalyzer.kt<br/>CameraX Zero-Copy MediaImage"] --> MLK["ai/pose/MlKitFastPoseProvider.kt<br/>ML Kit Fast NV21 (Live & Quick Scan)"]
    VID["video/VideoJumpAnalyzer.kt<br/>5-Slot Channel + IdleFrameGate + StrideInterp"] --> MP["ai/pose/StudioPoseProvider.kt<br/>MediaPipe Full 9 MB (GPU -> Auto CPU)"]
    MLK --> SIG["ai/signal/KinematicSignalExtractor.kt<br/>24-Channel JVF8 + Rust JNI Core"]
    MP --> SIG
    AUD["audio/StftAudioEngine.kt<br/>200 Hz HPSS Whip Isolator"] --> SIG
    SIG --> LIVE["ai/temporal/LiveCausalJvx9Core.kt<br/>JVX9 Causal Live (95.3 KB, 0.02-0.17 ms)"]
    SIG --> ONNX["ai/temporal/StudioOnnxTemporalCore.kt<br/>ONNX Ensemble v20 + Mini-VAR + Rust Viterbi"]
    LIVE --> UI["ui/JumpRopeScreen.kt + VideoAnalyzerScreen.kt<br/>Jetpack Compose Two-Tone Cockpit"]
    ONNX --> UI
    UI --> SHARE["share/WorkoutCardRenderer.kt + VideoWatermarkExporter.kt<br/>Edge-Anchored Media3 GPU HUD"]
```

| Package | Key Files | Responsibility |
| :--- | :--- | :--- |
| **`ai/pose/`** | `PoseProvider.kt`, `PoseProviderFactory.kt`, `MlKitFastPoseProvider.kt`, `MlKitLandmarkMapper.kt`, `StudioPoseProvider.kt`, `MediaPipeLandmarkMapper.kt`, `IdleFrameGate.kt`, `PoseStrideInterpolator.kt` | **Hybrid Pose Backbone:** zero-copy ML Kit Fast (`STREAM_MODE`, `MediaImage`/`NV21`) for Live & Quick Scan; single-thread MediaPipe Full 9 MB (`Delegate.GPU` -> auto CPU fallback + native rotation) + `IdleFrameGate` + `PoseStrideInterpolator` for Pro Precision VAR. |
| **`ai/signal/` & `ai/temporal/`** | `KinematicSignalExtractor.kt`, `LiveCausalJvx9Core.kt`, `StudioOnnxTemporalCore.kt`, `TemporalCore.kt`, `RustCoreBridge.kt` | 24-channel `JVF8` torso-normalized feature extractor, Zero-GC `JVX9` Live Causal model (`95.3 KB`), ephemeral `ONNX Runtime` Pro Precision ensemble + Mini-VAR verification, and 16 KB-aligned Rust JNI SSoT (`26` bindings including offline Viterbi decoding). |
| **`ai/trick/` & `ai/`** | `TrickClassifier.kt`, `FusionEngine.kt`, `JumpDetector.kt`, `OpticalRopeTracker.kt`, `KineticTrickCoach.kt`, `PlyometricAnalyzer.kt` | Pure Freestyle trick & jump tracking, sub-foot NV21 optical rope vision, wrist-handle Mini-VAR verification, and Form Score analysis. |
| **`video/`** | `VideoJumpAnalyzer.kt`, `StudioTurboPolicy.kt` | Dual-mode Video Studio: Quick Scan (`ML Kit NV21`) and Pro Precision 5-slot `Channel` VAR (`<= 320px` direct YUV->ARGB, `IdleFrameGate`, `PoseStrideInterpolator`, ephemeral ONNX + Mini-VAR). |
| **`audio/`** | `StftAudioEngine.kt`, `NeuralAudioRopeIsolator.kt`, `PacemakerSynthesizer.kt`, `BeatSyncEngine.kt`, `DoubleClapDetector.kt` | 200 Hz 5-band STFT, 17-frame HPSS music stripper + 2.5 s local adaptive MAD, `30-300 SPM` pacemaker, and Double-Clap trigger. |
| **`debug/`** | `SessionDiagnosticLogger.kt` | Zero-GC CSV telemetry (`pose_ms`, `jvxMs`, `heapMb`, `PoseBackend`, `IdleSkipped`, `RustCore`) and persistent blackbox JSONL diagnostics. |
| **`assets/models/`** | `pose_landmarker_full.task` (`9 MB`), `live_causal_v22.jvxmodel` (`95.3 KB`), `studio_ensemble_v20.onnx` (`2.45 MB`), `jgt_v13_referee2_v2.onnx` (`3.92 MB`), `jgt_v13_referee3.onnx` (`248.1 KB`) | Offline `arm64-v8a` model assets stored uncompressed (`noCompress`: `task`, `tflite`, `onnx`, `jvxmodel`) for zero-copy `mmap`. |

---

## Verified v9.0.0 Pure Freestyle Benchmarks

| Benchmark Suite | Metric | Verified Result |
| :--- | :--- | :---: |
| **26-Video Hold-Out (`exp-077a` + Ref2 `v3` `shield_018`)** | Strict Accuracy / False Positives | **`94.57%` StrictAcc / `0` FP** |
| **OOF-170 Pure Freestyle Cross-Validation** | Strict Accuracy | **`82.27%` StrictAcc** |
| **Mini-VAR Ref2 `v3` (`MobileNetV3-Small`, `3.92 MB`)** | OOF-185 AUROC | **`0.9638` AUROC** |
| **Redmi Note 9 (Helio G85, Android 12) Live Mode** | Inference / Heap / Dropped | **`0.02–0.17 ms` / `13–32 MB` / `0` dropped** |
| **Golden Regression Clip (`bug_test_video.mp4`)** | Pro Precision vs Ground Truth | **`105 / 105` exact parity** |

---

## Deterministic Signing & Coexistence

- **Permanent OSS Keystore ([`jumpvex-oss.jks`](jumpvex-oss.jks)):** Ensures every GitHub Actions release APK is signed with the same certificate (`CN=Jumpvex Open Source`) so upgrades install directly over previous releases without package-conflict errors.
- **Side-by-Side Build Variants:**
  - `release` (`com.jumpropeai`) — R8-minified production APK.
  - `devRelease` (`com.jumpropeai.dev`) — R8-minified release-speed build with full CSV/blackbox telemetry for field verification.
  - `debug` (`com.jumpropeai.debug`) — Local development build.

---

## Build & Test Commands

```bash
# Run Android unit tests
./gradlew testDebugUnitTest

# Build R8-minified, arm64-v8a (16 KB aligned) offline Release APK
./gradlew assembleRelease

# Build side-by-side DevRelease APK (com.jumpropeai.dev) with diagnostics
./gradlew assembleDevRelease

# Build side-by-side Debug APK (com.jumpropeai.debug)
./gradlew assembleDebug
```
