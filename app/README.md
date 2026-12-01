<div align="center">

# 📱 Jumpvex Android App (`app/`)

[![Kotlin 2.0](https://img.shields.io/badge/Kotlin-2.0-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white)](../README.md)
[![Jetpack Compose](https://img.shields.io/badge/Jetpack_Compose-Material_3-2EE59D?style=for-the-badge&logo=jetpackcompose&logoColor=0D1321)](../README.md)
[![Min SDK 24](https://img.shields.io/badge/Android-7.0%2B_(API_24--35)_arm64--v8a-38BDF8?style=for-the-badge&logo=android&logoColor=0D1321)](../README.md)
[![AI Engine v18.1](https://img.shields.io/badge/AI_Engine-v18.1_Hybrid_Pose_%2B_ONNX-2EE59D?style=for-the-badge)](../docs/designs/ai_engine_v18_1_hybrid_pose_speedup.md)

**[← Back to Root Repo](../README.md)** • **[🔥 PyTorch VM Pipeline](../training/README.md)** • **[🔬 Web Telemetry Lab](../docs/README.md)**

</div>

---

## 🧭 Module Architecture (`src/main/java/com/jumpropeai/`)

```mermaid
flowchart LR
    CAM["camera/PoseAnalyzer.kt<br/>CameraX Zero-Copy MediaImage"] --> MLK["ai/pose/MlKitFastPoseProvider.kt<br/>ML Kit Fast NV21 (Live & Fast Studio)"]
    VID["video/VideoJumpAnalyzer.kt<br/>5-Slot Channel + IdleFrameGate + StrideInterp"] --> MP["ai/pose/StudioPoseProvider.kt<br/>MediaPipe Full 9 MB (GPU -> Auto CPU)"]
    MLK --> SIG["ai/signal/KinematicSignalExtractor.kt<br/>20-Channel FeatureFrame"]
    MP --> SIG
    AUD["audio/StftAudioEngine.kt<br/>200 Hz HPSS Whip Isolator"] --> SIG
    SIG --> LIVE["ai/temporal/LiveCausalJvx8Core.kt<br/>JVX8 Causal MS-TCN (Live)"]
    SIG --> ONNX["ai/temporal/StudioOnnxTemporalCore.kt<br/>Ephemeral ONNX BiGRU+MS-TCN (Heavy VAR)"]
    LIVE --> UI["ui/JumpRopeScreen.kt + VideoAnalyzerScreen.kt<br/>Jetpack Compose Two-Tone Cockpit"]
    ONNX --> UI
    UI --> SHARE["share/WorkoutCardRenderer.kt + VideoWatermarkExporter.kt<br/>Edge-Anchored Media3 GPU HUD"]
```

| Package | Key Files | Responsibility |
| :--- | :--- | :--- |
| **`ai/pose/`** | `PoseProvider.kt`, `PoseProviderFactory.kt`, `MlKitFastPoseProvider.kt`, `MlKitLandmarkMapper.kt`, `StudioPoseProvider.kt`, `MediaPipeLandmarkMapper.kt`, `IdleFrameGate.kt`, `PoseStrideInterpolator.kt` | **Hybrid Pose Backbone (v18.1)**: zero-copy ML Kit Fast (`STREAM_MODE`, `MediaImage`/`NV21`) for Live & Studio Fast; single-thread MediaPipe Full 9 MB (`Delegate.GPU` → auto CPU fallback + native rotation) + inline `IdleFrameGate` + `PoseStrideInterpolator` for Heavy VAR. |
| **`ai/signal/` & `ai/temporal/`** | `KinematicSignalExtractor.kt`, `LiveCausalJvx8Core.kt`, `StudioOnnxTemporalCore.kt`, `TemporalCore.kt` | 20-channel torso-normalized feature extractor, Zero-GC `JVX8` Live Causal MS-TCN, and ephemeral `ONNX Runtime` Bidirectional BiGRU + MS-TCN (closed cleanly under `NativeRuntimeGuard`). |
| **`ai/trick/` & `ai/`** | `TrickClassifier.kt`, `FusionEngine.kt`, `JumpDetector.kt`, `OpticalRopeTracker.kt`, `IjrcSpeedSprintEngine.kt`, `KineticTrickCoach.kt`, `PlyometricAnalyzer.kt` | 19-move trick classifier (`EB_CROSS` removed, arm-logit index 2 folded into `CRISS_CROSS`), sub-foot NV21 rope vision, IJRC speed-sprint counter, Form Score, and Shuffle footwork. |
| **`video/`** | `VideoJumpAnalyzer.kt` | Dual-mode Video Studio: zero-copy NV21 Fast Hybrid (`0.73x` on Redmi Note 9) and 5-slot `Channel` Heavy VAR (`<= 320px` direct YUV→ARGB, `IdleFrameGate`, `PoseStrideInterpolator`, early `poseProvider.close()`, ephemeral ONNX VAR). |
| **`audio/`** | `StftAudioEngine.kt`, `NeuralAudioRopeIsolator.kt`, `PacemakerSynthesizer.kt`, `BeatSyncEngine.kt`, `DoubleClapDetector.kt` | 200 Hz 5-band STFT, 17-frame HPSS music stripper + 2.5 s local adaptive MAD, `100–420 SPM` pacemaker, and Double-Clap trigger. |
| **`debug/`** | `SessionDiagnosticLogger.kt` | Zero-GC CSV telemetry (`pose_ms`, `ai_us`, `PoseBackend`, `GpuFallback`, `IdleSkipped`, `RealtimeFactor`) and persistent crash logs. |
| **`assets/models/`** | `pose_landmarker_full.task` (9 MB), `live_causal_v18.jvxmodel` (29 KB), `studio_temporal_v18.onnx` (178 KB) | Offline `arm64-v8a` model assets stored uncompressed (`noCompress`: `task`, `tflite`, `onnx`, `jvxmodel`) for zero-copy `mmap`. |

---

## 📊 Heavy VAR v18 vs v17 Benchmark (64 Real Videos, `3,767` Jumps)

| Engine Tier | Detected | Volume Accuracy | Strict Accuracy | IJRC Subset | AI CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Heavy v18 (`LiveCausalJvx8Core` + `StudioOnnxTemporalCore`)** | **`3,752`** | **`99.60%`** | **`90.26%`** | **`97.50%`** | **`56.7 µs/frame` (-23.5%)** |
| Heavy v17 (`NeuralVarEngine` `var_bitemporal_v7.jvxmodel`) | `3,805` | `98.99%` | `90.39%` | `97.50%` | `74.1 µs/frame` |

---

## 🔐 Deterministic Signing & Coexistence

- **Permanent OSS Keystore ([`jumpvex-oss.jks`](jumpvex-oss.jks)):** Ensures every GitHub Actions release APK is signed with the same certificate (`CN=Jumpvex Open Source`) so upgrades install directly over previous releases without package-conflict errors.
- **Side-by-Side Debug Builds:** `debug` builds use `applicationIdSuffix = ".debug"` (`com.jumpropeai.debug`).

---

## 🛠️ Build & Test Commands

```bash
# Run AI Engine v18.1 unit tests + Heavy v18 vs v17 64-video benchmark
./gradlew testDebugUnitTest --tests "com.jumpropeai.ai.*" --tests "com.jumpropeai.ProV6EngineTest" --tests "com.jumpropeai.benchmark.RealVideosBenchmarkTest.benchmarkHeavyV18VsV17On64RealVideos"

# Build R8-minified, arm64-v8a offline Release APK
./gradlew assembleRelease

# Build side-by-side Debug APK (com.jumpropeai.debug)
./gradlew assembleDebug
```
