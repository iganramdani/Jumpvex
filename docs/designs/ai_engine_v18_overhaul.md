# Jumpvex AI Engine v18 Overhaul — Design Document

* **Author:** iganramdani
* **Date:** 2026-12-01
* **Status:** Approved (Sections 5.2 and 6.1 amended by [AI Engine v18.1 Hybrid Pose & Studio Speedup](./ai_engine_v18_1_hybrid_pose_speedup.md))

---

## 1. The Problem

Jumpvex's current AI Engine (v17) fails to meet target IJRC step-counting accuracy (`≤ 0.5%` error) on **IJRC Fast Speed Sprints** and delivers unreliable **Trick Recognition**, while accumulating structural debt that makes incremental fixes brittle:

1. **Weak IJRC Fast Speed Accuracy and Live/Studio Divergence:**
   * `IjrcSpeedSprintEngine.kt` is offline-only (`analyzeOfflineSession`) and is never invoked during Live Camera sessions (`JumpRopeViewModel.kt`). Live speed sprints fall back to `JumpDetector`'s bent-over front-view heuristic and `FusionEngine`'s 100 Hz audio loop—and `JumpRopeViewModel.kt` starves `CausalJumpTcnLite` (the Live tier of `NeuralVarEngine`) of audio snapshots on ~90% of frames.
   * Even in Video Studio, `IjrcSpeedSprintEngine.kt` hardcodes a 30-second-only buzzer detector (`lastTs < 28_500L`), clips elite sprint bursts via `minRefractoryMs = 127L/140L`, applies zero landmark confidence filtering, uses naive even/odd parity (`i % 2 == 0`) instead of tracking right-foot strikes, and retroactively wipes streaming metrics and trick counts when triggered.
   * On Xiaomi Redmi Note 9 (MediaTek Helio G85, Android 12), Live Camera `PoseAnalyzer.kt` drops to ~15 FPS under `ThermalGovernor` Eco throttling—falling below the Nyquist frequency for 5.5–6.5 steps/sec IJRC sprints.
2. **Broken and Unverified Trick Recognition:**
   * `KineticTrickCoach.kt` (943 LOC) relies entirely on hand-tuned single-frame/windowed geometric rules with concrete defects: `EB_CROSS` checks unnormalized pixel `z` (`abs(lWrist.z - rWrist.z) > 0.25f`), misclassifying front-facing `CRISS_CROSS` jumps; `isCrissCrossNow` bypasses its 2-frame debounce via `||`; consecutive `DOUBLE_UNDER` jumps degrade back to `REGULAR` after 4–5 reps because `rollingJumpAmp` adapts upward; and 5 declared `KineticMove` enum values have zero detection code.
   * All upper-body trick rules fail outside strict front-facing camera angles (`shoulderSpan / torsoH >= 0.40f`).
3. **ML Kit Pose Bottleneck and Fragmented Engine Sprawl:**
   * ML Kit Pose (`18.0.0-beta5`) is frozen in beta, hardcoded in both `PoseAnalyzer.kt` and `VideoJumpAnalyzer.kt`, and dominates CPU/GC overhead on Helio G85 (164 individual GC pauses per video in Heavy VAR).
   * Four overlapping counting engines (`JumpDetector`, `FusionEngine`, `IjrcSpeedSprintEngine`, `NeuralVarEngine`) duplicate kinematic feature extraction 4× and override each other with ad-hoc heuristics.
4. **Split Training and CI Blind Spots:**
   * Maintaining on-phone Termux training (`training/termux_train.sh` and `training/rust_trainer/`) constrains model architecture and tooling, while `RealVideosBenchmarkTest` silently skips all 64 videos on GitHub Actions CI (`Assume.assumeTrue`) and has zero regression gates for IJRC Speed or Trick accuracy.

### Domain Glossary
* **IJRC / IJRU:** International Jump Rope Union (formerly IJRC). Official speed-sprint judging counts each right-foot strike (`rightFootJudgeScore`); `totalAlternatingSteps = rightFootJudgeScore × 2` (adjusted on trips). Legacy `IJRU_` prefixes are retained in `SessionMode` enums for backward compatibility.
* **VAR (Video Assistant Referee):** Jumpvex's offline Video Studio verification pass using heavier pose and bidirectional temporal inference.
* **VolAcc (Volume Accuracy):** `1 - |sum(detected) - sum(groundTruth)| / sum(groundTruth)` across the benchmark set; an **outlier video** is defined as `|detected - groundTruth| >= 12` (v17 has 9 outliers across 64 videos).
* **HPSS:** Harmonic-Percussive Source Separation, used in `NeuralAudioRopeIsolator` to isolate transient rope-whip/foot-slap percussive impulses from background music.

---

## 2. Overview

AI Engine v18 replaces the fragmented v17 counting and trick stack with a **single, unified, dual-tier offline engine** (`AiEngineSession`) built on a foot-capable pose backbone and trained exclusively on a Linux VM using the 64-video benchmark plus dedicated IJRC Speed videos from Google Drive.

* **Live Camera Tier (`LIVE_REALTIME`):** Runs a fast, thermally sustainable pose backbone on Redmi Note 9 (Helio G85, `arm64-v8a`) paired with pure-Kotlin causal temporal inference (`JVX8`), 200 Hz audio-visual phase locking, and lightweight knee-to-ankle optical-flow energy so regular skipping, core tricks, and IJRC Speed Sprints operate live.
* **Video Studio Tier (`STUDIO_MAX_ACCURACY`):** Runs a high-precision offline pose backbone (ephemerally loaded per analysis job), native 60 FPS video decoding where source footage allows, knee-to-ankle optical-flow energy, and ephemeral ONNX Runtime bidirectional temporal inference to target `≤ 0.5%` IJRC step error and Tier-A trick accuracy.
* **VM-Only Training & CI Benchmark Pipeline:** Retires on-phone Termux training in favor of a deterministic VM Python/PyTorch pipeline that extracts versioned pose/audio/optical-flow caches, trains temporal counting and trick heads, exports self-describing versioned models (`JVX8` + `ONNX`), and gates releases via CI-enforced JVM benchmarks.

---

## 3. Goals

1. **Pose Backbone Upgrade (Offline, `arm64-v8a` Only):**
   * Replace ML Kit Pose with a backend-agnostic `PoseProvider` defaulting to **MediaPipe Pose Landmarker** (`Lite` on XNNPACK CPU for Live Camera; `Heavy` for Video Studio), preserving 33-landmark foot-triangle (`HEEL`, `FOOT_INDEX`) and 3D `z` support.
   * Benchmark **RTMPose-Halpe26** on the VM against Google Drive IJRC Speed videos as an eligible Tier-2 Video Studio backbone if it beats MediaPipe Heavy by `≥ 0.3%` IJRC step accuracy on bent-over/side-view sprints.
   * Drop `armeabi-v7a` (`arm64-v8a` only); APK size up to **1 GB** is permitted to avoid compromising model precision.
2. **IJRC Fast Speed Sprint Accuracy (Live + Video Studio):**
   * Support **both Live Camera and Video Studio** for **30s Speed Sprint**, **180s Endurance Sprint**, and untrimmed/practice sprints.
   * Target **`≤ 0.5%` error** on `rightFootJudgeScore` and `totalAlternatingSteps` (≈ `±0–1 step` on a 30s sprint) across the Google Drive IJRC benchmark set when audio is present (with active SNR warning and diagnostic flagging when live audio is muted/noisy and 30 FPS vision hits the Nyquist ceiling).
   * Replace binary 15 FPS Eco throttling during IJRC Live sessions with tiered modality shedding, and preserve native 60 FPS decode in Video Studio.
3. **Trick Recognition Overhaul (Tier-A Core Set):**
   * Fix all concrete kinematic defects in `KineticTrickCoach` (`EB_CROSS` Z-normalization, single-frame criss-cross bypass, `DOUBLE_UNDER` amplitude drift, 60 FPS ring-buffer overflow, incomplete `reset()`).
   * Deliver accurate recognition across the **Tier-A core set (10 tricks)**: `REGULAR`, `BOXER_STEP`, `CRISS_CROSS`, `DOUBLE_UNDER`, `TRIPLE_UNDER`, `HIGH_KNEES`, `SIDE_SWING`, `HEEL_TOE`, `SKIERS`, and `TOAD` via fixed kinematic priors + a VM-trained temporal primitive head (retaining `EB_CROSS` as a kinematic disambiguator when `hasWorld3D == true`).
   * Hide the 5 unimplemented `KineticMove` values from active classification while keeping persisted `WorkoutSqliteStore` history backward-compatible.
4. **Unified Architecture & Telemetry:**
   * Collapse the 4 competing counting pipelines into one `AiEngineSession` orchestrator (`PoseProvider` → `SignalExtractor` → `TemporalCore` → `ModeDecoder` + `TrickClassifier`). Keep all signal extraction, Live `JVX8` temporal inference, mode decoding, and trick classification in pure, JNI-free, JVM-testable Kotlin, isolating ONNX Runtime JNI strictly to ephemeral Video Studio sessions.
   * Upgrade `SessionDiagnosticLogger` with `pose_ms`, `engine_us`, `pose_backend`, dropped frames, IJRC provenance, and trick confidence forensics.
5. **VM-Only Training & Enforced CI Benchmarks:**
   * Remove on-phone Termux training (`training/termux_train.sh`, `training/rust_trainer/`).
   * Establish a reproducible VM pipeline (Drive ingest → pose/audio/optical-flow extraction → training → golden-vector export → CI benchmark gate) covering General Jump (`VolAcc ≥ 99.5%`, `≤ 2` outliers), IJRC Speed (`≤ 0.5%` error), and Tier-A Tricks (`Macro-F1 ≥ 0.85` on VM-labeled clips).

---

## 4. Non-Goals

* **General App UX/UI & Graphics Redesign:** Deferred to a separate design phase. Only minimal existing HUD/telemetry hooks needed to display v18 engine outputs are in scope.
* **On-Phone / Termux Model Training:** Removed; all training runs on the Linux VM.
* **Cloud Inference or External Wearables:** Inference remains 100% offline on-device using only the phone camera and microphone.
* **32-bit `armeabi-v7a` Support:** Dropped in favor of `arm64-v8a`.
* **Unlabeled 20-Class Flat Neural Trick Classifier:** Deferred for the 5 unimplemented moves (`BACKWARD_SKIP`, `BELL_JUMP`, `SPIN_360`, `SHUFFLE_POLLY_POCKET`, `SHUFFLE_KICK_BALL_CHANGE`) until labeled training videos exist.

---

## 5. Technical Plan

### 5.1 High-Level Unified 5-Layer Architecture

AI Engine v18 collapses the four overlapping v17 counters (`JumpDetector`, `FusionEngine`, `IjrcSpeedSprintEngine`, `NeuralVarEngine`) into a single shared 5-layer pipeline orchestrated by `AiEngineSession`. Both Live Camera (`JumpRopeViewModel`) and Video Studio (`VideoJumpAnalyzer`) consume the same `AiEngineSession` interface, parameterized by `ExecutionTier` (`LIVE_REALTIME` vs. `STUDIO_MAX_ACCURACY`) and `SessionMode` (`AUTO`, `IJRU_SPEED_30S`, `IJRU_ENDURANCE_180S`, `FREESTYLE`, `SHUFFLE` — retaining the legacy `IJRU_` enum prefix from `WorkoutMode.kt` for compatibility).

```mermaid
flowchart TD
    subgraph L0["Layer 0: Platform Inputs"]
        CAM["Live CameraX (30 FPS) + AudioRecord (200 Hz)"]
        VID["Video Studio MediaCodec (Native 30/60 FPS) + MediaExtractor (200 Hz)"]
    end

    subgraph L1["Layer 1: PoseProvider (Mutually Exclusive Tiers)"]
        MP_LIVE["Live: MediaPipe Lite (XNNPACK CPU, 33-pt + 3D z)"]
        STUDIO_POSE["Studio (Ephemeral): MediaPipe Heavy OR ONNX RTMPose-Halpe26"]
    end

    subgraph L2["Layer 2: Unified SignalExtractor (Pure Kotlin, Zero-GC)"]
        KIN["KinematicSignalExtractor (Canonical Pose, Torso/Leg Scale, Foot Triangle)"]
        AUD["AudioSpectralExtractor (Reuse NeuralAudioRopeIsolator HPSS + 2.5s Local MAD)"]
        OPT["OpticalRopeTracker (Extended: Knee-to-Ankle 1D Luma Energy + Sub-Foot Rope)"]
        FF["FeatureFrame Bus (CLOCK_MONOTONIC Aligned)"]
    end

    subgraph L3["Layer 3: TemporalCore (Hybrid Ephemeral Runtime)"]
        JVX8["Live Tier: Pure-Kotlin JVX8 Causal MS-TCN (<100 µs/frame, Zero-JNI)"]
        ONNX["Studio Tier (Sequential Ephemeral): ONNX Runtime Chunked BiGRU / Bi-MS-TCN"]
        TOUT["TemporalOutput Bus"]
    end

    subgraph L4["Layer 4: ModeDecoders & TrickClassifier (Pure Kotlin)"]
        STD["StandardSkipDecoder (Regular / Freestyle / Shuffle)"]
        IJRC["IjrcSprintDecoder (AV Phase Lock + Optical-Flow Cadence + Right-Foot Parity)"]
        TRICK["Tier-A TrickClassifier (Fixed Kinematic Priors + Factorized Primitive Head)"]
    end

    subgraph L5["Layer 5: Outputs & Forensics"]
        OUT["SessionEvents (Step, Jump, Trick, Trip, Plyometric, RopeVelocity)"]
        LOG["SessionDiagnosticLogger (pose_ms, engine_us, IJRC/Trick Forensics)"]
    end

    CAM --> MP_LIVE
    VID --> STUDIO_POSE
    MP_LIVE --> KIN
    STUDIO_POSE --> KIN
    KIN -->|"ROI Box"| OPT
    CAM --> AUD
    VID --> AUD
    CAM --> OPT
    VID --> OPT
    KIN --> FF
    AUD --> FF
    OPT --> FF
    FF -->|"LIVE_REALTIME"| JVX8
    FF -->|"STUDIO_MAX_ACCURACY"| ONNX
    JVX8 --> TOUT
    ONNX --> TOUT
    TOUT --> STD
    TOUT --> IJRC
    TOUT --> TRICK
    STD --> OUT
    IJRC --> OUT
    TRICK --> OUT
    OUT --> LOG
```

**Core Orchestration & Threading Contracts:**
* **`NativeRuntimeGuard` Exclusivity Lock:** Process-wide native exclusivity is enforced at the native runtime resource manager (`PoseProvider` / `StudioOnnxTemporalCore`) rather than on `AiEngineSession`. This keeps `AiEngineSession` a lightweight, multi-instance pure-Kotlin orchestrator (allowing 2-player `SplitBattleArenaEngine` to run two concurrent `AiEngineSession` instances) while guaranteeing Live MediaPipe and Studio ONNX native buffers never coexist.
* **Thread Confinement & Cancellation:** `PoseProvider.detect()` is confined to a single dedicated inference thread; `AudioRecord` writes to a lock-free 200 Hz ring buffer read by the CameraX analyzer thread; Video Studio jobs accept a cooperative `CancellationSignal` checked per frame/chunk.

### 5.2 Layer 1: `PoseProvider` Abstraction, Thermal Shedding & Studio Lifecycle

ML Kit Pose (`pose-detection`, `pose-detection-accurate`) is removed and replaced by a single `PoseProvider` contract:

```kotlin
enum class ExecutionTier { LIVE_REALTIME, STUDIO_MAX_ACCURACY }

data class PoseCapabilities(
    val hasFootTriangle: Boolean, // LEFT/RIGHT_HEEL + LEFT/RIGHT_FOOT_INDEX
    val hasWorld3D: Boolean,      // torsoNormalizedZ populated
    val maxFpsTarget: Int,
    val backendName: String
)

// Zero-copy frame input carrying both Y-plane luma (for OpticalRopeTracker) and RGB view (for Pose)
interface FrameInput {
    val timestampNs: Long // CLOCK_MONOTONIC
    val width: Int
    val height: Int
    val rotationDegrees: Int
}

interface PoseProvider : AutoCloseable {
    val capabilities: PoseCapabilities
    fun detect(frame: FrameInput): PoseFrame
}
```

* **Canonical `PoseFrame` & `hasWorld3D == false` Contract:**
  * Every `PoseProvider` populates upright pixel `(x, y)` coordinates `[0..imageWidth] x [0..imageHeight]` (preserving `PoseOverlay` and `OpticalRopeTracker` compatibility), `normalizedX`/`normalizedY` (`[0..1]`), and a single canonical depth field **`torsoNormalizedZ`** (`rawZ / max(torsoScale, MIN_TORSO_PX)`), eliminating `NaN`/`Inf` blow-ups on crouched athletes.
  * **Capability Degradation (`RTMPose-Halpe26`):** Required keypoints for all backends are the 17 body + foot landmarks (`NOSE`, shoulders, elbows, wrists, hips, knees, ankles, heels, toes). If `RTMPose-Halpe26` wins the Studio VM benchmark (`hasWorld3D == false`), `torsoNormalizedZ` is masked to `0f`, `KinematicSignalExtractor` zeros the Z-depth feature channel, and `TrickClassifier` disables Z-dependent `EB_CROSS` disambiguation while retaining full 2D geometry and temporal primitive classification.
* **Live Camera Tier (`MediaPipeLivePoseProvider` — ≤33.3 ms Budget):**
  * Uses `com.google.mediapipe:tasks-vision` (`pose_landmarker_lite.task`, ~5.5 MB) with `Delegate.CPU` (XNNPACK 4 threads) on `arm64-v8a`. Estimated per-stage budget on Redmi Note 9 (Helio G85, to be verified on-device): MediaPipe Lite `~18–26 ms` + zero-copy Y-plane optical-flow ROI `~0.2 ms` + 200 Hz audio DSP `~0.5 ms` + Kotlin `JVX8` & decoders `< 0.5 ms` (total `~19–28 ms` within 33.3 ms).
  * **Tiered Modality Shedding (180s Live IJRC Thermal Control):** Rather than disabling `ThermalGovernor` outright, under `WARM`/`HOT` thermal pressure during 180s Live IJRC sprints, the engine sheds non-critical consumers in order: (1) pause skeleton overlay UI redraws; (2) if thermal pressure persists, decimate *only* MediaPipe Pose to 15 FPS for posture/parity anchoring while keeping 30 FPS `OpticalRopeTracker` and 200 Hz `AudioSpectralExtractor` at full rate.
* **Video Studio Tier (`StudioPoseProvider` — Bounded Wall-Clock & Sequential Lifecycle):**
  * **Pass-0 Activity Pre-Scan (<2s for 180s video):** Runs 200 Hz audio + 1D optical-flow energy scan first to skip Heavy Pose on idle setup/cooldown intervals.
  * **Baseline Single-Pass & SLA Budget Rule (`≤ 3×` Duration on Helio G85):** Baseline Studio runs `MediaPipe Pose Landmarker Heavy` single-pass (using MediaPipe's built-in BlazePose ROI tracker and native multi-pose check). On 60 FPS videos, if on-device MediaPipe Heavy exceeds `50 ms/frame` on Helio G85, Studio automatically strides Heavy Pose to **30 FPS** (or selects `MediaPipe Full`) while retaining **60 FPS optical-flow + 200 Hz audio** at full rate so 180s videos stay within `≤ 3×` wall-clock duration.
  * **Post-Benchmark Contingency (`RTMPose-Halpe26`):** `OnnxRtmPoseHalpe26Provider` (paired with a lightweight person detector + sparse 5–10 FPS Kalman ROI tracker) is gated as post-benchmark contingency work and is implemented only if `extract_poses.py` proves MediaPipe Heavy loses by `≥ 0.3%` IJRC accuracy on the Google Drive IJRC videos.
  * **Strict Sequential Native Lifecycle:** Video Studio runs `StudioPoseProvider` to completion over active segments, retains the compact `FeatureFrame` array (~1–2 MB for 10,800 frames) in Kotlin heap, calls **`StudioPoseProvider.close()`** to release all pose buffers and thread pools, and *only then* opens and runs `StudioOnnxTemporalCore` (closing it immediately afterward).
* **Build, ABI & Native Packaging (`app/build.gradle.kts`):**
  * `arm64-v8a` only (dropping `armeabi-v7a`); shared Gradle version property `onnxRuntimeVersion` binding `onnxruntime-android` and JVM `onnxruntime` to the exact same version; `packaging.jniLibs` `pickFirsts += "**/libc++_shared.so"`; uncompressed asset rules for `.task`, `.onnx`, and `.jvxmodel`; R8 keep rules for MediaPipe and ONNX JNI.

### 5.3 Layer 2: Unified `SignalExtractor` (Extending Existing Pure-Kotlin Modules)

Replaces the 4× duplicated feature extraction across v17 engines while reusing proven zero-GC modules:

1. **`KinematicSignalExtractor` (Pure Kotlin, Zero-GC):**
   * Computes canonical `FeatureFrame` records with distal landmark confidence gating (`>= 0.40f`, linear interpolation on single-frame dropouts), foot-triangle pitch/yaw (`HEEL`–`FOOT_INDEX`), knee-flexion `Δθ_knee` (reusing existing `jointAngleRad()`), camera yaw (`shoulderSpan / torsoH`), and clamped `torsoScale` / `legScale`.
2. **Audio DSP (Extending `NeuralAudioRopeIsolator.kt` & Decoupling `StftAudioEngine.kt`):**
   * Decouples Android `AudioRecord` capture from the existing 256-point Radix-2 STFT helper in `StftAudioEngine.kt` and extends pure-Kotlin `NeuralAudioRopeIsolator.kt` (200 Hz 17-frame HPSS, ~40 ms causal lookahead in Live) with a 2.5s sliding local adaptive MAD window so crowd/music shifts mid-sprint do not degrade peak sensitivity.
   * Fixes Live Audio Starvation in `JumpRopeViewModel.kt` by passing the continuous 200 Hz ring-buffer snapshot on every frame.
   * **AV Clock Alignment:** Joins 200 Hz audio frames and 30/60 FPS video frames into `FeatureFrame` using a shared `CLOCK_MONOTONIC` / `AudioTimestamp` clock domain with calibrated per-device AV offset compensation.
3. **Optical-Flow ROI (Extending `OpticalRopeTracker.kt`):**
   * Extends existing zero-copy NV21 `OpticalRopeTracker.kt` (`< 180 µs/frame`) with a vertical 1D knee-to-ankle luma-difference energy channel gated by background ego-motion subtraction (rejecting handheld camera shake). Preserves periodic vertical motion signal at the step cadence even when 30 FPS shutter blur smears discrete ankles or causes L↔R ankle swaps.

### 5.4 Layer 3: Hybrid Ephemeral `TemporalCore` (`JVX8` Live + `ONNX` Studio)

Both tiers implement a clean split interface accommodating streaming vs. batch execution:

```kotlin
interface TemporalCore : AutoCloseable {
    fun step(feature: FeatureFrame): TemporalOutput?          // Used by Live (causal streaming)
    fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> // Used by Studio (bidirectional batch)
}
```

Both emit the same `TemporalOutput` per frame: `pJump`, `pLeftStep`, `pRightStep`, `pActive`, `pTrip`, plus factorized trick primitive logits (`armTopology[4]`, `legPattern[7]`, `ropeMult[3]`).

* **Live Tier — Pure-Kotlin `JVX8` Engine (`LiveCausalJvx8Core`):**
  * Self-describing `JVX8` binary header (`magic`, `schemaVersion`, SHA-256 `featureChannelHash`, `inChannels`, `outHeads`, normalization stats, `trickLabelTable`) running a Causal Dilated MS-TCN (`< 100 µs/frame`, zero JNI, zero GC).
  * **Test Fail-Loud vs. Production Fault Handling:** Throws on schema/load mismatch in `BuildConfig.DEBUG` and JVM unit tests. In production release builds, logs explicit model load failure (`model_id`, `schema_hash`, `error_reason`), sets a degraded-engine flag, and falls back to deterministic kinematic + 200 Hz audio decoding so the workout does not crash.
* **Video Studio Tier — Sequential Ephemeral `ONNX Runtime` (`StudioOnnxTemporalCore`):**
  * Opened only after `StudioPoseProvider.close()`, with bounded `intraOpNumThreads` and memory-arena shrink enabled.
  * **Chunked Overlap-Add Inference:** Runs `studio_temporal_v18.onnx` (BiGRU + Multi-Scale Dilated TCN + Trick Primitive Head) in fixed 30-second windows with 2-second overlap (`O(1)` bounded peak RAM regardless of 180s or longer clip duration).
  * **JVM Temporal-Core Parity:** Uses the exact same ONNX Runtime version via desktop JVM `testImplementation` in `./gradlew testDebugUnitTest` against pre-extracted feature caches.
  * **Per-Tier Golden-Vector Guard:** `golden_vectors_v18.json` verifies `FeatureFrame` channel parity plus `PyTorch_Live == Kotlin_JVX8` and `PyTorch_Studio == JVM_ONNX` (`atol <= 1e-4`).

### 5.5 Layer 4: Unified `IjrcSprintDecoder` & Tier-A `TrickClassifier`

1. **`IjrcSprintDecoder` (Live & Video Studio — Target `≤ 0.5%` Error):**
   * **Flexible Duration & Buzzer Anchoring:** Removes the 30s-only gate. Supports `30s` Speed, `180s` Endurance, and untrimmed practice clips. Competition buzzer detection uses narrowband horn spectral templates (rejecting gym whistles) to lock a 30,000 ms or 180,000 ms scoring window, falling back to kinematic sprint-onset detection when no buzzer is present.
   * **Uncapped Cadence & Acoustic Disambiguation:** Lowers alternating-step refractory to `95 ms` (up to ~630 SPM) while applying per-event whip-vs-slap pulse clustering (merging intra-step acoustic doublets within 40–75 ms) so lowering the refractory does not cause acoustic double-counting. Video Studio preserves native `≥ 50 FPS` (60 FPS) decoding.
   * **Phase-Locked Counting & Explicit Right-Foot Parity:** Fuses 200 Hz HPSS audio transients, knee-to-ankle optical-flow cadence, and `TemporalCore` (`pLeftStep`, `pRightStep`). Replaces naive `i % 2 == 0` parity with explicit left/right leg phase attribution anchored by confidence-filtered knee/ankle velocity and trip-reset resynchronization.
   * **Degraded-Audio Mitigation:** Performs a pre-sprint ambient SNR check; if live audio is muted or SNR is too low during 30 FPS Live IJRC, surfaces a HUD warning, logs `AUDIO_DEGRADED_NYQUIST_RISK`, and falls back to optical-flow + pose cadence.
   * **Zero Retroactive State Wipes:** Runs as the active `ModeDecoder` inside `AiEngineSession` (eliminating `VideoJumpAnalyzer`'s destructive post-pass overwrites).

2. **`TrickClassifier` (Tier-A 10-Trick Set + Kinematic Bug Fixes):**
   * Fixes all 6 concrete kinematic bugs from `KineticTrickCoach` (torso-normalized `EB_CROSS` Z-check gated on `hasWorld3D`, `&&` criss-cross debounce, frozen `rollingJumpAmp` during consecutive `DOUBLE_UNDER`/`TRIPLE_UNDER`, 128-frame time-indexed ring buffer for 60 FPS, 45° diagonal angle support, arm-under-leg `TOAD` geometry, complete `reset()`).
   * Composes `TemporalCore` primitive probabilities (`Arm Topology` × `Leg/Foot Pattern` × `Rope Multiplicity`) with deterministic physics priors (flight time + 200 Hz audio burst count + sub-foot rope passes) to classify the 10 Tier-A tricks (`REGULAR`, `BOXER_STEP`, `CRISS_CROSS`, `DOUBLE_UNDER`, `TRIPLE_UNDER`, `HIGH_KNEES`, `SIDE_SWING`, `HEEL_TOE`, `SKIERS`, `TOAD`), plus `EB_CROSS` as a 3D-gated disambiguator.
   * Hides the 5 unimplemented `KineticMove` values from active output while preserving SQLite enum compatibility at the persistence boundary.

### 5.6 Layer 5: On-Device `SessionEvents`, Legacy Consumers & Forensics Telemetry

* **`SessionEvents` Contract:** `AiEngineSession` emits a typed event stream (`StepEvent`, `JumpEvent`, `TrickEvent`, `TripEvent`) consumed independently by `FormCoach`, `TripAutopsy`, `ComboTracker`, `PlyometricAnalyzer` (virtual force-plate height/GCT/RSI), and `RopeAngularVelocityEngine` (telemetry series). `SplitBattleArenaEngine` (2-player battle mode) migrates from instantiating two `JumpDetector`s to two lightweight `AiEngineSession(LIVE_REALTIME, StandardSkipDecoder)` instances.
* **`SessionDiagnosticLogger` (`com.jumpropeai.debug`):** Splits `ai_us` into `pose_ms` and `engine_us`; logs `pose_backend`, `tier`, `dropped_frames`, `thermal_tier`, `ankle_conf`, `foot_conf`, `ijrc_state`, `step_source` (`VISION`/`AUDIO`/`FUSED`), `buzzer_window_ms`, `trick_top1/top2` confidences, and explicit model load/schema status; adds a debug-only toggle exporting `poses_v18/*.tsv` streams for VM ingestion.

### 5.7 Offline VM Training Pipeline & CI Benchmark Boundary

* **Retire On-Phone Training:** Delete `training/termux_train.sh` and `training/rust_trainer/`.
* **Deterministic VM CLI (`training/vm_pipeline/` on Linux VM / remote 6-core 16 GB host):**
  1. `sync_drive.py`: Pulls raw 64 benchmark MP4s + Google Drive IJRC Speed videos (`JumpRope Test`, `Debug Jumprope`) via `gdrive readonly`, validating checksums and athlete-group IDs.
  2. `extract_poses.py`: Runs `MediaPipe Lite`, `MediaPipe Heavy`, and candidate `RTMPose-Halpe26` (preserving native 60 FPS), extracting poses, 200 Hz audio features, and 1D optical-flow scalars into versioned caches (`poses_v18_live/`, `poses_v18_studio/`, and compact **`features_v18.jvxbin`**, ~5–10 MB). Emits a comparative IJRC report selecting the Studio pose winner (`RTMPose-Halpe26` only if it beats MediaPipe Heavy by `≥ 0.3%` IJRC accuracy).
  3. `train_v18.py` (PyTorch): Trains multi-task Live Causal MS-TCN (`JVX8`) and Studio Bidirectional BiGRU/MS-TCN (`ONNX`) with athlete-grouped train/val splits.
  4. `export_and_verify.py`: Exports `live_causal_v18.jvxmodel`, `studio_temporal_v18.onnx`, and `golden_vectors_v18.json`.
* **Git vs. VM Data Boundary & CI Gates (`RealVideosBenchmarkTest`):**
  * Raw MP4s and large per-frame TSVs remain on Google Drive / VM. Only compact `training/dataset/features_v18.jvxbin` (~5–10 MB, containing serialized pose + 200 Hz audio + 1D optical-flow scalars), `training/dataset/manifest_v18.tsv`, and compact `app/src/main/assets/models/studio_temporal_v18.onnx` (~1–5 MB) + `live_causal_v18.jvxmodel` (<100 KB) are committed directly to Git so GitHub Actions `ubuntu-latest` runs `RealVideosBenchmarkTest` unskipped in <30s with zero Drive credentials. Large `.task` pose models (`pose_landmarker_lite.task`, `pose_landmarker_heavy.task`) are tracked via **Git LFS** (`.gitattributes` + `lfs: true` in `.github/workflows/release.yml`).
  * **Three Independent CI Gates:** General Jump (`VolAcc ≥ 99.5%`, `≤ 2` outliers), IJRC Speed (`≤ 0.5%` error on Google Drive IJRC clips), and Tier-A Tricks (`Macro-F1 ≥ 0.85` on VM-labeled Tier-A classes meeting a minimum of `≥ 30` labeled reps across `≥ 3` athletes in `manifest_v18.tsv`; kinematic unit-test regression gate enforced immediately from Milestone 1).
  * **Staged Milestones (Isolating Blast Radius):** M1 = VM pipeline + MediaPipe `PoseProvider` + `JVX8` General Jump (`≥ 99.5%`); M2 = Unified `IjrcSprintDecoder` + Live audio fix (`≤ 0.5%`); M3 = `TrickClassifier` bug fixes + labeled Tier-A head (`Macro-F1 ≥ 0.85`).

---

## 6. Alternatives Considered

### 6.1 Pose Backbone Alternatives
1. **MoveNet (Lightning / Thunder) or YOLO11-Pose (COCO-17):**
   * *Rejected:* Standard COCO-17 pose models omit `LEFT/RIGHT_HEEL`, `LEFT/RIGHT_FOOT_INDEX`, and 3D `z` coordinates. Dropping foot-triangle landmarks breaks `HEEL_TOE`, `BOXER_STEP`, Shuffle footwork geometry, and sub-foot rope ROI anchoring in `OpticalRopeTracker`. YOLO11-Pose also lacks BlazePose's built-in ROI tracker and runs an estimated ~45–90 ms/frame on Helio G85 CPU, violating the Live Camera latency budget.
2. **RTMPose-Halpe26 / WholeBody as the Live Camera Tier-1 Backbone:**
   * *Rejected:* Top-down RTMPose requires a separate person detector + crop/warp pass, adds native ONNX memory overhead on 3–4 GB Helio G85 devices, and lacks native 3D `z`. RTMPose-Halpe26 is evaluated strictly as a conditional Tier-2 Video Studio candidate on the VM.
3. **Keeping ML Kit Pose (`18.0.0-beta5`) and Tuning Downstream Heuristics Only:**
   * *Rejected:* ML Kit Pose is frozen in beta, causes 164 individual GC pauses per video in Video Studio Heavy VAR on Redmi Note 9, and exhibits distal ankle/wrist jitter during fast IJRC sprints and tricks.

### 6.2 On-Device Temporal & Trick Runtime Alternatives
1. **LiteRT / TFLite for Temporal & Trick Models:**
   * *Rejected:* Android LiteRT `.tflite` execution cannot run natively inside plain JVM unit tests (`./gradlew testDebugUnitTest`), severing fast CI regression coverage over the benchmark dataset unless an Android emulator or custom JNI harness is maintained.
2. **Pure-Kotlin `JVX8` for Both Live Camera and Video Studio:**
   * *Rejected:* While `JVX8` meets Live Camera latency and memory budgets (`< 100 µs/frame`, zero JNI, zero extra RAM), restricting Video Studio to hand-coded Kotlin TCN layers blocks PyTorch BiGRU/Attention temporal architectures and prevents running `RTMPose-Halpe26` in Studio if MediaPipe Heavy underperforms on IJRC sprints.
3. **Resident Dual Runtime (MediaPipe + ONNX Always Loaded in Live Camera):**
   * *Rejected:* Keeping both MediaPipe Tasks and ONNX Runtime native sessions resident during Live Camera increases RAM pressure and thread-pool contention on 3–4 GB Redmi Note 9 devices. Loading ONNX Runtime sequentially and ephemerally only during Video Studio jobs runs the Studio ONNX temporal core and heavy pose backend without penalizing Live Camera.

### 6.3 Trick Classification & Training Pipeline Alternatives
1. **Flat 20-Class Supervised Neural Trick Classifier Trained on Existing 64 Videos:**
   * *Rejected:* `ground_truth_all_videos.csv` contains only total jump counts with zero per-jump trick labels, and 5 declared `KineticMove` enum values have no detection code or representative clips. Training a flat 20-class model without labels would overfit camera angle/lighting and underperform fixed kinematics + factorized Tier-A primitives.
2. **Retaining On-Phone Termux + Pure Rust Trainer (`training/termux_train.sh`, `training/rust_trainer/`):**
   * *Rejected:* Training now runs exclusively on a Linux VM / remote training host (6-core / 16 GB RAM). Maintaining custom zero-dependency Rust autograd and Termux shell scripts alongside VM PyTorch pipelines adds maintenance burden with no remaining user value.
3. **Shipping Both `arm64-v8a` and `armeabi-v7a` ABIs:**
   * *Rejected:* Bundling 32-bit `armeabi-v7a` doubles native `.so` footprint for MediaPipe Tasks and ONNX Runtime without benefiting the target Redmi Note 9 (`arm64-v8a`) or other `arm64-v8a` Android devices.

---

## 7. Risks & Mitigations

| Risk / Failure Mode | Impact | Mitigation |
| :--- | :--- | :--- |
| **Dual C++ Native Runtime (`libc++_shared.so` & Arena RAM) on 3–4 GB Helio G85** | Build-time ABI collision or Studio OOM when MediaPipe Tasks and ONNX Runtime coexist in APK. | Explicit `packaging.jniLibs` `pickFirsts += "**/libc++_shared.so"`; strict sequential Studio lifecycle (`StudioPoseProvider.close()` before opening `StudioOnnxTemporalCore`); `OrtSession` arena-shrink + `intraOpNumThreads = 4`; `NativeRuntimeGuard` exclusivity lock; minified release APK smoke test (`ReleasePoseSmokeTest`). |
| **180s 60 FPS Video Studio Wall-Clock & Peak Activation RAM** | 10,800 frames through full-sequence heavy pose + BiGRU risks 20–40 min runtime or OOM kill. | Pass-0 activity pre-scan (<2s) skips idle frames; single-pass MediaPipe Heavy on single-athlete footage (striding Heavy Pose to 30 FPS or `MediaPipe Full` if >50 ms/frame while retaining 60 FPS optical-flow + 200 Hz audio); 30s chunked overlap-add BiGRU (`O(1)` RAM); cooperative cancellation; `≤ 3×` duration SLA. |
| **180s Live Camera Thermal Throttling on Helio G85** | Sustained 4-thread CPU pose load triggers uncontrolled OS throttling and erratic frame drops. | Tiered modality shedding via `ThermalGovernor` (pause `PoseOverlay` redraws → shed Pose to 15 FPS while keeping 30 FPS optical-flow + 200 Hz audio at full rate). |
| **30 FPS Nyquist Limit Under Muted / Noisy Live Audio** | Without 200 Hz audio, 6+ steps/sec IJRC sprints alias at 30 FPS; `≤ 0.5%` target cannot be guaranteed visually alone. | Pre-sprint ambient SNR check + HUD warning + `AUDIO_DEGRADED_NYQUIST_RISK` flag + ego-motion-gated 1D optical-flow cadence fallback. |
| **`RTMPose-Halpe26` Missing 3D `worldZ` Depth** | If RTMPose wins Studio VM benchmark, Z-dependent features (`EB_CROSS`, 3D posture) could receive zeros or `NaN`. | Canonical `PoseCapabilities.hasWorld3D` flag masks Z-channels cleanly and disables Z-only disambiguators while preserving 2D + temporal primitive accuracy. |
| **Scarce Per-Jump Trick Labels in Existing 64 Videos** | Supervised trick head could overfit or delay Milestone 1/2 delivery. | Decoupled staged milestones (M1 Jump → M2 IJRC → M3 Tricks); immediate deterministic kinematic bug fixes ship first; neural Tier-A head activates only on classes meeting `≥ 30` reps across `≥ 3` athletes and `Macro-F1 ≥ 0.85`. |

---

## 8. Detailed Implementation

All work is organized into a single dependency-ordered checklist mapped to Milestones **M1**, **M2**, and **M3**. Every created, modified, or deleted file uses exact repository-relative paths, with compile-safe phasing and explicit build/test verification checkpoints.

### Canonical Data Contracts (Zero-Decision Schemas)

* **`FeatureFrame` 20-Channel Vector (Ordered, `Float32`, Identical in Python & Kotlin):**
  `[0] hipMidYNorm`, `[1] shoulderMidYNorm`, `[2] leftAnkleYNorm`, `[3] rightAnkleYNorm`, `[4] ankleDiffYNorm`, `[5] leftKneeFlexRad`, `[6] rightKneeFlexRad`, `[7] kneeDiffYNorm`, `[8] leftFootPitch`, `[9] rightFootPitch`, `[10] wristSpanNorm`, `[11] wristCrossXNorm`, `[12] wristDiffZNorm` (`0f` when `hasWorld3D == false`), `[13] cameraYawRatio`, `[14] torsoScaleRatio`, `[15] meanDistalConf`, `[16] audioHpssWhipFlux`, `[17] audioLocalMadZ`, `[18] opticalKneeAnkleEnergy`, `[19] opticalSubFootRopeEnergy`.
* **`JVX8` Binary Model Header (Little-Endian):**
  `magic: byte[4] ("JVX8")`, `schemaVersion: uint16 (= 2)`, `inChannels: uint16 (= 20)`, `outHeads: uint16 (= 19: 5 event + 4 arm + 7 leg + 3 rope)`, `numBlocks: uint16`, `hiddenDim: uint16`, `featureChannelSha256Prefix: byte[8]`, `normMean: float32[inChannels]`, `normStd: float32[inChannels]`, followed by contiguous block weights (`conv1`, `conv2`, `residual`, `head`).

### Phase A — Build, ABI, Dependencies & Packaging Foundation (M1)

1. **Modify `app/build.gradle.kts`**
   * *What & Why:* Restrict `ndk.abiFilters` to `listOf("arm64-v8a")` (dropping `armeabi-v7a`); add `com.google.mediapipe:tasks-vision:0.10.14`, `val onnxRuntimeVersion = "1.19.2"`, `implementation("com.microsoft.onnxruntime:onnxruntime-android:$onnxRuntimeVersion")`, and `testImplementation("com.microsoft.onnxruntime:onnxruntime:$onnxRuntimeVersion")` for JVM CI parity with Android ONNX Runtime; **temporarily retain** `com.google.mlkit:pose-detection` and `com.google.mlkit:pose-detection-accurate` until Phase C Item 26 completes caller migration (preventing Phase A compile breakage); add `androidResources { noCompress += listOf("task", "onnx", "jvxmodel") }` and `packaging { jniLibs { pickFirsts += "**/libc++_shared.so" } }`.
2. **Modify `app/proguard-rules.pro`**
   * *What & Why:* Add R8/ProGuard keep rules for MediaPipe Tasks (`com.google.mediapipe.**`) and ONNX Runtime (`ai.onnxruntime.**`) JNI bindings so `assembleRelease` with `isMinifyEnabled = true` preserves native callbacks (remove stale ML Kit keep rules in Phase C Item 26).
3. **Create `.gitattributes`**
   * *What & Why:* Track large binary pose assets (`app/src/main/assets/models/*.task`) via Git LFS while keeping compact `studio_temporal_v18.onnx`, `live_causal_v18.jvxmodel`, and `training/dataset/features_v18.jvxbin` directly in Git for fast CI checkout.
   * *Phase A Checkpoint:* Run `./gradlew assembleDebug testDebugUnitTest` (must compile and pass all existing v17 tests with zero ABI/packaging errors).

### Phase B — VM-Only Training Pipeline, Drive Ingest & Pose-Kit Benchmark (M1 → M3)

4. **Create `training/vm_pipeline/requirements.txt`**
   * *What & Why:* Pin exact Python dependency versions (`torch==2.5.1`, `mediapipe==0.10.14`, `onnx==1.17.0`, `onnxruntime==1.19.2`, `opencv-python-headless==4.10.0.84`, `scipy==1.14.1`, `numpy==1.26.4`) for reproducible execution on the Linux training VM.
5. **Create `training/vm_pipeline/sync_drive.py`**
   * *What & Why:* Pull raw 64-video benchmark MP4s and Google Drive IJRC Speed videos (`JumpRope Test`, `Debug Jumprope`) via `gdrive readonly`, verify SHA-256 checksums, and validate TSV manifest integrity (including athlete-group IDs to prevent train/val leakage).
6. **Create `training/vm_pipeline/extract_poses.py`**
   * *What & Why:* Run `MediaPipe Pose Landmarker Lite`, `MediaPipe Pose Landmarker Heavy`, and candidate `RTMPose-Halpe26` over all synced MP4s (preserving native `≥ 50 FPS` on 60 FPS IJRC videos), extract the 20-channel `FeatureFrame` vectors (including 200 Hz audio HPSS/MAD and 1D knee-to-ankle optical-flow scalars) into local VM caches (`training/cache/poses_v18_live/`, `training/cache/poses_v18_studio/`) and compact `training/dataset/features_v18.jvxbin` (~5–10 MB), and emit a comparative IJRC report selecting the Studio pose winner (`RTMPose-Halpe26` only if it beats MediaPipe Pose Landmarker Heavy by `≥ 0.3%` IJRC accuracy).
7. **Create `training/vm_pipeline/train_v18.py`**
   * *What & Why:* Train the multi-task Live Causal MS-TCN (`JVX8`) and Studio Bidirectional BiGRU/MS-TCN (`ONNX`, 30s chunked training) across Jump, IJRC Left/Right Step, Trip, and Tier-A Trick Primitive heads using athlete-grouped train/val splits.
8. **Create `training/vm_pipeline/export_and_verify.py`**
   * *What & Why:* Export `app/src/main/assets/models/live_causal_v18.jvxmodel` (`JVX8` Little-Endian header + SHA-256 channel hash), `app/src/main/assets/models/studio_temporal_v18.onnx`, and `app/src/test/resources/golden_vectors_v18.json` verifying per-tier parity (`PyTorch_Live == Kotlin_JVX8` and `PyTorch_Studio == JVM_ONNX`, `atol <= 1e-4`).
9. **Create `training/dataset/manifest_v18.tsv` & Commit `training/dataset/features_v18.jvxbin`**
   * *What & Why:* Derive `training/dataset/manifest_v18.tsv` from `training/dataset/manifest64.tsv` (retaining `manifest64.tsv` intact until legacy tests are retired in Phase D), adding Google Drive IJRC Speed clips (30s/180s right-foot judge score, buzzer bounds, trip timestamps) and VM-labeled Tier-A trick segments (`≥ 30` reps across `≥ 3` athletes per neural-enabled class). Commit `training/dataset/features_v18.jvxbin` for unskipped CI runs (retaining existing `poses/`/`wavs/` until Phase D retirement).
10. **Add v18 Model Assets in `app/src/main/assets/models/`**
    * *What & Why:* Add `app/src/main/assets/models/pose_landmarker_lite.task` (Git LFS), `app/src/main/assets/models/pose_landmarker_heavy.task` (Git LFS; or post-benchmark `rtmpose_halpe26.onnx` + detector if contingency triggers), `app/src/main/assets/models/live_causal_v18.jvxmodel`, and `app/src/main/assets/models/studio_temporal_v18.onnx`. Delete legacy `live_causal_tcn_v7.jvxmodel` and `var_bitemporal_v7.jvxmodel` in Phase C Item 26 once v18 passes all CI gates.
11. **Delete `training/termux_train.sh` and `training/rust_trainer/` (`Cargo.toml`, `Cargo.lock`, `README.md`, `src/main.rs`)**
    * *What & Why:* Retire the on-phone Termux/Rust trainer once `training/vm_pipeline/` (Items 4–8) is operational, eliminating a duplicate training pipeline.
    * *Phase B Checkpoint:* Run `python3 training/vm_pipeline/export_and_verify.py --check` on the Linux VM and confirm `golden_vectors_v18.json` parity `atol <= 1e-4`.

### Phase C — Unified 5-Layer Android AI Engine & Consumer Migration (M1 → M3)

12. **Modify `app/src/main/java/com/jumpropeai/ai/PoseFrame.kt`**
    * *What & Why:* Add `normalizedX`, `normalizedY`, `torsoNormalizedZ` (with `MIN_TORSO_PX` floor), and `PoseCapabilities` metadata while keeping upright pixel `(x, y)` coordinates populated so `PoseOverlay` and `OpticalRopeTracker` remain compatible.
13. **Create `app/src/main/java/com/jumpropeai/ai/pose/{PoseProvider,NativeRuntimeGuard,MediaPipeLivePoseProvider,StudioPoseProvider}.kt`**
    * *What & Why:* Define `PoseProvider : AutoCloseable`, `ExecutionTier`, `FrameInput` (zero-copy Y-plane + RGB with `CLOCK_MONOTONIC` `timestampNs`), and `NativeRuntimeGuard` (process-wide exclusivity lock preventing Live MediaPipe and Studio native buffers from coexisting while allowing multi-instance `AiEngineSession`). Implement `MediaPipeLivePoseProvider` (MediaPipe Pose Landmarker Lite on XNNPACK 4 threads, single-thread confined) and ephemeral `StudioPoseProvider` (Pass-0 <2s activity pre-scan, baseline single-pass MediaPipe Pose Landmarker Heavy with automatic 30 FPS pose stride or `MediaPipe Full` if >50 ms/frame on Helio G85, cooperative `CancellationSignal`, `hasWorld3D == false` degradation path, and post-benchmark `RTMPose-Halpe26` contingency hook).
14. **Create `app/src/main/java/com/jumpropeai/ai/signal/KinematicSignalExtractor.kt`**
    * *What & Why:* Consolidate the 4× duplicated kinematic extraction into one pure-Kotlin, zero-GC extractor producing the 20-channel `FeatureFrame` with distal landmark confidence gating (`>= 0.40f`, linear interpolation on single-frame dropouts), foot-triangle pitch/yaw, knee-flexion `Δθ_knee` (reusing `jointAngleRad()`), and `hasWorld3D == false` Z-channel masking.
15. **Modify `app/src/main/java/com/jumpropeai/audio/NeuralAudioRopeIsolator.kt` & `app/src/main/java/com/jumpropeai/audio/StftAudioEngine.kt`**
    * *What & Why:* Extend existing pure-Kotlin `NeuralAudioRopeIsolator.kt` (200 Hz 17-frame HPSS, ~40 ms live causal lookahead) with a 2.5s sliding local adaptive MAD window; decouple the pure 256-point Radix-2 STFT helper from Android `AudioRecord` capture in `StftAudioEngine.kt`; add `CLOCK_MONOTONIC` / `AudioTimestamp` AV alignment with calibrated per-device offset compensation.
16. **Modify `app/src/main/java/com/jumpropeai/ai/OpticalRopeTracker.kt`**
    * *What & Why:* Extend existing zero-copy NV21 `OpticalRopeTracker.kt` (`< 180 µs/frame`) with the vertical 1D knee-to-ankle luma-difference optical-flow energy channel and background ego-motion subtraction (rejecting handheld camera shake) for both Live Camera and Video Studio.
17. **Create `app/src/main/java/com/jumpropeai/ai/temporal/{TemporalCore,LiveCausalJvx8Core,StudioOnnxTemporalCore}.kt`**
    * *What & Why:* Implement `TemporalCore` (`step(feature)` for Live streaming; `analyzeSequence(features)` for Studio batch). `LiveCausalJvx8Core` parses the `JVX8` binary header, throws in `BuildConfig.DEBUG` and JVM unit tests on schema/load mismatch, and falls back to deterministic kinematic + 200 Hz audio decoding with a degraded-engine flag in release builds. `StudioOnnxTemporalCore` runs `studio_temporal_v18.onnx` in 30-second chunked overlap-add windows (`2s` overlap, `O(1)` RAM) with `intraOpNumThreads = 4` and memory-arena shrink enabled, executing the same ONNX graph on Android and JVM CI.
18. **Create `app/src/main/java/com/jumpropeai/ai/decoder/{ModeDecoder,StandardSkipDecoder,IjrcSprintDecoder}.kt`**
    * *What & Why:* Unify counting decoders across Live and Studio. `IjrcSprintDecoder` implements 30s/180s/practice narrowband horn buzzer anchoring (rejecting gym whistles), `95 ms` alternating-step refractory with 40–75 ms whip-vs-slap doublet clustering, 200 Hz AV + optical-flow phase locking, explicit right-foot parity with trip-reset resynchronization, and pre-sprint ambient SNR check (`SNR < 6 dB` emits `AUDIO_DEGRADED_NYQUIST_RISK` + ViewModel HUD warning).
19. **Create `app/src/main/java/com/jumpropeai/ai/trick/{KineticMove,TrickClassifier,FormCoach,TripAutopsy,ComboTracker}.kt`**
    * *What & Why:* Extract `KineticMove`, `TripAutopsyResult`, and `FormCoachSnapshot` into `KineticMove.kt` (preserving SQLite and ViewModel type compatibility); replace the monolithic 943-line `KineticTrickCoach` with decoupled consumers; fix the six documented kinematic defects (`EB_CROSS` torso-normalized Z gated on `hasWorld3D`, criss-cross `&&` debounce, frozen `rollingJumpAmp` during consecutive `DOUBLE_UNDER`/`TRIPLE_UNDER`, 128-frame time-indexed ring buffer for 60 FPS, 45° diagonal angle support, arm-under-leg `TOAD` geometry, complete `reset()`); fuse fixed kinematic priors with `TemporalCore` Tier-A primitive logits; hide the 5 unimplemented enum values from active output.
20. **Create `app/src/main/java/com/jumpropeai/ai/{AiEngineSession,SessionEvents}.kt`**
    * *What & Why:* Single multi-instance pure-Kotlin orchestrator facade (`ExecutionTier`, `SessionMode`) wiring `KinematicSignalExtractor` + `NeuralAudioRopeIsolator` + `OpticalRopeTracker` → `TemporalCore` → `ModeDecoder` + `TrickClassifier` → typed `SessionEvents` consumed by `FormCoach`, `TripAutopsy`, `ComboTracker`, `PlyometricAnalyzer`, and `RopeAngularVelocityEngine`, replacing per-screen engine wiring in `JumpRopeViewModel` and `VideoJumpAnalyzer`.
21. **Modify `app/src/main/java/com/jumpropeai/ai/{SplitBattleArenaEngine,RopeAngularVelocityEngine,PlyometricAnalyzer}.kt`**
    * *What & Why:* Migrate `SplitBattleArenaEngine.kt` from two `JumpDetector` instances to two concurrent `AiEngineSession(LIVE_REALTIME, StandardSkipDecoder)` instances; update `RopeAngularVelocityEngine.kt` and `PlyometricAnalyzer.kt` to consume v18 `SessionEvents` / `IjrcSprintSummary` / `TemporalOutput` instead of deleted v17 types.
22. **Modify `app/src/main/java/com/jumpropeai/system/ThermalGovernor.kt` & `app/src/main/java/com/jumpropeai/ui/components/PoseOverlay.kt`**
    * *What & Why:* Implement tiered modality shedding for 180s Live IJRC sprints: under `WARM`/`HOT` thermal load, pause `PoseOverlay` redraws first, then decimate *only* MediaPipe Pose to 15 FPS while keeping 30 FPS `OpticalRopeTracker` and 200 Hz audio at full rate.
23. **Modify `app/src/main/java/com/jumpropeai/camera/PoseAnalyzer.kt`, `app/src/main/java/com/jumpropeai/ui/components/CameraPreview.kt`, and `app/src/main/java/com/jumpropeai/ui/JumpRopeViewModel.kt`**
    * *What & Why:* Pass Android `Context`, `SessionMode`, and thermal-shedding state from `CameraPreview.kt` into `PoseAnalyzer.kt`; swap ML Kit for `MediaPipeLivePoseProvider`; wire `AiEngineSession(LIVE_REALTIME)` in `JumpRopeViewModel.kt` with continuous 200 Hz audio snapshots on every frame (fixing Live audio starvation), Live IJRC Sprint support, and pre-sprint degraded-audio HUD warning state.
24. **Modify `app/src/main/java/com/jumpropeai/video/VideoJumpAnalyzer.kt`, `app/src/main/java/com/jumpropeai/ui/components/{VideoAnalyzerScreen,VideoTelemetryCharts}.kt`, and `app/src/main/java/com/jumpropeai/ui/JumpRopeScreen.kt`**
    * *What & Why:* Swap ML Kit for strict sequential ephemeral `StudioPoseProvider.use { ... }` followed by `StudioOnnxTemporalCore.use { ... }` inside `VideoJumpAnalyzer.kt`; preserve native `≥ 50 FPS` (60 FPS) decode; remove destructive post-pass state overwrites; migrate `VideoAnalyzerScreen.kt`, `JumpRopeScreen.kt`, and `VideoTelemetryCharts.kt` from redundant `VideoStudioMode`/`isShuffleMode` and legacy `IjrcSprintSummary` imports to v18 `SessionMode` and `SessionEvents`.
25. **Modify `app/src/main/baseline-prof.txt`**
    * *What & Why:* Replace stale ART AOT profile rules (`JumpDetector`, `FusionEngine`, `KineticTrickCoach`) with v18 hot-path classes (`LiveCausalJvx8Core`, `KinematicSignalExtractor`, `OpticalRopeTracker`, `AiEngineSession`).
26. **Delete Legacy v17 Engines & Remove ML Kit Dependencies (Post-M2/M3 Gate Pass)**
    * *What & Why:* Once v18 passes all M1/M2/M3 CI benchmark gates, delete `app/src/main/java/com/jumpropeai/ai/{JumpDetector,FusionEngine,IjrcSpeedSprintEngine,NeuralVarEngine,KineticTrickCoach}.kt`, remove `com.google.mlkit:pose-detection` and `com.google.mlkit:pose-detection-accurate` from `app/build.gradle.kts` (and their keep rules from `app/proguard-rules.pro`), and delete legacy `app/src/main/assets/models/{live_causal_tcn_v7,var_bitemporal_v7}.jvxmodel`.
    * *Phase C Checkpoint:* Run `./gradlew assembleRelease testDebugUnitTest` (must build minified `arm64-v8a` APK cleanly with zero ML Kit references).

### Phase D — Forensics Observability, Unit/Instrumented Tests & CI Gates (M1 → M3)

27. **Modify `app/src/main/java/com/jumpropeai/debug/SessionDiagnosticLogger.kt`**
    * *What & Why:* Split `ai_us` into `pose_ms` and `engine_us`; log `pose_backend`, `tier`, `dropped_frames`, `thermal_tier`, `ankle_conf`, `foot_conf`, `ijrc_state`, `step_source`, `buzzer_window_ms`, `trick_top1`, `trick_top1_conf`, `trick_top2`, `trick_top2_conf`, and model load/schema status; add a `BuildConfig.DEBUG` + `SharedPreferences` toggle exporting `poses_v18/*.tsv` streams into the app-external diagnostics directory.
28. **Create `app/src/test/java/com/jumpropeai/ai/Jvx8AndOnnxParityTest.kt`**
    * *What & Why:* Verify `JVX8` fail-loud schema validation in debug/test mode, release deterministic fallback behavior, and per-tier numerical parity (`atol <= 1e-4`) against `app/src/test/resources/golden_vectors_v18.json` for `LiveCausalJvx8Core` and JVM `StudioOnnxTemporalCore`.
29. **Create `app/src/test/java/com/jumpropeai/ai/IjrcSprintDecoderTest.kt` and `app/src/test/java/com/jumpropeai/ai/TrickClassifierV18Test.kt`**
    * *What & Why:* Unit-test 30s/180s/practice buzzer anchoring, gym-whistle rejection, `95 ms` burst refractory + 40–75 ms whip/slap clustering, degraded-audio flagging, right-foot parity after trips, and all six fixed `KineticTrickCoach` bug regressions (`consecutive DOUBLE_UNDER`, `EB_CROSS` normalized Z, front `CRISS_CROSS &&` debounce, 60 FPS ring buffer, 45° angle, `TOAD`).
30. **Modify `app/src/test/java/com/jumpropeai/benchmark/RealVideosBenchmarkTest.kt` & Migrate/Delete Legacy Tests**
    * *What & Why:* Resolve `training/dataset/features_v18.jvxbin` and `training/dataset/manifest_v18.tsv` directly (removing the devbox scratch-path `Assume.assumeTrue` skip); enforce three quantitative CI gates: General Jump (`VolAcc ≥ 99.5%`, `≤ 2` outliers), IJRC Speed (`≤ 0.5%` error on Google Drive IJRC clips), and Tier-A Tricks (`Macro-F1 ≥ 0.85` on VM-labeled Tier-A segments). Migrate `app/src/test/java/com/jumpropeai/ProV6EngineTest.kt` to v18 `AiEngineSession` + `SplitBattleArenaEngine`, and delete obsolete v17 engine tests (`app/src/test/java/com/jumpropeai/ai/{JumpDetectorTest,FusionEngineTest,NeuralVarEngineTest,KineticEngineV13Test,ProV4EngineTest}.kt`) in the same commit as Item 26.
31. **Create `app/src/androidTest/java/com/jumpropeai/ai/ReleasePoseSmokeTest.kt`**
    * *What & Why:* On-device pre-release smoke test executed via `./gradlew connectedReleaseAndroidTest` on a physical `arm64-v8a` device (Redmi Note 9 Helio G85; not run on `ubuntu-latest` CI), verifying `MediaPipeLivePoseProvider` and sequential `StudioPoseProvider` → `StudioOnnxTemporalCore` instantiate without throwing `noCompress`/mmap, `libc++_shared.so`, or R8/JNI errors in a minified release APK.
32. **Modify `.github/workflows/release.yml`**
    * *What & Why:* Enable `lfs: true` in `actions/checkout@v4` so `.task` pose models are bundled properly (not LFS pointers); run `./gradlew testDebugUnitTest` enforcing `RealVideosBenchmarkTest` + `Jvx8AndOnnxParityTest` on every push/release; build the `arm64-v8a` release APK; update the hardcoded v17 GitHub Release title on line 75 to v18.
    * *Phase D Checkpoint:* Verify `./gradlew testDebugUnitTest` passes all 3 quantitative benchmark gates in CI and `connectedReleaseAndroidTest` passes on Redmi Note 9.

### Phase E — Documentation Updates (M3)

33. **Modify `README.md`, `app/README.md`, `docs/README.md`, `training/README.md`, and `training/dataset/README.md`**
    * *What & Why:* Remove all Termux/smartphone Rust trainer instructions; document the v18 Hybrid Ephemeral Dual-Tier architecture, `arm64-v8a` requirement, `JVX8`/`ONNX` model formats, Git LFS asset setup, and VM-only training/benchmark commands.




