# Jumpvex AI Engine v18.1: Hybrid Pose Backbone & `<= 1.2x` Studio Speedup — Design Document

> **Status:** Implemented (`v8.1.1` — Amends Sections 5.2 and 6.1 of [ai_engine_v18_overhaul.md](./ai_engine_v18_overhaul.md))
> **Target Repository:** `iganramdani/Jumpvex` (`main`)
> **Target Device:** Xiaomi Redmi Note 9 (MediaTek Helio G85, Mali-G52 MC2, 3–4 GB RAM, Android 12, `arm64-v8a`, 100% offline)

---

## 1. The Problem

Release `v8.0.1` unified Live Camera and Video Studio on MediaPipe Pose Landmarker (`pose_landmarker_lite.task` on CPU for Live/Studio Fast; `pose_landmarker_heavy.task` 30 MB on CPU for Studio Heavy VAR). On the target Redmi Note 9 (Helio G85), empirical telemetry from `Jumpvex.zip` (`v8.0.1-debug`) revealed two latency regressions and two secondary quality/observability gaps:

1. **Live Camera drops to 5.5 FPS (`179.1 ms/frame`):**
   - Log: `Jumpvex_Live_20261201_213209.csv` (52.49 s, 294 frames, 47 jumps).
   - Downstream Kotlin AI (`ai_us`) averages **`1.41 ms`** (Heap 9–18 MB), confirming counting/fusion logic is not the bottleneck.
   - `PoseAnalyzer.kt` executes `imageProxy.toBitmap()` + `Bitmap.createBitmap(..., rotateMatrix)` every frame, and `MediaPipeLivePoseProvider.kt` executes `pose_landmarker_lite.task` synchronously on `Delegate.CPU` (`RunningMode.VIDEO`), resulting in `5.5 FPS` avg (`3.0` min, `9.0` max, `p95 dt = 272 ms`).
2. **Video Studio Heavy VAR runs well above video duration:**
   - Log: `Jumpvex_Video_VID_20261122_111157_360_20261201_212103.csv` (26.40 s, 793 frames, 52 jumps detected, `ai_us = 2.08 ms`).
   - Processing time is slowed by four latency bottlenecks and one native-memory lifecycle bug:
     - `pose_landmarker_heavy.task` (30 MB) running on `Delegate.CPU` across every frame (including static setup/outro segments).
     - `VideoJumpAnalyzer.kt` executing pure-Kotlin `nv21ToFastPreviewBitmap(..., ARGB_8888)` with scatter-rotation at `480px`, and executing it a second time (`RGB_565`) every 160 ms for UI preview.
     - Sequential decode → convert → wait-for-pose → downstream AI stalling inference between frames.
     - `VideoJumpAnalyzer.kt:596` hardcoding `sourceFps = 30f`, disabling the `sourceFps >= 50f` 60 FPS stride guard in `StudioPoseProvider.kt:74,82`.
     - `StudioPoseProvider.close()` running in `finally` after `NeuralVarEngine.evaluateOfflineSequence`, keeping ~80–150 MB of MediaPipe native RAM resident during offline VAR on 3–4 GB devices.
3. **Noisy `EB_CROSS` 3D-Z Disambiguation & Missing Latency Telemetry:**
   - Single-camera BlazePose Z depth produces unreliable `EB_CROSS` triggers across pose backbones.
   - `PoseAnalyzer.lastPoseInferenceMs` is computed but never logged; `StudioPoseProvider` GPU/CPU delegate status, idle-skip ratio, and real-time factor (`wall_time_ms / duration_ms`) are absent from `SessionDiagnosticLogger`.

---

## 2. Overview

AI Engine v18.1 introduces a **Hybrid Pose Backbone** behind an evolved zero-copy `PoseProvider` contract, eliminates redundant CPU pixel copies in Video Studio, removes `EB_CROSS`, and adds an inline single-pass `IdleFrameGate`, producer-consumer double-buffering, and budget-aware stride interpolation to target **`<= 1.2x` wall-clock runtime** for Heavy VAR on Redmi Note 9 while preserving counting accuracy.

```mermaid
flowchart LR
    subgraph Live["Live Camera (24-30 FPS)"]
        CAM["CameraX ImageProxy\n(YUV_420_888)"] --> PA["PoseAnalyzer\n(Zero-Copy MediaImage)"]
        PA --> MLK1["MlKitFastPoseProvider\n(STREAM_MODE, 18.0.0-beta5)"]
        MLK1 --> VM["JumpRopeViewModel\n(Active Pipeline)"]
    end

    subgraph StudioFast["Video Studio Fast (<= 0.6x)"]
        MC1["MediaCodec YUV\n-> Downsampled NV21"] --> MLK2["MlKitFastPoseProvider\n(Zero-Copy NV21)"]
        MLK2 --> VJA1["VideoJumpAnalyzer\n(Fast Path)"]
    end

    subgraph StudioHeavy["Video Studio Heavy VAR (<= 1.2x)"]
        MC2["Stage 1: MediaCodec Decode\n+ Direct <=320px ARGB\n+ Y-Plane Luma"] --> GATE["Inline IdleFrameGate\n(8x8 Block-Max Luma +\n200Hz cleanWhip Flux)"]
        GATE -->|"Channel(capacity=2)\n5-Slot Recycled Pool"| STRIDE["Budget-Aware Stride Gate\n(Effective Input FPS)"]
        STRIDE --> MP["Stage 2: StudioPoseProvider\n(Single-Thread Executor)\npose_landmarker_full.task (9 MB)\nDelegate.GPU -> Auto CPU Fallback"]
        MP --> INTERP["PoseStrideInterpolator\n(1-Frame Lookahead Interp)"]
        INTERP --> VJA2["Downstream AI + OpticalRopeTracker\n-> Early provider.close()\n-> Offline Neural VAR"]
    end
```

### 2.1 Runtime Scope Clarification

Codebase inspection confirmed that `JumpRopeViewModel.kt` and `VideoJumpAnalyzer.kt` currently run the active v17 counting/fusion pipeline (`JumpDetector`, `FusionEngine`, `NeuralVarEngine`, `KineticTrickCoach`, `IjrcSpeedSprintEngine`), while `AiEngineSession`, `LiveCausalJvx8Core`, and `StudioOnnxTemporalCore` have no UI call sites yet. **v18.1 is scoped strictly to Layer 1 (`PoseProvider`), the Video Studio decode/preprocess/inference pipeline, `EB_CROSS` removal, and `SessionDiagnosticLogger` observability on the active pipeline**, while keeping full `PoseFrame` contract parity (`normalizedX/Y`, `torsoNormalizedZ`, `isIdleSkipped`, `inferenceMs`) for `AiEngineSession`.

---

## 3. Goals

1. **Live Camera Responsiveness:** Sustain **24–30 FPS** (`<= 42 ms/frame`) on Redmi Note 9 (Helio G85) with zero per-frame `Bitmap` allocation in `PoseAnalyzer.kt`.
2. **Video Studio Fast Speed:** Complete `FAST_HYBRID` analysis in **`<= 0.6x`** video duration using zero-copy NV21 ML Kit Pose Fast (no `ARGB_8888` bitmap conversion).
3. **Video Studio Heavy VAR `<= 1.2x` Target:** Complete `HEAVY_VAR` analysis in **`<= 1.2x` total video duration** (e.g., `<= 36 s` for a `30 s` video) on Redmi Note 9 under GPU (and enforce budget-aware adaptive stride on CPU fallback), achieving **52/52 jumps on the reference 26.4 s clip and no regression on `RealVideosBenchmarkTest`**.
4. **Asset & APK Reduction:** Remove `pose_landmarker_lite.task` (5.6 MB) and `pose_landmarker_heavy.task` (30 MB); ship `pose_landmarker_full.task` (~9 MB) alongside `com.google.mlkit:pose-detection:18.0.0-beta5` (net APK reduction ~16–20 MB, `arm64-v8a` only).
5. **Remove `EB_CROSS`:** Remove `EB_CROSS` from `KineticTrickCoach`, `TrickClassifier`, UI/enum definitions, and tests without breaking binary compatibility of existing `.jvxmodel` / `.onnx` weights.
6. **Full Diagnostic Observability:** Log `pose_ms`, active `backendName` (`MLKIT_FAST_NV21`, `MEDIAPIPE_FULL_GPU`, `MEDIAPIPE_FULL_CPU_FALLBACK`), `gpu_fallback_reason`, `source_fps`, `pose_strided`, `pass0_skipped_frames`, `wall_time_ms`, and `realtime_factor` in `SessionDiagnosticLogger`.

---

## 4. Non-Goals

- Wiring `AiEngineSession` / `StudioOnnxTemporalCore` into `JumpRopeViewModel` or `VideoJumpAnalyzer` (deferred to a separate milestone after v18.1 speed and parity are verified on-device).
- Retraining `.jvxmodel` or `.onnx` weights (existing VPS continuous fine-tuning remains unaffected; `TemporalCore` arm-topology output head remains 4-channel with index 2 folded into `CRISS_CROSS`).
- Direct `MediaCodec Surface → GLES OES Texture → MediaPipe GPU` (kept as a Phase 2 option only if real-device profiling exceeds `1.2x`).
- Adding `com.google.mlkit:pose-detection-accurate` (only the Fast `pose-detection:18.0.0-beta5` artifact is restored).

---

## 5. Technical Plan

### 5.1 Zero-Copy `FrameInput`, `PoseFrame`, and `PoseProviderFactory` Contracts

Preserve positional constructor backward compatibility for existing tests (`ReleasePoseSmokeTest.kt:29`, `TrickClassifierV18Test.kt:48`) by keeping existing field positions and appending new fields with default values. Retain `ExecutionTier` in `PoseProvider.kt` for `AiEngineSession` compatibility.

```kotlin
// app/src/main/java/com/jumpropeai/ai/pose/PoseProvider.kt
data class PoseCapabilities(
    val hasFootTriangle: Boolean,
    val hasWorld3D: Boolean,
    val maxExpectedFps: Int,
    val backendName: String,
    val fallbackReason: String? = null
) {
    companion object {
        val DEFAULT = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = false,
            maxExpectedFps = 30,
            backendName = "UNKNOWN"
        )
    }
}

data class FrameInput(
    val timestampNs: Long,
    val width: Int,          // Upright effective width (effW)
    val height: Int,         // Upright effective height (effH)
    val rotationDegrees: Int,
    val isMirrored: Boolean,
    val bitmap: Bitmap? = null,
    val nv21: ByteArray? = null,
    val rawWidth: Int = width,
    val rawHeight: Int = height,
    val mediaImage: android.media.Image? = null
)

// app/src/main/java/com/jumpropeai/ai/PoseFrame.kt
data class PoseFrame(
    val landmarks: Map<BodyLandmark, LandmarkPoint>,
    val timestampMs: Long,
    val imageWidth: Int,
    val imageHeight: Int,
    val isMirrored: Boolean,
    val capabilities: PoseCapabilities = PoseCapabilities.DEFAULT,
    val isIdleSkipped: Boolean = false,
    val inferenceMs: Float = 0f
)

// app/src/main/java/com/jumpropeai/ai/pose/PoseProviderFactory.kt
enum class PoseProfile { LIVE_FAST, STUDIO_FAST, STUDIO_HEAVY_VAR }

object PoseProviderFactory {
    fun create(context: Context, profile: PoseProfile): PoseProvider
}
```

- **Independent Landmark Mappers:**
  - `MediaPipeLandmarkMapper.kt`: Extracted out of `MediaPipeLivePoseProvider.kt` (so `MediaPipeLivePoseProvider.kt` can be deleted). Maps 33 MediaPipe landmarks → 17 canonical `BodyLandmark`s. When `rotationDegrees != 0` (used with `ImageProcessingOptions.setRotationDegrees`), rotates MediaPipe's unrotated normalized `(rawX, rawY)` into upright `(effW, effH)` coordinates:
    - `90°`: `nx = 1f - rawY`, `ny = rawX`
    - `180°`: `nx = 1f - rawX`, `ny = 1f - rawY`
    - `270°`: `nx = rawY`, `ny = 1f - rawX`
    - `0°`: `nx = rawX`, `ny = rawY`
    Then clamps `nx/ny` to `[-0.2f, 1.2f]`, sets `px = nx * effW`, `py = ny * effH`, `torsoNormalizedZ = (rawZPx / torsoPx).coerceIn(-3f, 3f)` (or `0f` when `!capabilities.hasWorld3D`), and `confidence = (vis * pres).coerceIn(0f, 1f)`.
  - `MlKitLandmarkMapper.kt`: Maps ML Kit `Pose` → 17 canonical `BodyLandmark`s. ML Kit's `position.x / .y` are already in upright pixel space `(effW, effH)`; computes `normalizedX = (px / effW).coerceIn(-0.2f, 1.2f)`, `normalizedY = (py / effH).coerceIn(-0.2f, 1.2f)`, `torsoNormalizedZ = 0f` (since `hasWorld3D = false` on ML Kit Fast), and `confidence = inFrameLikelihood.coerceIn(0f, 1f)`.

### 5.2 `MlKitFastPoseProvider` & Main-Thread Deadlock Prevention

- Uses `PoseDetection.getClient(PoseDetectorOptions.Builder().setDetectorMode(PoseDetectorOptions.STREAM_MODE).build())`.
- **Zero-copy input dispatch:**
  - `frame.mediaImage != null` → `InputImage.fromMediaImage(frame.mediaImage, frame.rotationDegrees)` (Live CameraX).
  - `frame.nv21 != null` → `InputImage.fromByteBuffer(ByteBuffer.wrap(frame.nv21), frame.rawWidth, frame.rawHeight, frame.rotationDegrees, InputImage.IMAGE_FORMAT_NV21)` (Studio Fast).
  - `frame.bitmap != null` → `InputImage.fromBitmap(frame.bitmap, 0)` (unit/smoke tests).
- **Bounded blocking await:** Runs `Tasks.await(detector.process(inputImage), 400L, TimeUnit.MILLISECONDS)` strictly on background workers (`analysisExecutor` / Studio coroutine), catching `TimeoutException`/`ExecutionException` and returning an empty `PoseFrame` so `ImageProxy.close()` always executes promptly.
- **`PoseAnalyzer.kt` edge cases:**
  - Annotate `analyze` with `@OptIn(androidx.camera.core.ExperimentalGetImage::class)` and guard `val mediaImage = imageProxy.image ?: return`.
  - Compute upright `effW`/`effH` by swapping `imageProxy.width`/`height` when `rotationDegrees == 90 || rotationDegrees == 270`, while passing `rawWidth = imageProxy.width`, `rawHeight = imageProxy.height`.
  - Update `NativeRuntimeGuard` lock owner strings from `"LIVE_MEDIAPIPE"` / `"LIVE_MEDIAPIPE_CLOSE"` to `"LIVE_MLKIT"` / `"LIVE_MLKIT_CLOSE"`.
  - Attach `inferenceMs` directly on the returned `PoseFrame` (keeping `onPoseFrame: (PoseFrame) -> Unit` unchanged across `CameraPreview.kt` and `JumpRopeScreen.kt`).
- **No Main-Thread `onDispose` Deadlock (`CameraPreview.kt`):**
  - In `DisposableEffect.onDispose`, wrap `runCatching { analysisExecutor.execute { poseAnalyzer.close() } }` before `analysisExecutor.shutdown()` rather than acquiring `NativeRuntimeGuard` synchronously on the UI thread.

### 5.3 `StudioPoseProvider` (`pose_landmarker_full.task` ~9 MB + Single-Thread GPU/CPU Fallback)

`StudioPoseProvider(context: Context)` owns single-frame MediaPipe Full inference and GPU/CPU lifecycle only (stride/interpolation is separated into `PoseStrideInterpolator.kt`).

1. **Dedicated Single-Thread Executor:** Owns `Executors.newSingleThreadExecutor { Thread(it, "Jumpvex-MP-Full") }`. Creation, `detectForVideo()`, and `close()` all run exclusively on this thread to maintain Mali-G52 EGL context affinity. `close()` is idempotent (`AtomicBoolean`), closes `landmarker` on the executor thread, and calls `executor.shutdown()` afterwards to prevent thread/EGL leaks.
2. **`NativeRuntimeGuard` Lock-Ordering Rule:** `NativeRuntimeGuard.withNativeLock` is acquired strictly on the caller side (never re-entered inside the single-thread executor), preventing deadlock between an in-flight `detect()` and `close()`.
3. **Two-Stage GPU → CPU Fallback + Session Circuit-Breaker:**
   - Process-wide `@Volatile var gpuDelegateFailedInProcess = false`.
   - **Stage 1 (Init):** If `!gpuDelegateFailedInProcess`, attempt `PoseLandmarker.createFromOptions(context, fullOptions(Delegate.GPU))`. On any `Throwable`, set circuit-breaker, store `fallbackReason`, and rebuild with `Delegate.CPU`.
   - **Stage 2 (First Non-Empty Frame):** Keep finite-landmark validation armed until the **first non-empty pose result** (not just frame 1, which may be black). If `detectForVideo()` throws or returns any non-finite `x/y`, close the GPU landmarker on the same thread, reset `lastTimestampMs = -1L`, set `gpuDelegateFailedInProcess = true`, store `fallbackReason`, rebuild with `Delegate.CPU`, and retry the frame immediately.
   - Expose resolved status in `capabilities.backendName` (`"MEDIAPIPE_FULL_GPU"` or `"MEDIAPIPE_FULL_CPU_FALLBACK"`) and `capabilities.fallbackReason`.
4. **Native Rotation Offload:** Pass `ImageProcessingOptions.builder().setRotationDegrees(frame.rotationDegrees).build()` to `detectForVideo(mpImage, opts, tsMs)` with unrotated `<= 320px` `ARGB_8888` bitmaps, and rotate returned normalized coordinates into upright `(effW, effH)` inside `MediaPipeLandmarkMapper`.
5. **Early Native Release:** In `VideoJumpAnalyzer.kt`, after the producer-consumer `coroutineScope` completes/cancels, call idempotent `NativeRuntimeGuard.withNativeLock("STUDIO_POSE_CLOSE") { poseProvider.close() }` immediately — before `IjrcSpeedSprintEngine` and `NeuralVarEngine.evaluateOfflineSequence` run.

### 5.4 Single-Pass Inline `IdleFrameGate` (Pure Kotlin, Unit-Tested)

`IdleFrameGate` (`app/src/main/java/com/jumpropeai/ai/pose/IdleFrameGate.kt`) runs inline in Stage 1 of Heavy VAR (no second MediaCodec pass):

```kotlin
enum class GateDecision { ACTIVE, SKIP_IDLE, HEARTBEAT }

class IdleFrameGate(
    private val hadAudio: Boolean,
    private val enabled: Boolean = true
) {
    fun evaluate(
        timestampMs: Long,
        yPlane: ByteArray,
        width: Int,
        height: Int,
        audioFlux200Hz: List<FluxSample>
    ): GateDecision
}
```

- **Signal 1 (Visual — 8×8 Block-Max Y-Plane Luma Diff):** Partition `(width, height)` into an `8x8` grid (`bw = maxOf(1, width / 8)`, `bh = maxOf(1, height / 8)`). Sample every 4th pixel in both X and Y (`stride = 4`), computing unsigned difference `abs((cur[idx].toInt() and 0xFF) - (prev[idx].toInt() and 0xFF))`. Take the maximum block average across all 64 blocks (`blockMaxDiff`). Wake threshold: **`7.5f`** when `hadAudio == true`, lowered to **`5.0f`** when `hadAudio == false` (muted video).
- **Signal 2 (Audio — Pre-Decoded 200 Hz `cleanWhip` Flux):** Call `ensureAudioReady()` once before the decode loop starts (`< 150 ms`). Query max `FluxSample.cleanWhip` (HPSS percussion/whip-isolated component, resilient to steady background music) in `[timestampMs - 40L, timestampMs + 40L]`. Wake threshold: **`0.18f`** (ignored when `!hadAudio`).
- **State Machine & Safety Rules:**
  - **Initial lock:** `ACTIVE` for the first `500 ms` from clip start so MediaPipe `VIDEO` acquires the athlete.
  - **Immediate wake-on-movement:** Any frame exceeding either `blockMaxDiff` or `cleanWhip` threshold immediately transitions to `ACTIVE` and updates `lastActiveTriggerMs = timestampMs`. (No 15-frame ring-buffer replay is used; MediaPipe `VIDEO` locks within 1–2 frames during pre-jump wind-up.)
  - **Post-roll cooldown (`1000 ms`):** Stay `ACTIVE` while `timestampMs - lastActiveTriggerMs <= 1000L` so mid-session trips and brief pauses stay active.
  - **1 Hz Heartbeat:** While `IDLE`, emit `HEARTBEAT` once every `1000 ms` so MediaPipe tracking and UI skeleton stay warm; otherwise emit `SKIP_IDLE`.
  - **Downstream Handling for `isIdleSkipped == true`:**
    - `StudioPoseProvider.detect()` is not called (`lastTimestampMs` stays strictly monotonic).
    - Emit `PoseFrame(landmarks = emptyMap(), timestampMs = timestampMs, imageWidth = effW, imageHeight = effH, isMirrored = false, capabilities = capabilities, isIdleSkipped = true)`.
    - In `VideoJumpAnalyzer.kt`, when `poseFrame.isIdleSkipped == true`, **skip** `jumpDetector.processFrame()`, `opticalRopeTracker.processNv21Frame()`, `causalTcn.processLiveFrame()`, and `kineticTrickCoach.processFrame()` so `JumpDetector.droppedSinceLastCandidate` and `OpticalRopeTracker.baselineEnergyEma` are not corrupted.
    - On `IDLE → ACTIVE` transition (and skipping `OpticalRopeTracker` on `HEARTBEAT`), reset `opticalRopeTracker.resetPrevFrame()` so luma diff does not compare against a 1000 ms-stale ROI.
    - For `NeuralVarEngine.evaluateOfflineSequence`, exclude `isIdleSkipped` and isolated `HEARTBEAT` idle frames (or forward-fill last active pose only across short gaps) so no 1 Hz velocity impulses are injected into `var_bitemporal_v7.jvxmodel`.

### 5.5 `<= 1.2x` Heavy VAR Pipeline Engineering (`Channel` Pool + `PoseStrideInterpolator`)

1. **Direct `<= 320px` Even-Aligned YUV→ARGB_8888 Converter (Heavy VAR) vs. NV21 (Fast):**
   - `HEAVY_VAR` computes even-aligned dimensions: `step = maxOf(1, (maxOf(imgW, imgH) + 319) / 320)`, `dsW = ((imgW / step) and 1.inv()).coerceAtLeast(2)`, `dsH = ((imgH / step) and 1.inv()).coerceAtLeast(2)`.
   - Single sequential pass extracts both the Y-plane (`dsW * dsH`, consumed directly by `IdleFrameGate` and `OpticalRopeTracker.processNv21Frame` which only reads `imgW * imgH`) and an unrotated `ARGB_8888` `IntArray` → recycled `Bitmap` (skipped on `SKIP_IDLE`).
   - `FAST_HYBRID` keeps `computeDownsampledEvenDims` → NV21 zero-copy directly to `MlKitFastPoseProvider` (zero `ARGB_8888` conversion).
   - **UI Preview Race Prevention:** On the 160 ms preview cadence, draw/rotate `poseBmp` into a **separate 2-slot UI preview Bitmap** rather than passing a recycled producer slot into Compose `VideoAnalysisProgress.previewBitmap`.
2. **Producer-Consumer Double-Buffering (`5`-Slot Cancellable Pool + `coroutineScope`):**
   - Uses two channels inside a `coroutineScope`:
     - `freeSlots = Channel<HeavyFrameSlot>(5)` pre-populated with 5 slots (`capacity = 2` queued + 1 consumer active + 1 consumer 1-frame lookahead + 1 producer = 5 slots, `< 2 MB` RAM at `<= 320px`, zero deadlock risk).
     - `workChannel = Channel<HeavyFrameSlot>(capacity = 2, onUndeliveredElement = { freeSlots.trySend(it) })`.
   - **Producer (`Dispatchers.Default`):** `freeSlots.receive()` → `MediaCodec` decode → direct `<= 320px` Y-plane + `IdleFrameGate` → if not `SKIP_IDLE`, fill `ARGB` → `workChannel.send(slot)`. Producer `finally`: return any unsubmitted slot to `freeSlots` and call `workChannel.close()`.
   - **Consumer:** `for (slot in workChannel)` wraps body in `try { ... } finally { ... }` returning slots to `freeSlots` once both inference and any 1-frame lookahead interpolation complete. On `CancellationException`/error, cancel both `workChannel` and `freeSlots`.
   - **Outer `finally` (after `coroutineScope` finishes/cancels):** recycle all 5 slot `Bitmap`s + preview bitmaps, release `MediaCodec`/`MediaExtractor`, and run idempotent `poseProvider.close()`.
3. **Effective Input FPS + `PoseStrideInterpolator.kt` (Budget-Aware Stride + Linear Interpolation):**
   - Extract raw `sourceFps` from `MediaFormat.KEY_FRAME_RATE` (fallback: median PTS delta of first 5 frames).
   - Compute **`effectiveInputFps = minOf(sourceFps, 1000f / minFrameStepMs)`** so `minFrameStepMs` (`24L`/`28L`) never causes a 60 FPS clip in `AUTO_HYBRID` to be double-strided to 15 FPS.
   - `PoseStrideInterpolator` (`app/src/main/java/com/jumpropeai/ai/pose/PoseStrideInterpolator.kt`):
     - Warmup: first `12` active frames run 1:1 to measure rolling `emaPoseMs` (`alpha = 0.15f`).
     - Target per-frame budget: `targetMs = (1000.0 / effectiveInputFps) * 1.05`.
     - If `emaPoseMs > targetMs * 1.35` → `2:1` stride (skip every 2nd active frame); else if `emaPoseMs > targetMs` → `3:2` stride (skip every 3rd active frame); else `1:1`.
     - For a strided frame at `tMid`, consumer holds its slot (`1`-frame lookahead) until `Pose(tNext)` completes, then computes `alpha = ((tMid - tPrev).toFloat() / (tNext - tPrev).coerceAtLeast(1L)).coerceIn(0f, 1f)`, linearly interpolates all `LandmarkPoint` fields (`x, y, z, normalizedX, normalizedY, torsoNormalizedZ, confidence`) for landmarks present in both endpoints (dropping landmarks missing in either endpoint), and processes `tMid` (with its preserved Y-plane for full-FPS `OpticalRopeTracker`) followed by `tNext` in strict chronological order. On EOS with a pending skipped frame, emits `prev.copy(timestampMs = tMid)`.

#### Analytical Wall-Clock Projections (30 s Clip, Redmi Note 9 Helio G85 — To Be Verified On-Device)

| Scenario (30 s Clip) | v8.0.1 Heavy CPU *(Extrapolated)* | v18.1 Full GPU *(Projected)* | v18.1 Full CPU Fallback + Adaptive Stride *(Projected)* |
| :--- | :---: | :---: | :---: |
| **30 FPS, 20% idle** (720 active frames) | ~105–150 s (3.5x–5.0x) | **~21–27 s (0.7x–0.9x)** | **~28–36 s (0.93x–1.20x)** *(3:2 or 2:1 stride)* |
| **30 FPS, 0% idle** (900 active frames, IJRC/music) | ~130–185 s (4.3x–6.2x) | **~26–33 s (0.87x–1.10x)** | **~33–45 s (1.10x–1.50x)** *(2:1 stride; depends on real CPU ms)* |
| **60 FPS IJRC, 0% idle** (1800 frames, `minFrameStepMs=14L`) | ~260–360 s (8.7x–12x) | **~28–35 s (0.93x–1.17x)** *(2:1 stride -> 30 FPS)* | **~35–45 s (1.17x–1.50x)** *(2:1 stride)* |

*Note: These are pre-implementation analytical projections; actual Redmi Note 9 `pose_landmarker_full.task` GPU and CPU latencies will be measured on-device per Section 8.2.*

### 5.6 Remove `EB_CROSS`

1. `app/src/main/java/com/jumpropeai/ai/KineticTrickCoach.kt`: Remove `EB_CROSS("EB Cross")` from `KineticMove` enum (line 20) and remove `isEbCross` branch (lines 575–593).
2. `app/src/main/java/com/jumpropeai/ai/trick/TrickClassifier.kt`: Remove `KineticMove.EB_CROSS` from `TIER_A_ACTIVE_MOVES` (line 51), delete dead `ringEbZ` / `ebZ` fields (lines 57, 100, 138, 160, 171), remove the `maxEbZ > 0.35f` block (lines 207–215), and **fold arm-topology logit index 2 into `CRISS_CROSS`** (`armIdx == 1 || armIdx == 2`, `maxOf(temporal.armLogits[1], temporal.armLogits[2])`) so existing `.jvxmodel` / `.onnx` weights retain full `CRISS_CROSS` neural confirmation.
3. `app/src/main/java/com/jumpropeai/ai/temporal/TemporalCore.kt`: Update KDoc on line 10 to mark arm-topology logit index 2 as `RESERVED (folded into CRISS_CROSS)`.
4. `app/src/main/java/com/jumpropeai/ai/signal/KinematicSignalExtractor.kt`: Remove stale `EB Cross` comment on line 167.
5. `app/src/test/java/com/jumpropeai/ProV6EngineTest.kt`: Update line 137 from `20` to `19` calibrated moves (`KineticMove.entries.size`).
6. `app/src/test/java/com/jumpropeai/ai/TrickClassifierV18Test.kt`: Update tests to assert crossed-arm jumps always classify as `CRISS_CROSS` regardless of Z depth or index-2 arm logits.

### 5.7 Observability & Telemetry (`SessionDiagnosticLogger`)

- Append `,pose_ms` to `SessionDiagnosticLogger.HEADER` and add `poseMs: Float = 0f` to `recordFrame(...)`.
- Read `poseFrame.inferenceMs` in `JumpRopeViewModel.onPoseFrame` and `VideoJumpAnalyzer` so Live and Studio CSVs record per-frame `pose_ms` alongside `ai_us`.
- Replace all stale v17 strings:
  - `VideoJumpAnalyzer.kt`: `"Neural VAR v17"`, `"Fast Hybrid v17"`, `"Heavy-VAR-v17"`, `"Fast-Hybrid-v17"`, `"IJRC-VAR-v17"`, `"Shuffle-VAR-v17"` → actual `poseProvider.capabilities.backendName` (`MLKIT_FAST_NV21`, `MEDIAPIPE_FULL_GPU`, `MEDIAPIPE_FULL_CPU_FALLBACK`).
  - `SessionDiagnosticLogger.kt:202`: `# Jumpvex Diagnostic Log (v17 Neural VAR)` → `# Jumpvex Diagnostic Log (v18.1 Hybrid Pose)`.
- Add optional summary parameters to `SessionDiagnosticLogger.recordFinalSummary(...)`: `poseBackend`, `gpuFallbackReason`, `sourceFps`, `poseStrided`, `totalDecodedFrames`, `pass0SkippedFrames`, `poseInferredFrames`, `meanPoseMs`, `wallTimeMs`, and `realtimeFactor`.

---

## 6. Alternatives Considered

1. **Single-SDK MediaPipe Live with CameraX `RGBA_8888` + `Delegate.GPU`:**
   - *Pros:* Retains a single pose SDK (`tasks-vision`), avoids `com.google.mlkit:pose-detection:18.0.0-beta5`.
   - *Cons:* Mali-G52 OpenGL/EGL contention between CameraX `PreviewView` and MediaPipe GPU on Android 12 carries frame-drop and driver-stall risk, whereas ML Kit Fast NV21 was measured at 24–30 FPS on Redmi Note 9 in v7.x. Rejected in favor of the Hybrid Backbone.
2. **Keep `pose_landmarker_heavy.task` (30 MB) with GPU Delegate Only:**
   - *Pros:* Maximum raw landmark capacity.
   - *Cons:* Heavy model is ~2.5x–3x slower than `pose_landmarker_full.task` (~9 MB) even on GPU, exceeds `1.2x` on Helio G85, and adds +21 MB APK size. Rejected.
3. **Two-Pass MediaCodec Pre-Scan for Idle-Frame Skipping:**
   - *Pros:* Exact lookahead for pre-roll frames.
   - *Cons:* Decoding the full MP4 twice adds 5–10 s of wall-clock latency. Replaced with single-pass inline `IdleFrameGate` using in-memory Y-plane luma and pre-decoded 200 Hz `cleanWhip` flux.
4. **Mix ML Kit Fast and MediaPipe Full Within the Same Heavy VAR Clip ("Scout + Refine"):**
   - *Pros:* Lower compute on low-motion segments.
   - *Cons:* Introduces coordinate-bias discontinuities when switching models mid-set, distorting velocity derivatives in `JumpDetector` and `NeuralVarEngine`. Rejected.

---

## 7. Risks & Mitigations

| Risk | Severity | Mitigation |
| :--- | :--- | :--- |
| **Mali-G52 GPU delegate crash or silent NaN** | High | Pin `StudioPoseProvider` create/detect/close to a single-thread executor; two-stage fallback (init + armed until first non-empty pose result) to `Delegate.CPU` + session circuit-breaker + adaptive stride. |
| **Native `.so` conflict or R8 stripping ML Kit JNI classes** | High | Restore exact ML Kit keep rules in `app/proguard-rules.pro`; add `"tflite"` to `noCompress` in `app/build.gradle.kts`; keep `pickFirsts += "**/libc++_shared.so"`; audit `unzip -l` on minified `assembleRelease` APK. |
| **Main-thread ANR/deadlock on CameraX `onDispose`** | High | Bound `Tasks.await(..., 400L, MILLISECONDS)` on `analysisExecutor`; dispatch `runCatching { analysisExecutor.execute { poseAnalyzer.close() } }` before `shutdown()` in `CameraPreview.kt`. |
| **5-slot pool leak or UI bitmap race on cancellation** | High | `Channel`-backed 5-slot pool with `onUndeliveredElement`, `coroutineScope` joining Stage 1 + Stage 2 before `finally` closes `poseProvider`/`codec`, and dedicated 2-slot UI preview bitmap copy. |
| **Inline `IdleFrameGate` clips wind-up, trips, or muted videos** | Medium | 8×8 block-max luma diff, `1000 ms` post-roll cooldown, `500 ms` initial lock, `1 Hz` heartbeat, lowered `5.0f` threshold when `!hadAudio`, `cleanWhip` music-resilient audio wake, `isIdleSkipped` downstream bypass, and `enableIdleFrameSkip` kill switch. |
| **Sideways landmarks from `ImageProcessingOptions.setRotationDegrees`** | Medium | Rotate MediaPipe's unrotated normalized `(x, y)` into upright `(effW, effH)` inside `MediaPipeLandmarkMapper` and verify 0°/90°/180°/270° in unit/smoke tests. |

---

## 8. Detailed Implementation

### 8.1 Model Asset, Gradle, and R8 Specifications

- **MediaPipe Full Model:** Downloaded `float16` variant from official GCS:
  `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task` (`9.0 MB`, SHA-256: `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`) to `app/src/main/assets/models/pose_landmarker_full.task`.
- **`app/build.gradle.kts`:**
  - Add `implementation("com.google.mlkit:pose-detection:18.0.0-beta5")`.
  - Update `androidResources.noCompress += listOf("task", "tflite", "onnx", "jvxmodel")`.
- **`app/proguard-rules.pro`:**
  - Fix line 19 package typo: `-keep class com.jumpropeai.ai.KineticMove { *; }`.
  - Add ML Kit Fast keep rules:
    ```proguard
    -keep class com.google.mlkit.** { *; }
    -keep class com.google.android.gms.internal.mlkit_vision_pose_common.** { *; }
    -keep class com.google.android.gms.internal.mlkit_vision_pose_default.** { *; }
    -keep class com.google.android.libraries.vision.** { *; }
    -dontwarn com.google.mlkit.**
    ```

### 8.2 File Manifest

| Action | File Path | Summary of Change |
| :--- | :--- | :--- |
| **Add** | `app/src/main/assets/models/pose_landmarker_full.task` | Official MediaPipe Full (`float16`, ~9.4 MB). |
| **Delete** | `app/src/main/assets/models/pose_landmarker_lite.task` | Remove 5.6 MB Lite model. |
| **Delete** | `app/src/main/assets/models/pose_landmarker_heavy.task` | Remove 30 MB Heavy model. |
| **Delete** | `app/src/main/java/com/jumpropeai/ai/pose/MediaPipeLivePoseProvider.kt` | Replaced by `MlKitFastPoseProvider` + `MediaPipeLandmarkMapper`. |
| **Add** | `app/src/main/java/com/jumpropeai/ai/pose/MlKitFastPoseProvider.kt` | Zero-copy ML Kit Pose Fast (`STREAM_MODE`, bounded `Tasks.await`). |
| **Add** | `app/src/main/java/com/jumpropeai/ai/pose/MlKitLandmarkMapper.kt` | Canonical 17-landmark ML Kit mapper (`normalizedX/Y`, `inFrameLikelihood`). |
| **Add** | `app/src/main/java/com/jumpropeai/ai/pose/MediaPipeLandmarkMapper.kt` | Canonical 17-landmark MediaPipe mapper + upright rotation projection. |
| **Add** | `app/src/main/java/com/jumpropeai/ai/pose/PoseProviderFactory.kt` | `PoseProfile` (`LIVE_FAST`, `STUDIO_FAST`, `STUDIO_HEAVY_VAR`) factory. |
| **Add** | `app/src/main/java/com/jumpropeai/ai/pose/IdleFrameGate.kt` | Pure-Kotlin 8×8 block-max luma + 200 Hz `cleanWhip` inline idle gate. |
| **Add** | `app/src/main/java/com/jumpropeai/ai/pose/PoseStrideInterpolator.kt` | Budget-aware adaptive stride + 1-frame lookahead linear landmark interpolation. |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/PoseFrame.kt` | Append `isIdleSkipped: Boolean = false` and `inferenceMs: Float = 0f`. |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/pose/PoseProvider.kt` | Make `FrameInput.bitmap: Bitmap? = null`, append `mediaImage: Image? = null`, append `PoseCapabilities.fallbackReason: String? = null`, set `DEFAULT.backendName = "UNKNOWN"`. |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/pose/StudioPoseProvider.kt` | Single-model `pose_landmarker_full.task`, single-thread executor + `shutdown()`, two-stage GPU→CPU fallback + circuit-breaker, `ImageProcessingOptions` rotation. |
| **Modify** | `app/src/main/java/com/jumpropeai/camera/PoseAnalyzer.kt` | Use `PoseProviderFactory.create(LIVE_FAST)`, `@OptIn(ExperimentalGetImage::class)` zero-copy `imageProxy.image`, upright `effW/effH`, attach `inferenceMs` to `PoseFrame`. |
| **Modify** | `app/src/main/java/com/jumpropeai/ui/components/CameraPreview.kt` | Dispatch `runCatching { analysisExecutor.execute { poseAnalyzer.close() } }` in `onDispose` before `shutdown()`. |
| **Modify** | `app/src/main/java/com/jumpropeai/video/VideoJumpAnalyzer.kt` | `PoseProviderFactory`, `STUDIO_FAST` zero-copy NV21, `STUDIO_HEAVY_VAR` 5-slot `Channel` double-buffering + direct `<= 320px` ARGB + `IdleFrameGate` + `isIdleSkipped` bypass + `effectiveInputFps` + `PoseStrideInterpolator` + 2-slot preview copy + early `close()` + v18.1 labels. |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/OpticalRopeTracker.kt` | Add `resetPrevFrame()` helper called on `IDLE → ACTIVE` transition. |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/KineticTrickCoach.kt` | Remove `KineticMove.EB_CROSS` enum and `isEbCross` branch. |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/trick/TrickClassifier.kt` | Remove `EB_CROSS` from `TIER_A_ACTIVE_MOVES`, delete dead `ringEbZ`, fold arm logit index 2 into `CRISS_CROSS`. |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/temporal/TemporalCore.kt` | Update KDoc comment for arm-topology logit index 2 (`RESERVED`). |
| **Modify** | `app/src/main/java/com/jumpropeai/ai/signal/KinematicSignalExtractor.kt` | Remove stale `EB Cross` comment on line 167. |
| **Modify** | `app/src/main/java/com/jumpropeai/debug/SessionDiagnosticLogger.kt` | Append `pose_ms` CSV column, update header to v18.1, add Studio summary telemetry fields. |
| **Modify** | `app/src/main/java/com/jumpropeai/JumpRopeViewModel.kt` | Pass `poseFrame.inferenceMs` and `poseFrame.capabilities.backendName` to `SessionDiagnosticLogger`. |
| **Modify** | `app/build.gradle.kts` | Add `com.google.mlkit:pose-detection:18.0.0-beta5`; add `"tflite"` to `noCompress`. |
| **Modify** | `app/proguard-rules.pro` | Add ML Kit Fast keep rules; fix `com.jumpropeai.ai.KineticMove` package. |
| **Modify** | `app/src/androidTest/java/com/jumpropeai/ai/ReleasePoseSmokeTest.kt` | Update for `MlKitFastPoseProvider` + `StudioPoseProvider` (`pose_landmarker_full.task`). |
| **Modify** | `app/src/test/java/com/jumpropeai/ProV6EngineTest.kt` | Update line 137 expected `KineticMove.entries.size` from `20` to `19`. |
| **Modify** | `app/src/test/java/com/jumpropeai/ai/TrickClassifierV18Test.kt` | Assert crossed-arm jumps classify as `CRISS_CROSS` regardless of Z or index-2 logits. |
| **Add** | `app/src/test/java/com/jumpropeai/ai/pose/IdleFrameGateTest.kt` | Unit tests for block-max luma, `cleanWhip` wake, muted video, cooldown, heartbeat. |
| **Add** | `app/src/test/java/com/jumpropeai/ai/pose/PoseMappingAndInterpTest.kt` | Unit tests for upright rotation projection (0°/90°/180°/270°), ML Kit mapper, and `PoseStrideInterpolator`. |
| **Add** | `docs/designs/ai_engine_v18_1_hybrid_pose_speedup.md` | Publish approved v18.1 design doc. |
| **Modify** | `docs/designs/SITEMAP.md` | Register v18.1 design doc. |
| **Modify** | `docs/designs/ai_engine_v18_overhaul.md` | Add "Amended by v18.1" banner referencing Sections 5.2 and 6.1. |

### 8.3 Verification Plan

1. **JVM Unit Tests:** `./gradlew testDebugUnitTest`
   - `IdleFrameGateTest`, `PoseMappingAndInterpTest`, `ProV6EngineTest`, `TrickClassifierV18Test`, `IjrcSprintDecoderTest`, `Jvx8AndOnnxParityTest`, `RealVideosBenchmarkTest` — all green.
2. **Release APK Audit:** `./gradlew assembleRelease`
   - Verify `unzip -l app/build/outputs/apk/release/*.apk` contains only `lib/arm64-v8a/*.so`, zero `.so` conflicts, `pose_landmarker_full.task` and `.tflite` stored uncompressed, `lite`/`heavy` `.task` removed, and net APK size reduced by ~16–20 MB.
3. **On-Device Acceptance (Redmi Note 9, Helio G85):**
   - Live Camera: `>= 24 FPS` steady, `pose_ms <= 35 ms`, zero CameraX freeze on tab switch.
   - Video Studio Fast: `<= 0.6x` video duration.
   - Video Studio Heavy VAR: `<= 1.2x` video duration (`<= 31.7 s` on the 26.4 s reference clip), `52/52` jumps preserved, diagnostic CSV logs `MEDIAPIPE_FULL_GPU` (or `MEDIAPIPE_FULL_CPU_FALLBACK` + reason), `pass0_skipped_frames`, `pose_strided`, and `realtime_factor`.
