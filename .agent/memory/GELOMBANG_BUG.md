# Gelombang Bug (Jumpvex Full-App Clean Sweep Tracker)

Single source of truth for the MECE 8-wave full-app bug-hunting and zero-regression hardening campaign across Jumpvex.

## Campaign Scope & Protocol

- **Total Scope (Verified 2026-12-19):** 102 production files (51,949 LOC) — 91 Android Kotlin files (47,022 LOC), 3 Rust/JNI files (3,695 LOC), 5 GitHub Actions CI workflows (926 LOC), and 3 Build/ProGuard/Manifest files (306 LOC).
- **Mandatory Skills:** Load `.agent/skills/jumpvex-quality-control/SKILL.md` (with `references/audit-to-the-bone.md`, `references/industrial-bug-hunting.md`, `references/line-by-line-audit.md`) and `.agent/skills/coding-engineering/SKILL.md` alongside domain skills (`jumpvex-dsp-hardware`, `jumpvex-android-ui`, `android-ui-ux-2026`, `jumpvex-release-security`, `feature-schema-parity`).
- **Ratchet Discipline (1 Wave = 1 Verified Cycle):**
  1. **Hunt (Read-Only, Mode B + Mode D):** Line-level proof before reporting (`< 10%` false-positive bar via path-feasibility + concrete triggering witness). Do not edit source files during the Hunt phase.
  2. **Fix + Catching Tests (Mode A + Gate 5):** Minimal surgical fixes plus mutation-guided catching tests. Never delete, `@Ignore`, or weaken assertions just to turn CI green.
  3. **Local Verification (Gate 4):** Run `./gradlew testDebugUnitTest --no-daemon`, `cargo test` (if Rust touched), `python3 .agent/skills/jumpvex-quality-control/scripts/qc_static_gate.py`, `python3 .agent/scripts/verify_schema_parity.py`, `python3 .agent/scripts/check_zero_gc.py`, `python3 training/vm_pipeline/verify_governance_lock.py`, and `python3 training/vm_pipeline/eval_holdout.py --check-only`.
  4. **Commit, Push & CI Green (Gate 6):** Push to `origin/main` and confirm both `Jumpvex Agent & Parity Gates` and `Jumpvex Android CI & Release` pass before advancing to the next wave.
  5. **Real-Device Smoke Check (Mode C):** Every 2 waves, run a 3-4 point smoke test on Xiaomi Redmi Note 9 (Helio G85, 4 GB RAM, `arm64-v8a`).
- **Critical Environment & Guardrail Notes:**
  - **JVM Unit Test Dependencies:** `app/build.gradle.kts` (`minSdk = 24`, `versionName = "8.3.2"`) includes ONLY `onnxruntime` and `junit:4.13.2` in `testImplementation` (NO `org.json:json` and NO Robolectric). JVM unit tests must not invoke Android `org.json` stubs.
  - **Watermark Zero-Touch:** Never modify watermark visual styling, layout, or branding in `WatermarkTemplate.JUMPVEX_SIGNATURE` or `WorkoutCardRenderer.kt`.
  - **Immutable Eval Surface:** Never edit locked ML evaluation scripts/manifests without explicit user approval and `[ALLOW-EVAL-EDIT]`.
  - **Termux Bundle Note (if syncing via Android Termux):** Always extract zip bundles into `$TMPDIR` (never `/tmp`, which does not exist in Termux).

## Completed Waves (Pushed to `origin/main`, Rust + 287/287 Unit Tests PASS)

- [x] **Pilot Mode D (`4a95d18`) — Sidecar / ONNX / Mini-VAR Pilot:**
  - Fixed `TemporalCore.kt` scientific-notation float parsing regex.
  - Hardened `MiniVarCacheStore` with v2 fingerprint, path sanitization, and stale `.jvxvar` deletion.
  - Hardened `SidecarPoseCache` with `ch.force(true)` durability and `.tmp` cleanup.
  - Fixed `aggregateChunkGateProb` to use length-weighted aggregation.
  - **Carried-Over Note for Wave 3:** Verify `.jvxvar` header/fingerprint validation before taking the Fast-Path at `VideoJumpAnalyzer.kt:686`.
- [x] **Wave 1 (`b5178de` + CI test offset fix `6ed7e22`) — Rust JNI & Native Bridge (5,345 LOC):**
  - Files: `app/src/main/rust/src/lib.rs`, `Cargo.toml`, `config.toml`, `app/src/main/java/com/jumpropeai/nativebridge/JumpvexNativeBridge.kt`.
  - Fixes: (1) `filterSeriesDirect` honors `-5` shifted overlap rejection, (2) HPSS `f64`/`Double` multiply before `sqrt` prevents `+Inf` overflow, (3) `roundHalfAwayFromZero` Optical ROI parity between Kotlin fallback and Rust `f32::round`, (4) `RopePhaseKalmanSolver::from_state` + Kotlin fallback upper covariance clamp (`1e6`).
  - Tests: Added `JumpvexNativeBridgeTest.kt` (byte offset `initialized = 28` / float index 7 fixed in `6ed7e22`) + 2 Rust catching tests.
- [x] **Wave 2 (`2e115bf`) — Export, Bitmap OOM, SQLite & Update (3,637 LOC):**
  - Files: `share/`, `data/`, `update/`.
  - Fixes: (1) `NaN`/`Inf` sanitization on `calories`/`avg_height_cm`/`avg_rsi` in SQLite, JSON, and `computeStats`, (2) per-entry `runCatching` in `readFromFileOrNull` + `fd.sync()` + `.tmp` cleanup in `finally`, (3) `ClipData.newRawUri` FileProvider URI grant + `FLAG_ACTIVITY_NEW_TASK` + UTC/escaped CSV export, (4) `VideoWatermarkExporter` `AtomicReference` `cancelAction`, prevent `ExportHandle.scope` leak, close `cancel()` vs `saveVideoToGallery` race, (5) `WorkoutSqliteStore` transactional `COUNT(*)` and `limit` clamp, `WorkoutCardRenderer.saveToGallery` API < 29 `compress` return check + `MediaScanner`, and `AppUpdateChecker` SemVer pre-release upgrade + `https://` scheme check.
  - Tests: Added `WorkoutHistoryRepositoryTest.kt` and `AppUpdateCheckerTest.kt`.

- [x] **Wave 3 (`b19e238`, CI PASS runs `50380790266` & `50380790359`) — Video Studio & Temporal AI (6,797 LOC, 12/12 fixes + 9 catching tests):**
  - Scope: `VideoJumpAnalyzer.kt`, `MiniVarPanel.kt`, `SidecarTelemetryCache.kt`, `LiveCausalJvx10Core.kt`, `LiveCausalJvx9Core.kt`, `LiveCausalJvx8Core.kt`, `TemporalCore.kt`.
  - Fixes (`W3-01..W3-12`): (1) Even-dimension clamped YUV420->NV21 copy preventing odd-video `IndexOutOfBoundsException`, (2) Main-thread non-blocking `releaseStudioSession()` + cancellable 150ms `f.get()` poll + `worker0StillRunning` cleanup guard, (3) Single-worker Heavy VAR `miniVarCollector.observePoseFrame` wiring + 720p-normalized `computeEyeScaleConfidence`, (4) `telemetryCapReached` >10-min tail jump preservation + `SidecarTelemetryCache.writeSidecar` pre-write `MAX_FRAME_COUNT`/`.isFinite()` guards, (5) Non-finite wrist/torso/crop guards in `MiniVarEvidenceCollector`, (6) `MiniVarCacheStore.isValidForFingerprint` + `fd.sync()`/`ATOMIC_MOVE` + Fast-Path non-clobber & `POSE_ONLY` persistence, (7) Zero-GC 512-pt radix-2 FFT + triangular mel filterbank + standardized Ch1 flux + neutral short-clip tail padding, (8) Fast-Path `ensureAudioReady()` before replay + `FusionEngine` wiring + `proPrecisionEnabled`/`flipTtaEnabled` cache gate, (9) `ENCODING_PCM_FLOAT` + Mini-VAR audio `NaN` sanitization, (10) `LiveCausalJvx10Core` `Double` `rmsNormInto` + `!nextS.isFinite()` flush + `Jvx9`/`Jvx8` `safeRelu`, (11) `NativeRuntimeGuard` around `MiniVarOnnxRunner` + `ensureActive()` checkpoints + `!isDegradedFallback` primary ONNX guard, (12) `previewSrc` smart-cast cleanup + `LiveTemporalLoader` `failLoudOnError` propagation.
  - Tests: Added `Wave3AuditRegressionTest.kt` (9 pure-JVM JUnit4 catching tests).
- [x] **Phase 0 (`4dfb210`, CI PASS) — Industrial 4-Layer Edge Contract (Layers 1 & 4 — Coordinator-Local):**
  - Scope: `.agent/memory/ai_io_contract.json`, `.agent/scripts/verify_schema_parity.py`, `.agent/memory/AI_IO_CONTRACT_MAP.md` (auto-generated via `--write-map`), `.agent/scripts/test_verification_gates.py`.
  - Implemented: (1) Layer 1 single-source contract validating 24-ch `JVF8` names/order + 24 Kotlin clamp bounds + 17 Mini-VAR constants + 11 Rust JNI functions + 5 Android hardware sensors, (2) Layer 4 string-aware Kotlin pipe wiring & dead-field ratchet scanning 65 `JumpRopeUiState` fields (63 UI-wired, 2 VM-internal, 0 dead/write-only) and 43 `ai/`+`video/` data classes (328 fields: 282 prod-wired, 18 test-only, 28 tracked orphan debt, 0 new regressions) with Min-Section Readiness reporting.
  - Deferred to Wave 4A: Layer 2 (paired golden-vector `extract_poses.py` vs `KinematicSignalExtractor.kt` JUnit parity) and Layer 3 (schema-driven synthetic boundary/NaN/Inf fuzz in JUnit).
- [x] **Wave 6 (`87d3b8e`, CI PASS) — 60 FPS Canvas & Kalman Math (2,911 LOC, 8/8 fixes + 7 catching tests — Coordinator-Local):**
  - Scope: `ui/shared/` (`KinematicContinuityGuard.kt`, `PoseRenderSmoother.kt`, `RopePhaseKalmanSolver.kt`, `SkeletonStyleRenderer.kt`).
  - Fixes (`W6-01..W6-08`): (1) `computeTopRightCornerPipRect` empty-range `IllegalArgumentException` fix for `canvasWidth < 320f` + `.isFinite()` guards on `computeTransform`/`computeTopRightCornerPipRect`, (2) `RopePhaseKalmanSolver` finite `gain`/`phaseGain` guards preventing permanent `p11 = NaN` poisoning + strict `[0, 2*PI)` `wrapToTwoPi`, (3) overflow-safe `absDiffLong` in `findNearestPoseFrame`/`resolveBracketingPoseFrames` preventing `Long.MIN_VALUE` wrap, (4) `lerpArgb(NaN)` guard + `dtMs == 0L` pause guard preserving wrist motion ribbons + `drawInterpolated` `frameA -> frameB` fallback & finite `fadeAlpha`, (5) `PoseRenderSmoother` mirror-mismatch snap + finite `alpha`/One-Euro params + `normZ` NaN recovery, (6) `sortSegmentsByDepthDescending` NaN-safe ordering, (7) `updateAirborneGlowEnvelope` + ponytail pause freeze (`dtSec = 0f`) and backward-seek reset, (8) `computeRopeCatenary3D` finite wrist sanitization + `drawRopePhaseArc` finite bounds + finite alpha guards in `renderCurrentSmootherState`.
  - Tests: Added `Wave6UiSharedRegressionTest.kt` (7 pure-JVM JUnit4 catching tests).

## Pending Waves (Execute Sequentially, Update This File After Each Wave)

### Gemini Carbon Quota & Sub-Wave Splitting Rule (Verified 2026-12-19)

- **Sweet Spot:** `~4,500-6,000 LOC` per Gemini Carbon READ-ONLY audit run (`~40-50%` of 5-hour quota; Wave 3's 6,797 LOC consumed ~50%). Never dispatch `> 7,000 LOC` in a single Carbon prompt.
- **0% Carbon Quota (Coordinator-Local):** Execute **Wave 6** (`2,911` LOC), **Wave 8** (`1,232` LOC), and **Wave 5** (`4,897` LOC) directly in Coordinator without spending Carbon quota.
- **High-Leverage Carbon Sub-Waves:** Split **Wave 4** (`4A`/`4B`) and **Wave 7** (`7A`/`7B`/`7C`) into `~4,500-6,000 LOC` chunks.
- **Contract-First Carbon Brief Rule:** Always regenerate `.agent/memory/AI_IO_CONTRACT_MAP.md` (`python3 .agent/scripts/verify_schema_parity.py --write-map`) and attach the relevant I/O & tracked-orphan-debt slice to every `4A`, `4B`, and `7A-7C` Carbon audit brief.

- [x] **Wave 4A (pending CI) — AI Input Pipe + Layer 2/3 Contract Tests + Parity Verifier BS-01..BS-06 Closure (4,438 LOC, 7/7 fixes — Coordinator-Local):**
  - Scope: `ai/pose/` + `ai/signal/` (13 production files), `extract_poses.py` 24-ch `JVF8` parity, Layer 2 (`Jvf8FeatureParityTest.kt` + `jvf8_golden_vectors.tsv`), Layer 3 (`Jvf8BoundaryFuzzTest.kt`), and `.agent/scripts/verify_schema_parity.py` (`BS-01..BS-06`).
  - Fixes (`W4A-01..W4A-07`): (1) `KinematicSignalExtractor` `torsoNormalizedZ` NaN guard in `gated()` & `ch[12]`, (2) Zero-GC finite guard on distal confidences in `ch[15]` & `meanDistalConf`, (3) `ProBiomechanicalPoseLock.rtsZeroPhaseKalmanSmooth` NaN confidence sanitization before `max(..., 0.45f)`, (4) `DynamicPersonCropper` & `enforceGroundPlaneFloorLock` finite parameter guards preventing `roundToInt()` NaN crash and silent floor-lock bypass, (5) `IdleFrameGate` seek-back timestamp reset & `audioCursor` rewind, (6) `PhysicalScaleCalibrator.observeStandingFrame` backward-timestamp reset & `[MIN_MM_PER_PIXEL, MAX_MM_PER_PIXEL]` clamp, (7) `PoseStrideInterpolator` clean null smart-cast eliminating CI compiler warnings + finite `minConfidence` guard.
  - Contract & Blind-Spot Closure (`BS-01..BS-06`): Expanded Layer 4 wiring scan to all 12 Kotlin packages (`84` structs / `549` fields) with property-access regexes, added Python `np.clip` 24-ch bounds verification, cross-checked 11 Rust `lib.rs` JNI exports + 7 model assets, closed 25-ch silent bypass (`kt_num < 4`), added `--check-map` stale-map gate, and promoted Layers 2 & 3 to `ENFORCED_IN_JVM_TESTS`.
- [ ] **Wave 4B — AI Output Pipe: Decoder, Fusion, Optical & Tricks (~6,000 LOC — Gemini Carbon Sub-Wave):**
  - Scope: `ai/decoder/` (`ModeDecoder`, `SessionConsensusGate`), `ai/trick/` (`TrickClassifier`), `ai/` root (`AiEngineSession`, `FusionEngine`, `JumpDetector`, `OpticalRopeTracker`, `NeuralVarEngine`, `KineticTrickCoach`, `PlyometricAnalyzer`, `RopeAngularVelocityEngine`, `SplitBattleArenaEngine`, `TouchlessGestureController`).
  - Focus: Viterbi HMM + Semi-Markov DP edge cases, legacy 20-ch `ch[19]` bleed, state reset symmetry, and mirror/padding invariance.
- [x] **Wave 5 — Audio, Sensor, Camera & System (5,345 LOC, 15 tests — Coordinator-Local — PENDING CI):** 12 verified fixes (`W5-01`..`W5-12`: `SessionDiagnosticLogger` shared daemon IO + FIFO drain + ZIP entry dedup, `StftAudioEngine` & `NeuralAudioRopeIsolator` NaN/Inf sanitization, 4-file backward-timestamp cooldown recovery, `PoseAnalyzer` post-close guard, `MetricsTracker` NaN weight/window guard, `WorkoutModeEvaluator` negative-elapsed clamp, `MonotonicClockSync` audio frame-delta overflow guard, `PacemakerSynthesizer` token-checked visual beat loop, `AudioFeedbackManager` TTS init/release lock + 12s watchdog, `OpticalHeartRateScanner` finger-lift IBI/variance reset, `ThermalGovernor` synchronized post-stop guard) + `Wave5ForensicCatchingTest.kt`.
  - Scope: `audio/` (`StftAudioEngine`, `NeuralAudioRopeIsolator`, `BeatSyncEngine`, `PacemakerSynthesizer`, `AudioFeedbackManager`, `DoubleClapDetector`, `CaptureGeneration`), `sensors/` (`PocketImuEngine`, `OpticalHeartRateScanner`), `camera/` (`PoseAnalyzer`, `Camera2Policy`), `sync/`, `system/`, `debug/`, `metrics/`, `workout/`.
  - Focus: 200 Hz audio whip pipe integrity, `AudioRecord` deadlock/buffer overrun, non-monotonic PTS, Camera2 `LEGACY` Auto-AE fallback, and Android 15 ForegroundService compliance.
- [ ] **Wave 7A — Live AI Orchestrator & Studio Player (~4,500-5,500 LOC — Gemini Carbon Sub-Wave):**
  - Scope: `ui/JumpRopeViewModel.kt` (2,220 LOC), `MainActivity.kt`, `ui/studio/` (4 files).
  - Focus: Live AI <-> UI race conditions, mode/camera state resets, coroutine/flow leaks, `BackHandler`, and Studio player desync.
- [ ] **Wave 7B — Main Screen & Theme (~4,500-5,500 LOC — Gemini Carbon Sub-Wave):**
  - Scope: `ui/JumpRopeScreen.kt`, `ui/theme/`.
  - Focus: Recomposition storms, Android 15/16 edge-to-edge `WindowInsets`, and `VideoAnalyzerScreen.kt:385` compiler warning.
- [ ] **Wave 7C — Shared UI Components (~4,500-5,500 LOC — Gemini Carbon Sub-Wave):**
  - Scope: `ui/components/` (11 files).
  - Focus: Zero-GC Canvas animations, recomposition guards, and touch-target / lifecycle safety.
- [x] **Wave 8 (pending CI) — Build, ProGuard/R8, Manifest & CI/CD (1,232 LOC, 6/6 fixes — Coordinator-Local):**
  - Scope: `app/build.gradle.kts`, `app/proguard-rules.pro`, `app/src/main/AndroidManifest.xml`, `.github/workflows/release.yml`, `.github/workflows/agent-gates.yml`, `.agent/scripts/verify_gradle.sh`.
  - Fixes (`W8-01..W8-06`): (1) OWASP MASVS `allowBackup="false"` & `usesCleartextTraffic="false"` in `AndroidManifest.xml`, (2) Full RELRO (`-Wl,-z,relro,-z,now`) in `release.yml` & `build.gradle.kts` plus strict `readelf -lW` 16 KB (`0x4000`) LOAD + `GNU_RELRO` CI gate replacing `|| true`, (3) `agent-gates.yml` `--check-map` enforcement + `app/src/test/**` and `app/src/main/assets/models/**` path triggers, (4) `timeout-minutes: 30` & `set -euo pipefail` in `release.yml`, (5) `${TMPDIR:-/tmp}` lock path in `verify_gradle.sh` for Termux compatibility, (6) `noCompress` `jvx10` + ProGuard keep for `BodyLandmark`.
