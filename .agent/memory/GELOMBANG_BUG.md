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

## Completed Waves (Pushed to `origin/main`, Rust + 278/278 Unit Tests PASS)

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

## Pending Waves (Execute Sequentially, Update This File After Each Wave)

- [x] **Wave 3 — Video Studio & Temporal AI (6,797 LOC, 12/12 fixes + 9 catching tests — Pending CI Push):**
  - Scope: `VideoJumpAnalyzer.kt`, `MiniVarPanel.kt`, `SidecarTelemetryCache.kt`, `LiveCausalJvx10Core.kt`, `LiveCausalJvx9Core.kt`, `LiveCausalJvx8Core.kt`, `TemporalCore.kt`.
  - Fixes (`W3-01..W3-12`): (1) Even-dimension clamped YUV420->NV21 copy preventing odd-video `IndexOutOfBoundsException`, (2) Main-thread non-blocking `releaseStudioSession()` + cancellable 150ms `f.get()` poll + `worker0StillRunning` cleanup guard, (3) Single-worker Heavy VAR `miniVarCollector.observePoseFrame` wiring + 720p-normalized `computeEyeScaleConfidence`, (4) `telemetryCapReached` >10-min tail jump preservation + `SidecarTelemetryCache.writeSidecar` pre-write `MAX_FRAME_COUNT`/`.isFinite()` guards, (5) Non-finite wrist/torso/crop guards in `MiniVarEvidenceCollector`, (6) `MiniVarCacheStore.isValidForFingerprint` + `fd.sync()`/`ATOMIC_MOVE` + Fast-Path non-clobber & `POSE_ONLY` persistence, (7) Zero-GC 512-pt radix-2 FFT + triangular mel filterbank + standardized Ch1 flux + neutral short-clip tail padding, (8) Fast-Path `ensureAudioReady()` before replay + `FusionEngine` wiring + `proPrecisionEnabled`/`flipTtaEnabled` cache gate, (9) `ENCODING_PCM_FLOAT` + Mini-VAR audio `NaN` sanitization, (10) `LiveCausalJvx10Core` `Double` `rmsNormInto` + `!nextS.isFinite()` flush + `Jvx9`/`Jvx8` `safeRelu`, (11) `NativeRuntimeGuard` around `MiniVarOnnxRunner` + `ensureActive()` checkpoints + `!isDegradedFallback` primary ONNX guard, (12) `previewSrc` smart-cast cleanup + `LiveTemporalLoader` `failLoudOnError` propagation.
  - Tests: Added `Wave3AuditRegressionTest.kt` (9 pure-JVM JUnit4 catching tests).
- [ ] **Wave 4 — Core AI, Pose, Signal & Decoder (11,904 LOC, 30 tests):**
  - Scope: `ai/` (`KineticTrickCoach`, `OpticalRopeTracker`, `NeuralVarEngine`), `ai/pose/`, `ai/signal/`, `ai/decoder/`, `ai/trick/`.
  - Focus: Clamping order bugs, legacy 20-ch `ch[19]` bleed, divide-by-zero / `NaN` propagation, state reset symmetry, mirror/padding invariance, and CI compiler warnings `Condition is always 'true'` at `PoseStrideInterpolator.kt:116` and `311`.
- [ ] **Wave 5 — Audio, Sensor, Camera & System (4,897 LOC, 12 tests):**
  - Scope: `audio/`, `sensors/`, `camera/`, `sync/`, `system/`, `debug/`, `metrics/`, `workout/`.
  - Focus: Hardware/resource leaks on background/pause, `AudioRecord` deadlock or buffer overrun, non-monotonic PTS handling, Camera2 `LEGACY` Auto-AE fallback, and Android 15 ForegroundService compliance.
- [ ] **Wave 6 — 60 FPS Canvas & Kalman Math (2,911 LOC, 0 tests):**
  - Scope: `ui/shared/` (`SkeletonStyleRenderer`, `RopePhaseKalmanSolver`, `PoseRenderSmoother`).
  - Focus: Zero-GC 60 FPS hot path, `NaN`/`Inf` freeze guards, coordinate bounds, and adding baseline unit tests (currently 0 tests).
- [ ] **Wave 7 — Compose UI, ViewModel & Studio Player (14,778 LOC, 9 tests):**
  - Scope: `ui/` (`JumpRopeScreen`, `JumpRopeViewModel`), `ui/components/` (11 files), `ui/studio/` (4 files), `ui/theme/`, `MainActivity.kt`.
  - Focus: Recomposition storms, coroutine/flow leaks, `BackHandler` consistency, Android 15/16 edge-to-edge `WindowInsets`, background/resume player desync, and CI compiler warning `Condition is always 'true'` at `VideoAnalyzerScreen.kt:385`.
- [ ] **Wave 8 — Build, ProGuard/R8, Manifest & CI/CD (1,232 LOC):**
  - Scope: `app/build.gradle.kts`, `app/proguard-rules.pro`, `app/src/main/AndroidManifest.xml`, `.github/workflows/*.yml`, `.agent/scripts/*.py`.
  - Focus: R8 stripping JNI/ONNX/Parcelable classes, permission declarations, NTFS-safe artifact names, shell exit-code masking (`set -euo pipefail`), and GitHub Actions deprecations.
