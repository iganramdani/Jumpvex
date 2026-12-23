# Jumpvex v10.0.0 — Pure Freestyle Foundation & Release Contract

- **Status:** Active Engineering Foundation (Wave 1, Wave 2, and Track 4 Safe Merged on `main`; Pending Physical Smoke Test + `v10-M2` / `v10-M4`)
- **Last Updated:** 2026-12-24 (Synced to `main` @ `bd34d0d`)
- **Author:** iganramdani
- **Baseline Release:** `v9.0.0` (`versionCode = 52`, commit `edfbcf1` + docs/web `af08782`)
- **Target Release:** `v10.0.0` (`versionCode = 53`)
- **Target Hardware Baseline:** Xiaomi Redmi Note 9 (MediaTek Helio G85, Android 12, 4 GB RAM, `arm64-v8a`, 16 KB ELF page-aligned)

## 1. Objective & Scope

`v9.0.0` established Jumpvex's **Pure Freestyle** architecture (`24-ch JVF8`, `studio_ensemble_v20.onnx`, `live_causal_v22.jvxmodel`, Mini-VAR `v3` `0.9638` AUROC, and the shared 16 KB-aligned Rust SSoT core with `26 JNI / 23 PyO3` bindings), achieving **`94.57%` StrictAcc / `0` FP** on the 26-video Hold-Out benchmark and **`105/105`** exact parity on `bug_test_video.mp4`.

`v10.0.0` focuses on four measurable, non-speculative engineering upgrades:
1. Eliminating false trick classifications via physical kinematic gating before retraining real trick heads.
2. Closing Pro Precision *under-count* gaps on fast/low-quality clips while lifting OOF-170 recall without sacrificing `0` FP.
3. Expanding the shared Rust SSoT core to cover trick kinematic gating and remaining drift-sensitive decoding logic.
4. Shipping trained Pure Freestyle trick heads (`ch 5..18`) and per-trick visual markers in the `0.2x` Slow-Mo VAR Studio.

### Locked Architectural Decisions (2026-12-23)
- **Pose Backbone:** Keep **MediaPipe Pose Full** (`9.0 MB`, Apache-2.0, 33-pt + 3D Z).
- **Feature Schema:** **NO-GO** on expanding `24-ch -> 32-ch` now; purify 24-ch JVF8 parity, `train_v20.py` integrity, and HN5/HN4 dataset balance first.
- **Track 5 (Muse UI/UX):** Permanently removed per product scope decision.
- **Audio Causality (`P2R-02`):** Intentionally deferred to the `v10-M2` `.jvxbin` cache rebuild so existing caches and `v9.0.0` models experience zero training-serving skew.

## 2. Hard Release Gates (Non-Negotiable Exit Criteria)

`v10.0.0` (`versionCode = 53`) MUST NOT be tagged until every gate below passes empirically:

| Gate | Baseline (`v9.0.0`) | Target (`v10.0.0`) | Verification Source |
| :--- | :---: | :---: | :--- |
| **26-Video Hold-Out StrictAcc / FP** | `94.57%` / `0` FP | **`>= 95.0%` / `0` FP** | Locked `eval_holdout.py` + `eval_dual_veto_parity.py` |
| **170-Video OOF Pure Freestyle** | `82.27%` / `45–50` FP | **`>= 86.0%` / `<= 35` FP** | Locked 5-fold OOF parity audit |
| **Golden Clip Trick Precision** | `105/105` jumps (`CRISS_CROSS` FP unfixed) | **`105/105` jumps, `0` false `CRISS_CROSS`** | Physical G85 `bug_test_video.mp4` + JVM regression test |
| **Redmi Note 9 Live Runtime** | `0.02–0.17 ms`, `13–32 MB` heap, `0` dropped | **`<= 0.25 ms`, `<= 40 MB` heap, `0` dropped** | Physical Helio G85 `devRelease` CSV/blackbox logs |
| **Cross-Language Parity & ABI** | `26 JNI / 23 PyO3`, 16 KB aligned | **100% `cargo test` + CI parity PASS, 16 KB aligned** | GitHub Actions CI + Rust SSoT gate |

## 3. Standing Invariants & Guardrails

- **Preserve `devRelease`:** Never remove or weaken `devRelease` (`com.jumpropeai.dev`) in `app/build.gradle.kts` or `.github/workflows/release.yml`.
- **Watermark Zero-Touch:** Do not modify `WorkoutCardRenderer.kt`.
- **Immutable Eval Surface:** Do not modify `calibrate_ai08.py`, `eval_holdout.py`, `verify_governance_lock.py`, or hold-out manifests without explicit `[ALLOW-EVAL-EDIT]`.
- **Zero-GC Hot Path:** Maintain zero per-frame heap allocations inside 30/60 FPS vision and 200 Hz audio loops.
- **No Replay of Retired Regressions:** Honor the permanently retired ML configurations recorded in `.agent/STATE.md` (including `exp-078a` stacked synthetic invariance and unfloored full-weight HN4 flooding from `exp-081a`).
- **Isolated Worker Checkpoints:** External workers and automated waves must push frequent checkpoints to isolated `worker/<wave>` branches and open a PR — never push or merge directly to `main` without explicit approval.

## 4. Phased Execution Plan (Ordered Low-Risk -> High-Impact)

### Milestone `v10-M1`: Zero-Regression Trick Kinematic Gate (Android + Unit Tests) — CODE MERGED (Pending Physical G85 Smoke Test)
- **Root Cause Addressed:** Untrained ONNX trick logits (`ch 5..18`) and unconstrained single-frame overrides caused false `CRISS_CROSS` predictions on normal jumps (`bug_test_video.mp4` `sh_ratio < 0` count = `0`).
- **Scope:**
  - Gate ONNX and Live trick logits behind physical kinematic evidence in `VideoJumpAnalyzer.kt` and `TrickClassifier.kt` (permanently removing `TrickClassifier.TRICKS_ENABLED` kill-switch per Option A).
  - Downgrade unverified `DOUBLE_UNDER_CROSS` fallback (`cycleDtMs <= 489 ms`) to `REGULAR` instead of `CRISS_CROSS`.
  - Narrow `oldEvents` matching window from `350 ms` to `180 ms` and tighten `isEb2dNow` in `KineticTrickCoach.kt`.
  - Add deterministic JVM unit test confirming `armLogits[1] = 2.5f` on a normal jump resolves `REGULAR`, while genuine physical wrist crossing resolves `CRISS_CROSS`.
- **Exit Criteria:** `./gradlew testDebugUnitTest` PASS (VERIFIED on `main` CI) + physical Redmi Note 9 `bug_test_video.mp4` `105/105` with `0` false `CRISS_CROSS` (PENDING).

### Milestone `v10-M2`: `clean_v3` Gold Dataset, `P2R-02`, & Anti-Under-Count (`exp-082a`) — NEXT
- **Root Cause Addressed:** Pro Precision under-counted fast/blurry clips on physical G85 (`115858`: `31` vs GT `38`; `120310`: `41` vs GT `56`) and OOF Dead Pos (`045635_193` wide stance, `065845_547` tilted/low-lift).
- **Scope:**
  - Apply `P2R-02` (causal audio `ch16/ch17` alignment in `extract_poses.py`) together with the full `.jvxbin` cache rebuild so training and serving stay skew-free.
  - Stage `ExtraTrain_HN5_Boxing_Footwork` (`+286` Gold HN, 4-Ref verified, `0%` Silver, `0` leaks) to `MyDrive/Jumpvex/extratrain/sources/` and merge with `clean_v2` (`845` clips) into **`clean_v3`** (`1,131` Extra + `170` Core = **`1,301` Gold clips**).
  - Run 2-Fold screening for `exp-082a` on Colab T4 + Post-Train X-Ray v2 combining targeted HN5 Boxing/Footwork with down-weighted HN4 Cardio/Dance to avoid the `-8.9 pp` Hold-Out recall drop observed in `exp-081a`.
  - Promote to full 5-Fold on Kaggle GPU T4 x2 only if 2-Fold screening beats `exp-077a` cleanly on both recall and FP.
- **Exit Criteria:** 5-Fold `exp-082a` achieves `>= 86.0%` OOF-170 StrictAcc (`<= 35` FP) and `>= 95.0%` Hold-Out 26 StrictAcc (`0` FP).

### Milestone `v10-M3`: Rust SSoT Phase 2 (`app/src/main/rust/src/lib.rs`) — MERGED (`56d2603`, PR #1)
- **Rust Selection Criteria (When Rust Beats Kotlin/Python):**
  1. **Anti-Drift SSoT:** Logic shared across both Android runtime and Python training/eval where floating-point or rule divergence causes training-serving skew.
  2. **Helio G85 Hot-Path CPU & Zero-GC:** Dense per-frame (30–60 FPS) or 200 Hz array/matrix loops that benefit from ARM64 NEON SIMD and zero JVM heap allocations.
  3. **Pure Deterministic Math:** Numeric-in / numeric-out pipelines with zero dependency on Android SDK (`CameraX`, `MediaCodec`, `Canvas`, `SQLite`), where compute savings outweigh JNI boundary overhead.
- **Locked Tier-1 Migration Scope (COMPLETED — expanded from `26 JNI / 23 PyO3` to `35 JNI / 32 PyO3`):**
  1. **Priority 1 — Full 24-ch `JVF8` Extractor (`KinematicSignalExtractor.kt` `893 LOC` <-> `extract_poses.py`):** Unified 24-channel `JVF8` frame extraction in Rust JNI/PyO3 to eliminate training-serving skew bit-for-bit with Zero-GC.
  2. **Priority 2 — Trick Kinematic Gate (`TrickClassifier.kt` `827 LOC` + `VideoJumpAnalyzer.kt::resolveStudioOnnxMove` + 2D EB geometry in `KineticTrickCoach.kt`):** Unified kinematic gate, 2D EB geometry, `classifyMultiplicity`, and factorized trick log-odds in Rust.
  3. **Priority 3 — `SessionConsensusGate.kt` (`209 LOC`) & Remaining Online `ModeDecoder.kt` (`1,309 LOC`) Rules:** Unified online jump/session gating with offline Viterbi-DP in Rust SSoT.
- **Tier-2 Optional Bonus (Only if Live CPU/Latency Becomes a Bottleneck):**
  - `LiveCausalJvx10Core.kt` (`473 LOC`) / `LiveCausalJvx8Core.kt` / `LiveCausalJvx9Core.kt` (`ModernTCN + GRU` ARM64 NEON SIMD acceleration).
- **Tier-3 Deferred / Low Priority:**
  - `PlyometricAnalyzer.kt` (`582 LOC`) and `RopeAngularVelocityEngine.kt` (`396 LOC`) — pure math, but unused in Python training and lightweight on CPU in Kotlin.
- **Explicit Kotlin-Only Boundary (Do Not Port):**
  - Jetpack Compose UI (`ui/`), Android SDK/sensor/media orchestrators (`VideoJumpAnalyzer.kt` MediaCodec/threading glue, `PoseAnalyzer.kt`, `WorkoutForegroundService.kt`, `WorkoutSqliteStore.kt`, `AudioFeedbackManager.kt`), `WorkoutCardRenderer.kt` (Watermark Zero-Touch), `VideoWatermarkExporter.kt`, and lightweight per-frame scalar filters (`PocketImuEngine.kt`, `IdleFrameGate.kt`, `PhysicalScaleCalibrator.kt`, `PacemakerSynthesizer.kt`) where JNI crossing overhead outweighs native compute gains.
- **Exit Criteria:** 100% green CI across `cargo test`, PyO3 Python parity tests, `verify_schema_parity.py`, `check_zero_gc.py`, and Android `arm64-v8a` 16 KB builds (VERIFIED on `main` @ `56d2603`).

### Milestone `v10-M4`: Trained Freestyle Trick Heads & Slow-Mo VAR Studio UI — PENDING (`v10-M2` Dependency)
- **Scope:**
  - Train real Pure Freestyle trick supervision (`Criss-Cross`, `Double Under`, `Triple Under`, `Side Swing`, `Boxer Step`, `Toad`, `EB`) on `ch 5..18`.
  - Surface color-coded per-trick markers and combo summaries on the `0.2x` Slow-Mo VAR Studio scrubber and Media3 HUD export (without touching `WorkoutCardRenderer.kt`).
- **Exit Criteria:** Physical Redmi Note 9 smoke test passes across positive freestyle clips and hard-negative stress clips, followed by `v10.0.0` (`versionCode = 53`) release cut.

## 5. Forensic Audit: 24-ch JVF8 Kotlin vs. Python Drifts (`v10-M3` Priority 1)

Line-by-line audit of `app/src/main/java/com/jumpropeai/ai/signal/KinematicSignalExtractor.kt` (`893 LOC`) against `training/vm_pipeline/extract_poses.py` (`729 LOC`) identified 7 training-serving skew drifts unified by the Rust SSoT (`Jvf8ExtractorState`):

1. **Scale & Baseline EMA (`HIGH`):** Kotlin (`L443-445, L475-483`) uses `dt`-invariant `1 - exp(-dt/0.40)` and `1 - exp(-dt/0.80)` with a `>= 2.0 s` gap reset; Python (`L471-475`) uses fixed `0.08`/`0.04` weights with no gap reset (drifts 2x faster at 60 FPS).
2. **Foot One-Euro Filter (`HIGH`):** Kotlin (`L441-442, L863-891`) runs *after* `< 2`-frame dropout hold on a 16-frame rolling window (`O(16)`/frame) using per-frame `filterDtSec` with `>= 500 ms` gap reset; Python (`L389-405`) runs *before* dropout hold across the entire sequence with a single global median `dt_sec`.
3. **`ch[12]` `wristDiffZNorm` (`HIGH`):** Kotlin (`L512-515`) reads pre-normalized `torsoNormalizedZ` directly; Python (`L496-500`) divides raw pixel Z difference `(l_wr[2] - r_wr[2]) / scale`.
4. **`ch[15]` `meanDistalConf` (`MEDIUM`):** Kotlin (`L527-532`) clips each of the 4 distal confidences (`L/R ankle`, `L/R wrist`) to `[0, 1]` before averaging (`NaN`/`Inf` -> `0.0`); Python (`L504-508`) sums raw confidences first and clips afterward.
5. **Gap Reset on `ch[18]` & `ch[22]` (`MEDIUM`):** Kotlin (`L446-450`) resets `prevAnkMidY`, `prevHipMidX/Y`, and `emaHipVx2/Vy2` when `dt >= 500 ms` or `dt <= 0`; Python (`L519-554`) never resets across gaps.
6. **`ch[22]` `comVertKeRatio` EMA (`MEDIUM`):** Both Kotlin (`L580-581`) and Python (`L547-548`) use fixed `0.875/0.125` weights (FPS-dependent if not resampled to 30 FPS); Rust SSoT upgrades this to `dt`-invariant `1 - exp(-dt/0.2498)` (matches `0.125` at 30 FPS and stays invariant at 60 FPS).
7. **Kotlin-Only Derivatives & Resampler (`STRUCTURAL`):** 5-point causal Savitzky-Golay `hipVel/Accel`, `ankVel/Accel/Jerk`, `landingAsymmetryNorm`, `isTripJerkFlag`, `isWalkingStepFlag`, `wristZOffsetNorm`, and `resampleSequenceTo30Fps` exist only in Kotlin (`L161-224, L612-811`).

- **Python Blast Radius:** All 5 harvester scripts (`colab_harvest_extra_v2_hn.py`, `gha_harvest_hn_wave3_4ref_shard.py`, `gha_harvest_jumpscore_4ref_shard.py`, `kaggle_harvest_extra_v2_hn_shard.py`, `kaggle_harvest_gold_pos_var_shard.py`) call `extract_poses.extract_20ch_from_pose_tsv(...)` directly, so preserving its signature updates all 5 harvesters automatically with zero edits.
- **Locked Rust `Jvf8ExtractorState` Contract:** Adopt Kotlin's `dt`-invariant EMA, `2.0 s`/`500 ms` gap resets, per-landmark `[0, 1]` confidence clip, and Savitzky-Golay/trip/walk outputs; upgrade the 4 foot One-Euro filters to `O(1)` stateful per-frame filtering; expose an explicit `z_is_torso_normalized: bool` flag for `ch[12]` (`true` from Android `PoseFrame`, `false` from Python `poses/*.tsv`).

## 6. Execution Progress & Merged Milestones (`main` @ `bd34d0d`)

| Wave / PR | Commit | Scope | `main` CI Status |
| :--- | :---: | :--- | :---: |
| **Wave 1 (`v10-M3`, PR #1)** | `56d2603` | Rust SSoT Phase 2 Priorities #1–#3 (`35 JNI / 32 PyO3`, `+9 JNI / +9 PyO3`) | 4/4 GREEN |
| **Wave 2 (`v10-M1` + Tracks 1–3 + `P2R-01`, PR #2)** | `fd50eb2` | Option A (`TRICKS_ENABLED` removed), `T3-01/02/06`, `train_v20.py` (`T2-12/02/01`), `VideoJumpAnalyzer.kt` GPU/Turbo `IdleGate` + 3-slot channel + shared `Ref2`, `JumpRopeViewModel.kt` `P2R-01` `ch[18]` parity | 4/4 GREEN (`Jumpvex-APKs-dev-fd50eb2`) |
| **Track 4 Safe + `.agent/` Sync (PR #3)** | `bd34d0d` | Atomic ONNX/JSON writes + strict budget guards in `export_studio_ensemble.py`, `19/19` catching tests, Vulture dead-code fix, `.agent/STATE.md` & `jumpvex-worker.md` sync (`P2R-02` deferred to `v10-M2`) | 4/4 GREEN |

### Remaining Checklist to Tag `v10.0.0` (`versionCode = 53`)
- [ ] Physical Redmi Note 9 smoke test on `devRelease` APK (`Jumpvex-APKs-dev-fd50eb2`): `bug_test_video.mp4` `105/105` jumps, `0` false `CRISS_CROSS`, `<= 0.25 ms`, `<= 40 MB` heap, `0` dropped frames.
- [ ] `v10-M2`: Apply `P2R-02` + rebuild `.jvxbin` cache + merge `clean_v3` (`1,301` Gold) + run `exp-082a` 2-Fold Colab T4 & Post-Train X-Ray v2 -> 5-Fold Kaggle GPU T4 x2 (`>= 86.0%` OOF-170 / `>= 95.0%` Hold-Out 26 / `0` FP).
- [ ] `v10-M4`: Train Pure Freestyle trick heads (`ch 5..18`) + add per-trick markers to `0.2x` Slow-Mo VAR Studio UI (Watermark Zero-Touch) -> final G85 verification -> tag `v10.0.0`.
