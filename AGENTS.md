# Jumpvex Agent Entrypoints & Zero-Sprawl Map

## 1. Zero-Sprawl Rule (Enforced by CI: `verify_schema_parity.py --check-sprawl`)
- **Search -> Extend -> Parameterize -> Create Last.**
- NEVER create per-experiment runners (`colab_cli_exp*.py`), duplicate dataset mergers, or one-off `harvest-*.yml` workflows. Add a `--profile`, CLI flag, or `workflow_dispatch` input to the canonical file below.
- NEVER commit `.mp4`, `.npz`, `.pt`, `.onnx`, or large `.zip` files to git; keep datasets and checkpoints in Google Drive (`MyDrive/Jumpvex/`) or Kaggle.

## 2. Canonical ML & Harvest Entrypoints (`training/vm_pipeline/`)
- **Training Runner (Colab T4 / Local):** `jvx_train_runner.py` (`--exp-id`, `--config`, `--clean-master-dir`, `--folds`, `--champion-dir`)
- **Core Training Engine:** `train_v20.py`, `tslib_modules.py`, `ai08_calibration.py`, `flight_recorder.py`, `merge_oof.py`
- **Post-Train X-Ray v2:** `xray_oof.py`
- **Clean 4-Ref Dataset Merger:** `kaggle_merge_extra_train_master.py` (`--input-root` / `--input-dirs`, `--out-dir`, `--fail-if-empty`; enforces 0% legacy 3618, 0% Silver, mandatory Ref1+Ref2+Ref4)
- **Pre-Train Dataset Auditor:** `dataset_audit.py`
- **4-Referee Cloud VAR Panel:** `jgt_v13_var_4referee_panel.py` (imports `jgt_v13_var_3referee_panel.py`, `jgt_referee1_pose.py`, `jgt_referee2_wrist_handle.py`, `jgt_referee3_audio_whip.py`, `jgt_referee4_dinoraft.py`)
- **4-Referee Cloud VAR Runner & Kaggle Dispatcher (Colab / Kaggle):** `jgt_var_runner.py` (`--stage cpu | gpu | all | dispatch-kaggle`; enforces 100% real 4 AI Referees with fail-fast weight parity, locked MediaPipe `pose_landmarker_heavy.task` @ `--mp-max-side 640`, and direct Colab-to-Kaggle REST orchestration via `kaggle.json`)
- **Parameterized 20-Job GHA HN Swarm:** `gha_harvest_hn_wave3_4ref_shard.py` + `.github/workflows/harvest-4ref-hn-wave3-swarm.yml` (`--profile hn3_wave3 | hn4_cardio_dance`)
- **24-ch JVF8 Feature Extraction & ONNX Export:** `extract_poses.py`, `extract_jgt_sym108_raft_dino.py`, `export_and_verify.py`, `export_studio_ensemble.py`

## 3. Locked Files & Required Dependencies (DO NOT EDIT OR DELETE)
- **Locked Eval Files** (require explicit approval + `[ALLOW-EVAL-EDIT]`):
  - `training/vm_pipeline/calibrate_ai08.py`
  - `training/vm_pipeline/eval_holdout.py`
  - `training/vm_pipeline/verify_governance_lock.py`
  - `training/dataset/manifest_holdout20.tsv`
  - `training/dataset/ground_truth_holdout20.csv`
- **Required Dependency:** `training/vm_pipeline/train_v18.py` (imported by locked `calibrate_ai08.py` and `eval_holdout.py`).

## 4. Verification Gates
- Agent & Schema/Sprawl CI: `python3 .agent/scripts/verify_schema_parity.py --check-map --check-sprawl`
- Zero-GC Android Gate: `python3 .agent/scripts/check_zero_gc.py`
- Agent Unit Tests: `python3 -m unittest discover -s .agent/scripts -p "test_*.py" -v`
- Core ML Runner & Merger Tests: `PYTHONPATH=training/vm_pipeline python3 -m unittest training/vm_pipeline/tests/test_clean_master_and_runner.py -v`

## 5. Three-Language Architecture Ownership (`Kotlin` / `Rust` / `Python`)
- **Kotlin (`app/src/main/java/`):** Android app body only — Jetpack Compose UI, CameraX, `MediaCodec`/export, audio/IMU/PPG hardware listeners, Room/DataStore, ONNX Runtime / MediaPipe / ML Kit SDK runners, Blackbox telemetry, and the thin Zero-GC `JumpvexNativeBridge.kt` wrapper.
- **Rust (`app/src/main/rust/src/lib.rs` -> `jumpvex_core`):** Single source of truth for pure math, DSP, geometry, pooling, and 30-60 FPS hot-loops shared across Android JNI (`--features android`, 26 exports) and Python PyO3 (`--features python`, 23 exports).
  - **Hard Rule 1 (No Duplicate Formulas):** NEVER re-implement any formula already exported by `jumpvex_core` in Kotlin or Python. Always route through `JumpvexNativeBridge` (with exact JVM fallback for unit tests) and `jumpvex_core` (with exact Python/NumPy fallback).
  - **Hard Rule 2 (No Hardcoded Tuning):** Keep thresholds, weights, and calibration parameters in `model_meta.json` / config and pass them as arguments into Rust so tuning never requires recompiling `.so`.
  - **Hard Rule 3 (Zero-GC & Zero-Panic):** `lib.rs` enforces `#![deny(clippy::unwrap_used, clippy::expect_used)]` and `catch_unwind` at every JNI boundary; `JumpvexNativeBridge.kt` must pass `check_zero_gc.py` using `ThreadLocal` scratch buffers.
- **Python (`training/vm_pipeline/`, `.agent/scripts/`):** Off-device ML lab only (PyTorch/CUDA training, ONNX export, cloud 4-Ref VAR harvesting, OOF/Hold-Out evaluation, QC gates). Zero Python is bundled inside the Android APK.

### Completed Cross-Language Unification Waves
- **Wave 1 (`d43afb9`, all 3 CI workflows GREEN):** Unified Mini-VAR pooling (`top_k_mean_prob`, `trimmed_mean_prob`), Dual-Veto gate (`evaluate_mini_var_gate`), Studio chunk gate (`aggregate_chunk_gate_prob`), and exposed PyO3 wrappers for existing `ch19` Optical ROI Radon 3-Frame (`is_broad_band`) & ROI Diff (`backfill_ch19_optical.py`).
- **Wave 2 (`8c56ec0`, all 3 CI workflows GREEN — 19 JNI / 16 PyO3):**
  - Unified Radix-2 FFT (`fft_radix2_in_place`) removing duplicate FFT implementations in `MiniVarPanel.kt` (`fft512InPlace`) and `StftAudioEngine.kt` (`fftRadix2`).
  - Unified Ref3 Ears 64-Mel Log-Spectrogram + Temporal Flux (`compute_ref3_log_mel_2ch`) & `compute_ref3_audio_confidence` across `MiniVarPanel.kt` and `jgt_referee3_audio_whip.py`.
  - Unified Ref2 Eyes geometry, resolution-aware scale confidence, and bilinear ARGB->CHW crop (`map_upright_norm_to_raw_bitmap`, `compute_eye_scale_confidence`, `compute_resolution_aware_eye_scale_confidence`, `crop_square_rgb_u8_from_argb`).
  - Delegated `OpticalHeartRateScanner.parabolicPeakOffset` to `JumpvexNativeBridge.interpolatePeakMs(..., 0.0, 1.0)` (zero new JNI).
- **Post-Wave-2 Cleanup (`154ad1f`, `b76b9a0`):** Tightened L4 ratchet by removing resolved `ai/temporal/TemporalCore.kt::ModelLoadStatus.loadMs` from `.agent/memory/ai_io_contract.json` (+ regenerated `AI_IO_CONTRACT_MAP.md`), verified 0 dead Kotlin/Python files across the repo, and removed 16 verified unused Kotlin imports across 9 files.
- **Wave 3A (`205777f` + `5237f12`, 22 JNI / 19 PyO3 — Agent Gates #274, Rust `cargo test` + 16 KB `.so`, and Android JVM Unit Tests GREEN):**
  - Moved SimCC 1D local soft-argmax (`RtmPoseOnnxProvider.decodeSimCc` & `decodeSimCcWithFlipTta`) to `decode_simcc_1d` / `nativeDecodeSimCcDirect` (removed duplicate `Peak1D` helper and tightened L4 debt `54 -> 52`).
  - Moved batch 6-channel Centripetal/Uniform Catmull-Rom (`PoseStrideInterpolator.interpolateCatmullRomIntoBuffers` & `evalCatmullRomScalar`) to `eval_catmull_rom_6ch_batch` / `nativeEvalCatmullRom6ChDirect` (single Zero-GC batch JNI call per frame).
  - Moved 60 FPS UI One-Euro pose smoother (`PoseRenderSmoother.kt`, also used by `SkeletonStyleRenderer.kt`) to `one_euro_pose_step` / `nativeOneEuroPoseStepDirect`.
- **Wave 3B & Hardening (`252ae3b`..`d487719`, 25 JNI / 22 PyO3 — ALL CI GREEN):** Moved RTS Kalman, floor percentile, and rPPG SQI to Rust; added root anti-sprawl + diff-scoped Vulture CI gate, PyO3 Python 3.14 ABI3 compat, and Zero-GC hardening (`Agent Gates #284` & `Android CI #493` GREEN).
- **Studio 4-Fix & Offline Viterbi Rust SSoT (`5a4188b`..`c4bc8fe`, 26 JNI / 23 PyO3 — ALL CI GREEN):** Moved offline 2-state Viterbi HMM + Semi-Markov DP (`decode_offline_viterbi_dp` / `py_decode_offline_viterbi_dp`) to Rust with `0.0` lift parity; fixed high-res Ref2 Eyes crops (`>= 360px`), `IdleFrameGate` precision thresholds, and `600 ms` Turbo worker warm-up (`Agent Gates #287` & `Android CI #496` GREEN).

### Remaining Backlog (Post-v9.0.0 Only)
- **Heavy / Locked Cross-Language Kernels (Post-v9.0.0 — DO NOT TOUCH during v9.0.0 lock):** `LiveCausalJvx10Core.kt`; `KinematicSignalExtractor.kt` (24-ch JVF8 + Savitzky-Golay + 30 FPS resampling <-> `extract_poses.py`); and `ModeDecoder.kt` + `SessionConsensusGate.kt` (<-> locked `calibrate_ai08.py` / `eval_holdout.py`, touch ONLY when opening a new evaluator outside v9.0.0 lock).
- **Standby PyO3 Exports (Keep as ready exports; do not force-wire into active training):** `py_evaluate_optical_roi_diff`, `py_fft_radix2_in_place`, `py_map_upright_norm_to_raw_bitmap`, `py_compute_eye_scale_confidence`, `py_compute_resolution_aware_eye_scale_confidence`.
