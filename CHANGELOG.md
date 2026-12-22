# Changelog

All notable changes to **Jumpvex** are documented in this file.
Official Android builds (`arm64-v8a`, signed with `jumpvex-oss.jks` + `SHA256SUMS.txt`, with in-app auto-update via `AppUpdateChecker.kt`) are distributed exclusively via **GitHub Releases**.

## [Unreleased]

### What's New (For Athletes)
- Official `arm64-v8a` Android APKs are published exclusively on GitHub Releases with `SHA256SUMS.txt` verification and automatic in-app update checks.

### Technical Changelog
- Split GitHub Releases and `CHANGELOG.md` notes into **What's New (For Athletes)** and **Technical Changelog** sections.

## [v9.0.0] — Pure Freestyle AI (24-ch JVF8 + Mini-VAR v3 + Rust SSoT)

### What's New (For Athletes)
- **Pure Freestyle Jump Counting (`v22`):** Upgraded on-device Studio and Live AI engines for higher accuracy across basic, fast, and freestyle footwork sessions with zero false positives on non-jump-rope drills.
- **Stronger Ropeless Protection (Mini-VAR v3):** Upgraded visual wrist/handle verification and audio whip detection to reject ropeless boxing footwork and warm-ups cleanly.
- **Smoother, Faster On-Device Engine (Rust Core):** Moved core signal processing, smoothing, and jump decoding into native 16 KB-aligned `arm64-v8a` Rust (`libjumpvex_core.so`) for lower memory churn and consistent behavior on mid-range Android devices.

### Technical Changelog
- **Pure Freestyle Models (`24-ch JVF8`, `schemaSha=2586920bb8db`):** Bundled `studio_ensemble_v20.onnx` (`exp-077a`, `2.45 MB` FP32), `live_causal_v22.jvxmodel` (`95.3 KB`, `3-5 ms` on Helio G85), and `jgt_v13_referee2_v2.onnx` (Ref2 `v3` `MobileNetV3-Small` FP32, `3.92 MB`, `0.9638` OOF-185 AUROC).
- **Verified Benchmarks (`thr=0.65`, `min_kinematic_lift=0.0`, `min_hip_lift=0.0`, `shield_018`):** **94.57% StrictAcc / 0 FP** on 26-video Hold-Out and **82.27% StrictAcc** on 170-video Pure Freestyle OOF; **105/105** exact count on `bug_test_video.mp4` and **0/3 FP** on Hard Negative drills on Redmi Note 9 (Helio G85).
- **3-Language Rust Single-Source-of-Truth (`26 JNI / 23 PyO3`):** Unified Mini-VAR gate/pooling, Radix-2 FFT, Ref2/Ref3 DSP, SimCC 1D, Catmull-Rom 6-ch, 60 FPS One-Euro pose smoother, RTS Kalman 1D, floor percentile, rPPG SQI, and Offline 2-State Viterbi HMM + Semi-Markov DP (`decode_offline_viterbi_dp`) in `app/src/main/rust/src/lib.rs` with Zero-GC `ThreadLocal` JNI scratch buffers.
- **Video Studio Precision & Stability:** Added high-resolution (`>= 360px` short edge) Ref2 Eyes crop extraction, tuned `IdleFrameGate` (`postRollCooldownMs=2000L`, visual wake `4.5f`/`3.5f`), and `600 ms` Turbo worker pre-roll warm-up; `devRelease` build preserved alongside official `release` APK.

## [v8.3.2] — Baseline (AI Engine v18)

### What's New (For Athletes)
- **Higher Jump Counting Accuracy:** Improved Studio and Live jump counting accuracy across fast, slow, and freestyle sessions.
- **Full-Precision Heavy VAR Replay:** Eliminated dropped frames during Heavy VAR video review for smoother, more reliable jump verification.
- **Upgraded Athletic Skeleton Overlay:** Cleaner unisex tapered-capsule skeleton with 4 crisp HD head avatars and smooth per-frame rendering.

### Technical Changelog
- **Studio (`studio_temporal_v18.onnx`):** `100.0%` Volume Accuracy (`5,891 / 5,891`), `98.51%` Strict Accuracy (115-video benchmark, Score `98.9271`).
- **Live (`live_causal_v18.jvxmodel`):** `99.95%` Volume Accuracy, `93.50%` Strict Accuracy (on-device baseline; Optuna v6 swarm reached `94.02%` Strict / `99.97%` Vol).
- **Heavy VAR Precision Fix:** Disabled `IdleFrameGate` frame dropping, forced full 30 FPS (`skipForStride = false`), and promoted `studio_temporal_v18.onnx` (`pJump >= 0.54f`, `minDist = 5`) to primary Heavy VAR counter.
- **Hybrid Athletic Skeleton:** Unisex tapered-capsule skeleton + 4 Kenney CC0 HD heads, zero-GC per-frame rendering, ARM64 safe-published `KenneyHeadAtlas`.
