# Changelog

All notable changes to **Jumpvex** are documented in this file.
Official Android builds (`arm64-v8a`, signed with `jumpvex-oss.jks` + `SHA256SUMS.txt`, with in-app auto-update via `AppUpdateChecker.kt`) are distributed exclusively via **GitHub Releases**.

## [Unreleased]

### What's New (For Athletes)
- Official `arm64-v8a` Android APKs are published exclusively on GitHub Releases with `SHA256SUMS.txt` verification and automatic in-app update checks.

### Technical Changelog
- Split GitHub Releases and `CHANGELOG.md` notes into **What's New (For Athletes)** and **Technical Changelog** sections.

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
