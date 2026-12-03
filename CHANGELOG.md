# Changelog

All notable changes to **Jumpvex** are documented in this file.

## [v8.3.2] — Baseline (AI Engine v18)
- **Studio (`studio_temporal_v18.onnx`):** `100.0%` Volume Accuracy (`5,891 / 5,891`), `98.51%` Strict Accuracy (115-video benchmark, Score `98.9271`).
- **Live (`live_causal_v18.jvxmodel`):** `99.95%` Volume Accuracy, `93.50%` Strict Accuracy (on-device baseline; Optuna v6 swarm reached `94.02%` Strict / `99.97%` Vol).
- **Heavy VAR Precision Fix:** Disabled `IdleFrameGate` frame dropping, forced full 30 FPS (`skipForStride = false`), and promoted `studio_temporal_v18.onnx` (`pJump >= 0.54f`, `minDist = 5`) to primary Heavy VAR counter.
- **Hybrid Athletic Skeleton:** Unisex tapered-capsule skeleton + 4 Kenney CC0 HD heads, zero-GC per-frame rendering, ARM64 safe-published `KenneyHeadAtlas`.
