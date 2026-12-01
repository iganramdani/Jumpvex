# Jumpvex Design Documents Index

| Design Document | Date | Author | Components | Description |
| :--- | :--- | :--- | :--- | :--- |
| [AI Engine v18 Overhaul](./ai_engine_v18_overhaul.md) | 2026-12-01 | iganramdani | `ai/`, `audio/`, `camera/`, `video/`, `diagnostics/`, `training/vm_pipeline/` | Unified 5-layer dual-tier AI Engine v18 (`MediaPipe Lite` + `JVX8` Live; ephemeral `ONNX Runtime` + `MediaPipe Heavy`/`RTMPose-Halpe26` Studio), IJRC Fast Speed (`≤ 0.5%` error), Tier-A 10-Trick recognition, `arm64-v8a`-only ABI, and VM-only PyTorch training pipeline. |
| [AI Engine v18.1 Hybrid Pose & Studio Speedup](./ai_engine_v18_1_hybrid_pose_speedup.md) | 2026-12-01 | iganramdani | `ai/pose/`, `camera/`, `video/`, `debug/` | Amends v18 §5.2 & §6.1: Hybrid Pose Backbone (zero-copy ML Kit Fast NV21 for Live/Studio Fast + `pose_landmarker_full.task` 9 MB single-thread GPU/CPU fallback for Heavy VAR), `<= 1.2x` Heavy VAR pipeline (5-slot Channel double-buffering, `<= 320px` direct YUV→ARGB + native rotation, inline `IdleFrameGate`, `PoseStrideInterpolator`), `EB_CROSS` removal, and latency telemetry. |
