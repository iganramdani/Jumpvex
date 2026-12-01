# Jumpvex Design Documents Index

| Design Document | Date | Author | Components | Description |
| :--- | :--- | :--- | :--- | :--- |
| [AI Engine v18 Overhaul](./ai_engine_v18_overhaul.md) | 2026-12-01 | iganramdani | `ai/`, `audio/`, `camera/`, `video/`, `diagnostics/`, `training/vm_pipeline/` | Unified 5-layer dual-tier AI Engine v18 (`MediaPipe Lite` + `JVX8` Live; ephemeral `ONNX Runtime` + `MediaPipe Heavy`/`RTMPose-Halpe26` Studio), IJRC Fast Speed (`≤ 0.5%` error), Tier-A 10-Trick recognition, `arm64-v8a`-only ABI, and VM-only PyTorch training pipeline. |
