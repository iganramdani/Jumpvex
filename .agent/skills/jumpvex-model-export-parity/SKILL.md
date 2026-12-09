---
name: jumpvex-model-export-parity
description: Jumpvex model export & train-serve parity (JVX8/JVX9, ONNX, golden-vector atol<=1e-4, norm_mean/std embedding, latency target, R8 keep).
---

# Jumpvex Model Export & Parity

## Scope
`training/vm_pipeline/export_and_verify.py`, `.jvxmodel`, `.onnx`, `JVX8`/`JVX9`, golden-vector verification, R8 keep rules.

## Export & Verification Rules
1. **Format & Embedding:** Export `JVX8`/`JVX9` and `.onnx` with `norm_mean` and `norm_std` embedded in the artifact/metadata so runtime never drifts from training normalization.
2. **Golden-Vector Parity:** Run `python3 training/vm_pipeline/export_and_verify.py --check`. Assert paired Python vs exported/ONNX numerical outputs within `atol <= 1e-4`, including boundary inputs (`NaN`/`Inf` sanitized, zero-padded tails).
3. **Output Contract:** Preserve main event logits and auxiliary heads; never inject negative gate bias into main event logits.
4. **Latency & Size:** Target universal `arm64-v8a` (Helio G85 baseline: Live `<= 0.80x`, `<= 22 ms/frame`) on `33.3 ms` (30 FPS) grid.
5. **R8 / ProGuard:** Ensure JNI/ONNX/model-loader classes and native entrypoints have R8 keep rules before release.
