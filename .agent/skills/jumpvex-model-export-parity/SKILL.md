---
name: jumpvex-model-export-parity
description: Enforce Jumpvex model export and train-to-serve numerical parity for ONNX (studio_temporal_v20.onnx and fused 5-fold studio_ensemble_v20.onnx), JVX9 (live_causal_v20.jvxmodel), and golden vectors. Use whenever exporting models, running export_and_verify.py, updating StudioMultiScaleGru/LiveCausalJvx9, or checking PyTorch 2.9+ ONNX compatibility and Helio G85 latency.
---
# Jumpvex Model Export and Train-Serve Parity

Ensure exported ONNX and `JVX9` binary artifacts match PyTorch outputs within `atol <= 1e-4` and run cleanly on `arm64-v8a` Android devices.

## When to Use

- Modifying `export_jvx9()`, `torch.onnx.export`, `golden_vectors_v20.json`, `export_and_verify.py`, or `LiveCausalJvx9Core.kt`.
- Troubleshooting ONNX opset/dynamo export failures or numerical drift between Python and Android.

## Steps

1. **Embed Normalization Inside Artifacts:** Keep `norm_mean` and `norm_std` inside `StudioMultiScaleGru` buffers (ONNX) and `JVX9` binary headers so runtimes accept raw 24-channel features (`2586920bb8dbc29e`) without external scaler drift.
2. **Guard PyTorch 2.9+ ONNX Export:** Pass `dynamo=False` (guarded via `inspect.signature(torch.onnx.export)`) so `dynamic_axes` and opset 17 legacy export work reliably on Kaggle and CI.
3. **Verify Golden-Vector Parity:** Generate real non-zero `golden_vectors_v20.json` and run `python3 training/vm_pipeline/export_and_verify.py --version v20` asserting `atol <= 1e-4`, including `NaN`/`Inf` and zero-padded edge cases.
4. **Preserve Latency and Packaging:** Target Helio G85 Live `RealtimeFactor <= 0.80x` (`<= 22 ms/frame`) on the `33.3 ms` grid and verify R8 keep rules for ONNX Runtime and `JVX9` loaders before release.

## Gotchas

- **PyTorch 2.9+ `dynamo=True` default:** Omitting `dynamo=False` breaks dynamic sequence axes and opset 17 `Pad` conversion in `StudioMultiScaleGru` / `StudioBiGruTcn`.
- **Synthetic all-zero golden vectors:** Never verify export parity using only all-zero tensors; always sample real non-zero feature frames.
