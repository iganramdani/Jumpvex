# Line-by-Line Pre-Commit Code Audit Checklist

Verify every modified hunk line by line before committing, bundling, or shipping, especially when full runtimes (PyTorch, CUDA, Android SDK) are absent locally.

## 1. Diff, Indentation, and Control Flow

- Run `git diff -U5` and inspect every `+` and `-` line in context.
- Verify block indentation so statements are never accidentally swallowed into or pushed outside `if`/`else`/`try` blocks.
- Verify temporary state swaps (`eval()`/`train()`, EMA swaps, locks, working directories) restore original state on every exit path.
- Verify zero unintended edits to locked evaluation, manifest, or governance files.

## 2. ML, PyTorch, CUDA, and ONNX Safety

- **NaN/Inf & Autograd:** Never build a zero fallback via `x.sum() * 0.0` (`NaN * 0.0 = NaN`). Sanitize with `nan_to_num` or mask non-finite entries first; clamp logits, denominators (`clamp(min=1e-6)`), `sqrt`, `log`, and `acos`. Check multi-head distillation for unintended gradient paths (e.g., un-detached `p3`).
- **Boundary & Empty Inputs:** Trace `len == 0`, `T == 1`, all-zero masks, all-zero `sample_weights`, empty batches, and zero-variance Pearson correlations (`std < 1e-12`).
- **CUDA Device & Dtype Parity:** Confirm every created or sliced tensor/mask matches `x.device` and expected `dtype`, and call `.detach().cpu().numpy()` before NumPy conversion.
- **Train vs Eval/ONNX Parity:** Verify `detach()` vs live-graph paths, `Dropout`/`BatchNorm` in `eval()`, ONNX dead-code elimination (DCE), and PyTorch 2.9+ `torch.onnx.export(..., dynamo=False)` guarded via `inspect.signature`.
- **Selectors & Weighting:** Avoid float-first comparison tuples (use scalar composite scores), snapshot `best_epoch` diagnostics inside `if take_ckpt:`, and never combine weighted sampling with per-sample loss weights (`w^2` double-weighting).

## 3. Concurrency, Memory, Zero-GC, and Resource Lifecycles

- Avoid heap allocations inside 30/60 FPS frame, audio, or native loops; never leak UI `Context`.
- Close streams, file handles, camera frames, codecs, and hardware recorders in `finally` or scoped cleanup blocks.
- Never block the main UI thread with disk, network, or heavy compute; guard shared mutable state against data races; validate FFI/JNI bounds.

## 4. I/O, Binary Contracts, Networking, and CI/CD

- Write persistent JSON/telemetry atomically (`.tmp -> flush() -> os.fsync() -> os.replace()`), preserve UTF-8, endianness (`<f4`, `<i8`), and schema headers. Guard `isinstance(val, (int, float))` against Python `bool`.
- Enforce explicit timeouts and bounded retries; never silently swallow exceptions (`except Exception: pass`).
- Quote shell variables (`"$VAR"`), enable `set -euo pipefail`, and never let pipes (`cmd | tail`) mask non-zero exit codes.
- Verify R8/ProGuard keeps reflection, JNI, and serialized model classes.

## 5. Callers, CLI/Key Parity, and Skipped Runtimes

- Run `grep -rn` for every caller, wrapper, and test of modified functions/CLIs to verify exact flags (`--studio-onnx` vs `--model`), JSON keys (`"threshold"` vs `"thresh"`), defaults, and return tuple arity.
- Confirm zero hardcoded secrets, zero stray debug prints, International English, and zero emojis in source/configs/commits.
- Dry-run scripted patchers against final files; for tests requiring unavailable runtimes, manually trace every assertion line by line and note pending CI/GPU verification honestly.
