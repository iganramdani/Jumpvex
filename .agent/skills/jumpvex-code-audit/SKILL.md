---
name: jumpvex-code-audit
description: Comprehensive line-by-line pre-commit and pre-bundle code audit across the full Jumpvex stack (Python/PyTorch, Kotlin/Compose/Camera2/Audio, Rust/JNI, Gradle/R8, GitHub Actions YAML, binary/CSV/JSON I/O, and MLOps governance). Use before every commit, bundle, refactor, or code review.
---

# Jumpvex Code Audit

Mandatory line-by-line engineering audit before every `git commit`, `git bundle`, or PR across the full Jumpvex codebase.

## 1. Diff and Control-Flow Integrity
- Run `git diff -U5` and read every added (`+`) and removed (`-`) line with surrounding context.
- Check block indentation after scripted edits so no statement is accidentally swallowed into or pushed outside an `if`/`else`/`try` block.
- Verify temporary state swaps (EMA weights, eval mode, locks) always restore original state on every exit path.

## 2. Numerical, Tensor, and ML Physics Safety
- Guard against `NaN`/`Inf` propagation (never use `x.sum() * 0.0`; sanitize with `nan_to_num` first).
- Clamp denominators away from zero and domain-restricted math (`sqrt`, `log`, `acos`) to valid intervals.
- Check empty masks, 0-jump windows, sequence length 0/1, device (`cpu`/`cuda`), dtype (`bool`/`float`), and broadcast shapes (`[B]`, `[B, T]`, `[B, T, 1]`).
- Verify augmentation keeps labels/masks aligned, gradients flow as intended (detached vs ONNX-connected eval), bilateral symmetry holds, and Python transforms stay aligned with `KinematicSignalExtractor.kt`.

## 3. Android UI, Media, Concurrency, and Rust/JNI
- **Zero-GC hot paths:** Zero allocations inside 30/60 FPS (`CameraX`), 200 Hz (`AudioRecord`), and JNI loops.
- **Compose & Lifecycle:** Avoid unnecessary recompositions, `Context` leaks, and blocking I/O on `Main`; clean up `LaunchedEffect`/`DisposableEffect` and coroutines on lifecycle exit.
- **Camera2 & Audio:** Close `ImageProxy`, `MediaCodec`, and `AudioRecord` in `finally`; handle screen-off, pause/resume, and `LEGACY` Auto-AE fallback.
- **Rust Panic-Safe:** Zero `.unwrap()`, `.expect()`, or unchecked indexing; wrap JNI entrypoints in `catch_unwind`; enforce 16 KB ELF alignment.

## 4. File I/O, Binary Formats, CI/CD, and Build/Release
- **I/O & Serialization:** Preserve UTF-8 and line endings (watch CRLF `.csv` files), little-endian `<f4` binary layouts (`JVX9`), schema headers, and atomic writes where corruption is possible.
- **CI/CD & Shell (`.yml`, `.sh`):** Quote variables (`"$VAR"`), use `set -euo pipefail`, and never let pipes (`cmd | tail`) mask non-zero exit codes.
- **Gradle & R8:** Verify R8/ProGuard keep rules protect JNI, ONNX, and serialized model classes for `arm64-v8a`.
- **Networking & Errors:** Enforce explicit timeouts and bounded retries on external calls; never silently swallow exceptions (`except Exception: pass`).

## 5. Callers, Governance, and Code Hygiene
- Run `grep -rn` for every modified function to verify backward-compatible defaults, return tuple arity, and `active_config.json` <-> `train-model.yml` <-> CLI flag parity.
- Never edit immutable eval files without explicit user approval and `[ALLOW-EVAL-EDIT]`; never stage secrets, `.jks` (except tracked `app/jumpvex-oss.jks`), or raw media.
- Enforce **Code Hygiene Boundary:** zero emojis in source code, commit messages, identifiers, and JSON configs.

## 6. Deterministic Local Verification
- Run `py_compile`, runnable unit tests, `check_zero_gc.py`, `verify_schema_parity.py`, `eval_holdout.py --check-only`, and `verify_governance_lock.py`.
- For tests whose runtime is absent locally (for example PyTorch or Android SDK), manually dry-run every assertion line by line against the diff before committing.
