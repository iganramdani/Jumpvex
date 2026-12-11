---
name: jumpvex-code-audit
description: Perform an advanced line-by-line pre-commit and pre-bundle code audit across the full Jumpvex stack (Python/PyTorch/CUDA/ONNX, Kotlin/Compose/Camera2/Audio, Rust/JNI, Gradle/R8, CI/CD YAML, binary/CSV I/O, and MLOps governance). Use before every commit, bundle, refactor, or code review.
---
# Jumpvex Line-by-Line Code Audit

Audit every modified hunk line by line before committing or bundling, especially when full runtimes (PyTorch, CUDA, Android SDK) are absent locally.

## When to Use

- Before every `git commit`, `git bundle create`, or PR across Python, Kotlin, Rust, or YAML files.
- Whenever reviewing changes to training math, ONNX export, Zero-GC hot paths, or CI/CD workflows.

## Steps

1. **Inspect Full Diff (`git diff -U5`):** Verify indentation, early exits, state restoration (`eval()`/`train()`, EMA weight backup/restore, locks), and zero unauthorized edits to locked evaluation files.
2. **Audit ML, CUDA, and ONNX Safety:** Guard against `NaN * 0.0` (use `nan_to_num`), empty masks (`len == 0`, `T == 1`), CUDA/CPU device mismatches on augmented masks, `dynamo=False` ONNX compatibility, and checkpoint/metric alignment.
3. **Audit Zero-GC, Concurrency, and Resource Cleanup:** Verify zero per-frame heap allocations in Android/Rust loops, proper `finally` resource teardown, `catch_unwind` across JNI, and host-JVM fallback for `testDebugUnitTest`.
4. **Audit Callers and Backward Compatibility:** Run `grep -rn` on every modified function/class to verify default arguments and existing unit tests stay compatible, and manually trace any skipped Torch/Android tests line by line.
5. **Run Local Gates:** Execute `py_compile`, `verify_governance_lock.py`, `eval_holdout.py --check-only`, `verify_schema_parity.py`, `check_zero_gc.py`, and runnable unit tests.

## Gotchas

- **Scripted patch drift:** Automated replacements can shift indentation silently without syntax errors; always inspect `git diff -U5`.
- **Hidden pipe failures:** Use `set -euo pipefail` and never mask failing commands with `| head` or `| tail`.
