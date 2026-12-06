# 02 — Anti-False-Positive Verification Rules

## Mandatory `Tests > 0`
- NEVER treat Gradle `BUILD SUCCESSFUL` as passing if `0 tests completed` (silent test skip). Always verify executed test count > 0.

## Anti-Trivial Assertions
- Every new unit test MUST assert specific physical failure edge-cases (e.g., audio-camera timestamp drift > 40 ms, `dt` resampling accuracy, or 0 counted jumps during a rope trip).
- NEVER write trivial assertions such as mere `assertNotNull` or `assertTrue(x >= 0)`.

## Root-Cause First & Minimal Diff
- State the root cause in `<= 2` sentences before fixing any bug or regression.
- Modify only target lines; do not reformat or refactor unrelated code.

## 3x Retry Stop
- Abort after **3 consecutive failed attempts** on a single ID.
- Run `git checkout -- .` on unstable files and report the 3 attempted approaches plus error logs to the user.

## Bug-Hunting & Root-Cause Taxonomy
- **Reproduce-First Falsification:** Never patch a symptom without first writing a deterministic unit test that triggers the exact failure state (`dt <= 0`, `NaN`/`Inf`, clock drift `>40 ms`, or Camera2 `LEGACY` null capability).
- **Cross-Boundary & Concurrency Guards:** Audit thread-safety between CameraX `ImageAnalysis` executor, `AudioRecord` thread, and Compose UI state (preventing torn reads on shared primitive buffers and dangling pointers across JNI boundaries).
- **Silent Numerical Corruption Prevention:** Guard all DSP/kinematic divisions, `acos`/`sqrt`, and One-Euro/resampling equations against division-by-zero and `NaN` propagation that silently poison downstream JVX8/ONNX tensors without throwing exceptions.
- **Blast-Radius & Regression Check:** Before closing any bug fix, verify adjacent paths (Live vs. Studio Fast vs. Heavy VAR) so fixing one mode does not break train-serve parity or `33.3 ms` temporal grid alignment.
