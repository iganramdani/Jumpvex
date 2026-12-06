# 02 — Anti-False-Positive Verification Rules

## [CRITICAL / BLOCKING] Verification Gates
- **Mandatory `Tests > 0`:** NEVER treat Gradle `BUILD SUCCESSFUL` as pass if `0 tests completed`. Always use `bash .agent/scripts/verify_gradle.sh`.
- **Anti-Trivial Assertions:** Assert physical failure edge-cases (e.g., clock drift `> 40 ms`, `dt <= 0` resampling, `0` jumps on rope trip). NEVER write trivial `assertNotNull` or `assertTrue(x >= 0)`.
- **Reproduce-First Falsification:** Write 1 failing edge-case unit test (`dt <= 0`, `NaN`/`Inf`, drift `> 40 ms`, Camera2 `LEGACY` null) BEFORE patching.
- **Concurrency & Numerical Guards:** Prevent torn reads across `CameraX` / `AudioRecord` / Compose UI and dangling JNI pointers. Guard divisions, `acos`/`sqrt`, and filters against `/0` & `NaN` propagation.
- **Blast-Radius Check:** Verify adjacent paths (Live / Studio Fast / Heavy VAR) preserve `01` Train-Serve Parity & `33.3 ms` grid.

## [WORKFLOW] Debugging Discipline
- **Root-Cause First & Minimal Diff:** State root cause in `<= 2` sentences; edit target lines only (no unrelated refactors).
- **3x Retry Stop:** Abort after 3 consecutive failures on 1 ID -> `git checkout -- .` on unstable files -> report 3 attempts + error logs in Bahasa Indonesia.
