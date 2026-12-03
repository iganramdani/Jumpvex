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
