---
description: Run full RealVideosBenchmarkTest, verify Release Gate Metrics, build Release & Debug APKs, update CHANGELOG.md, and reset Quick_Wins.md active tasks.
---

# `/jumpvex-release` — Release Gate & Packaging

## Steps
1. Run full `RealVideosBenchmarkTest` (filtered output, confirm `Tests > 0` and `PASS`).
2. Audit every **Release Gate Metric** in `docs/Quick_Wins.md`:
   - Strict Hold-Out Set `>= 94.0%` Strict Accuracy.
   - 115-Video Benchmark: Studio `>= 99.5% Vol` / `>= 98.5% Strict`; Live `>= 99.5% Vol` / `>= 94.0% Strict`.
   - Redmi Note 9 Live `RealtimeFactor <= 0.80x` & `Camera2 LEGACY` safe fallback verified.
3. Present the Release Gate scorecard in **Bahasa Indonesia** and **STOP to ask explicit user release approval**.
4. Upon approval:
   - **Load `.agent/skills/jumpvex-release-security/SKILL.md`** and verify R8/ProGuard keep rules (`ai.onnxruntime.*`, `com.google.mediapipe.*`, JVX8 loaders), `arm64-v8a` ABI, `jumpvex-oss.jks` signing, and secret hygiene.
   - Build Release & Debug APKs: `./gradlew assembleRelease assembleDebug`
   - Prepend all `[x]` completed items and final benchmark metrics to `CHANGELOG.md`.
   - Reset active tasks in `docs/Quick_Wins.md` to a clean template while **preserving the Rejected / Excluded section**.
   - Commit explicitly staged files and remind user to `git push` and tag release.
