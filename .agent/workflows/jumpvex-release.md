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
3. Require every gate to PASS with evidence tied to the exact candidate model hashes, commit, dataset and device. Missing, stale, skipped or failed evidence blocks release; user approval does not convert failed metrics to PASS. Include zero false jumps on negative hold-out clips. Run `eval_holdout.py` under the hold-out policy and propagate its nonzero exit code; never suppress it with `|| true`. Only after all gates pass, present the Release Gate scorecard in **Bahasa Indonesia** and **STOP to ask explicit user release approval**.
4. Upon approval:
   - **Load `.agent/skills/jumpvex-release-security/SKILL.md`** and verify R8/ProGuard keep rules (`ai.onnxruntime.*`, `com.google.mediapipe.*`, JVX8/JVX9 loaders), `arm64-v8a` ABI, `jumpvex-oss.jks` signing, and secret hygiene.
   - Build Release & Debug APKs: `./gradlew assembleRelease assembleDebug`
   - Prepend all `[x]` completed items and final benchmark metrics to `CHANGELOG.md`.
   - Obtain separate explicit approval for the exact roadmap reset diff before resetting it; preserve incomplete/deferred work. Reset active tasks in `docs/Quick_Wins.md` to a clean template while **preserving the Rejected / Excluded section**.
   - Commit explicitly staged files and remind user to `git push` and tag release.
