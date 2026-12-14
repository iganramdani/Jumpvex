---
description: Verify Release Gate metrics for v9.0.0 (JVX9), build Release & Debug APKs (locally or via GitHub Actions), update CHANGELOG.md, and optionally reset Quick_Wins.md active tasks.
---

# `/jumpvex-release` — Release Gate & Packaging (`v9.0.0` / `JVX9`)

## Steps
1. Verify all **Release Gate Metrics** with fresh evidence tied to the exact candidate commit, model hashes (`JVX9` 24-ch `2586920bb8dbc29e` + Fused 5-fold `studio_ensemble_v20.onnx`), dataset, and device:
   - **OOF Promotion Gate (`calibrate_ai08.py`):** `StrictAcc >= 80.0%`, `negative_fp <= 5`, calibration `threshold <= 0.85`.
   - **26-Video Hold-Out Release Gate (`eval_holdout.py`):** `StrictAcc >= 85.0%`, `total_negative_fp <= 3`, calibration `threshold <= 0.85` (20 positive + 6 negative, 0 leaks). Propagate any non-zero exit code (never suppress with `|| true`).
   - **Live Hardware Performance:** Redmi Note 9 (Helio G85, `arm64-v8a`, 4 GB RAM) Live `RealtimeFactor <= 0.80x` (`<= 22 ms/frame`) on fixed `33.3 ms` grid and `Camera2 LEGACY` Auto-AE fallback verified.
   - Missing, stale, skipped, or failed evidence blocks release (`v8.3.2` / `versionCode = 51` remains active with `JVX8` until all gates pass for **`v9.0.0` / `versionCode = 52`**).
2. Present the Release Gate scorecard in **Bahasa Indonesia** and **STOP for explicit user release approval**.
3. Upon approval:
   - Load `.agent/skills/jumpvex-release-security/SKILL.md` and verify R8/ProGuard keep rules (`ai.onnxruntime.**`, `com.google.mediapipe.**`, `native <methods>`, JVX8/JVX9 loaders), `arm64-v8a` 16 KB ELF alignment, `jumpvex-oss.jks` signing, and secret hygiene.
   - Bump `app/build.gradle.kts` (`versionCode = 52`, `versionName = "9.0.0"`) and build Release & Debug APKs via `./gradlew assembleRelease assembleDebug` or GitHub Actions (`release.yml`).
   - Prepend completed `[x]` items and verified benchmark metrics to `CHANGELOG.md`.
   - Ask separate approval before resetting active tasks in `docs/Quick_Wins.md` (always preserve incomplete/deferred work and the **Rejected / Excluded** section).
   - Commit explicitly staged files and deliver via direct `git push` or Termux `git bundle`, then tag `v9.0.0`.

## Handover
End every work response with the **3-Line Handover Status** (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`) in Bahasa Indonesia.
