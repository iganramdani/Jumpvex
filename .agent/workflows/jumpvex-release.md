---
description: Verify Release Gate metrics, build Release & Debug APKs (locally or via GitHub Actions), update CHANGELOG.md, and optionally reset Quick_Wins.md active tasks.
---

# `/jumpvex-release` — Release Gate & Packaging

## Steps
1. Verify all **Release Gate Metrics** from `docs/Quick_Wins.md` with fresh evidence tied to the exact candidate commit, model hashes, dataset, and device:
   - **21-video Hold-Out Release Gate:** `StrictAcc >= 94.0%`, `0` false positives on negative clips, calibration `threshold <= 0.85`. Run `eval_holdout.py` and propagate any non-zero exit code (never suppress with `|| true`).
   - **Full Benchmark & Live Performance:** 153-video grouped CV + benchmark parity, plus Redmi Note 9 (Helio G85, `arm64-v8a`) Live `RealtimeFactor <= 0.80x` (`<= 22 ms/frame`) and `Camera2 LEGACY` Auto-AE fallback verified.
   - Missing, stale, skipped, or failed evidence blocks release; user approval never converts a failed gate into `PASS`.
2. Present the Release Gate scorecard in **Bahasa Indonesia** and **STOP for explicit user release approval**.
3. Upon approval:
   - Load `.agent/skills/jumpvex-release-security/SKILL.md` and verify R8/ProGuard keep rules (`ai.onnxruntime.*`, `com.google.mediapipe.*`, JVX8/JVX9 loaders), `arm64-v8a` ABI, `jumpvex-oss.jks` signing, and secret hygiene.
   - Build Release & Debug APKs via `./gradlew assembleRelease assembleDebug` locally, or trigger the GitHub Actions release/build workflow when running from a sandbox/Termux environment without Android SDK.
   - Prepend completed `[x]` items and verified benchmark metrics to `CHANGELOG.md`.
   - Ask separate approval before resetting active tasks in `docs/Quick_Wins.md` (always preserve incomplete/deferred work and the **Rejected / Excluded** section).
   - Commit explicitly staged files and deliver via direct `git push` or Termux `git bundle`, then tag the release.

## Handover
End every work response with the **3-Line Handover Status** (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`) in Bahasa Indonesia.
