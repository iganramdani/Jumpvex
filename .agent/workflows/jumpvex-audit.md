---
description: Audit recent Git changes for Zero-GC hot-path violations, 33.3ms grid breaks, Redmi Note 9 latency regressions, and Camera2 LEGACY fallback safety.
---

# `/jumpvex-audit` — Physics, GC & Hardware Audit

## Steps
1. Run `git diff --stat` and inspect modified files with `git diff -U3 <file>`.
2. Audit every modified hunk against the 4 Jumpvex hardware invariants:
   - **Zero-GC Hot-Paths:** Any object/list/lambda/boxing allocation inside 30/60 FPS (`CameraX`) or 200 Hz (`AudioRecord`) loops? Must use pre-allocated `FloatArray`/`IntArray`.
   - **33.3 ms Temporal Grid:** Do `LiveCausalJvx8Core` / `StudioOnnxTemporalCore` inputs preserve `33.3 ms` grid continuity (with linear resampling when `dt` deviates `> 20%`)?
   - **Redmi Note 9 Latency:** Could the change push Live `RealtimeFactor > 0.80x` on Helio G85 (`arm64-v8a`)?
   - **Camera2 LEGACY Fallback:** Does any `Camera2Interop` shutter/FPS configuration safely fall back to Auto-AE on `LEGACY` devices?
   - **Thermal, Concurrency & DRAM Bandwidth Audit (Universal arm64-v8a):** Verify zero full-frame YUV->RGB conversions, zero spinlocks, HPSS window <= 11 frames, no torn buffer reads across CameraX/AudioRecord/JNI, and safe thermal backpressure preserving the 33.3 ms AI grid.
   - Check `.agent/MEMORY.md` regressions against the diff.
   - **Auto-Evolution Check:** Run `python3 .agent/scripts/evolve_engine.py --status` and verify any new invariant in the diff is promoted via `--promote-skill auto` prior to commit.
3. Report findings concisely in **Bahasa Indonesia** (`PASS` or exact file:line violations with minimal fix diffs).
