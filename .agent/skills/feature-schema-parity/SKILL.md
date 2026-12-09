---
name: feature-schema-parity
description: Jumpvex 20-channel feature contract and Kotlin-Python mirror (extract_poses.py, KinematicSignalExtractor, denormal flush, VFR split, ML Kit 3D mask).
---

# Feature Schema & Transform Parity

## Scope
`training/vm_pipeline/extract_poses.py`, `KinematicSignalExtractor` (Kotlin), `FeatureFrame`, `.agent/scripts/verify_schema_parity.py`.

## Parity Rules
1. **20-Channel Contract:** Every channel index, unit, and scaling in `FeatureFrame` must match 1:1 between Kotlin `KinematicSignalExtractor` and Python `extract_poses.py`.
2. **Denormal & NaN/Inf Flush:** Sanitize `NaN`, `Inf`, and denormal floats identically on both sides; guard `/0`, `sqrt`, and `acos`.
3. **VFR & 33.3 ms Grid:** Resample variable-frame-rate (VFR) sessions linearly to `33.3 ms` (30 FPS) when `dt` deviates `> 20%`, preserving session split boundaries.
4. **ML Kit 3D Mask:** Verify ML Kit Pose Fast 3D/2D parity and validity mask before enabling or adding any new input channel.
5. **Verification:** Run `python3 .agent/scripts/verify_schema_parity.py` and paired golden-vector checks.
