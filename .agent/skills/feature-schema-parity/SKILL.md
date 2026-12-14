---
name: feature-schema-parity
description: Enforce Jumpvex 24-channel JVF8 feature contract and Kotlin-Python transform parity across extract_poses.py, KinematicSignalExtractor, and FeatureFrame. Use whenever adding, auditing, or modifying pose, ankle/hip kinematic, audio, or optical features, VFR resampling, denormal guards, or ML Kit 3D validity masks.
---
# Feature Schema and Transform Parity

Keep the 24-channel `JVF8` (hash `2586920bb8dbc29e`) feature representation numerically identical between Python (`training/vm_pipeline/extract_poses.py`) and Android Kotlin (`KinematicSignalExtractor.kt` / `FeatureFrame`).

## When to Use

- Editing `extract_poses.py`, `KinematicSignalExtractor.kt`, `FeatureFrame`, or `features_v18.jvxbin` schema constants.
- Changing filtering (`OneEuroFilter`), VFR resampling, audio/optical channels, or ML Kit 3D pose masking.

## Steps

1. **Preserve the 24-Channel Contract:** Match every channel index, unit, and normalization scale 1:1 between Python and Kotlin, keeping `CHANNEL_SCHEMA_SHA256_PREFIX` synchronized.
2. **Sanitize Numerics Identically:** Flush `NaN`, `Inf`, and subnormal floats (`abs(x) < 1e-12 -> 0.0`) on both sides; clamp denominators and inputs to `sqrt` and `acos`.
3. **Lock the 33.3 ms Temporal Grid:** Linearly resample variable-frame-rate (VFR) sessions onto `33.3 ms` (30 FPS) whenever `dt` deviates `> 20%`, without crossing session split boundaries.
4. **Verify ML Kit 3D Parity:** Confirm 3D/2D validity masks before relying on or adding 3D pose channels.
5. **Run Verification Gates:** Run `python3 .agent/scripts/verify_schema_parity.py` and paired Kotlin/Python golden-vector numerical tests.

## Gotchas

- **Metadata check is not transform parity:** `verify_schema_parity.py` checks channel schema metadata only; always add paired golden-vector tests when changing filter math.
- **ARM Cortex denormal stalls:** Skipping `< 1e-12` flush in IIR/One-Euro loops causes 10x-100x slowdowns and thermal spikes on Helio G85.
