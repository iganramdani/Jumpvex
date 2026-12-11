---
name: jumpvex-dsp-hardware
description: Enforce Jumpvex DSP/audio bands, Camera2 optics, kinematic anti-FP guardrails, Zero-GC Rust/JNI offloading (libjumpvex_core.so), thermal throttling, and cloud training boundaries for arm64-v8a Android devices. Use whenever editing Camera2/CameraX, AudioRecord/STFT/HPSS, OpticalRopeTracker, Rust JNI, or performance-critical loops.
---
# Jumpvex DSP, Hardware, and Zero-GC Systems

Keep Jumpvex accurate, thermally stable, and Zero-GC on universal `arm64-v8a` hardware (Redmi Note 9 / Helio G85 baseline).

## When to Use

- Editing CameraX/Camera2Interop, AudioRecord/STFT/HPSS, `OpticalRopeTracker`, `OneEuroFilter`, or `app/src/main/rust` (`libjumpvex_core.so`).
- Reviewing thermal budgets, JNI memory contracts, or cloud vs local training boundaries.

## Steps

1. **Enforce Audio and Optics Constants:**
   - Audio bands: rope whoosh `2.5-7.0 kHz`, shoe impact `< 250 Hz`, 80 Hz wind HPF, STFT `200 Hz` (`5 ms` hop), rope-to-landing phase lag `15-45 ms`, and `9-11` frame HPSS median windows.
   - Camera2: cap `SENSOR_EXPOSURE_TIME <= 10 ms` (`1/100 s`), guard `Camera2Interop` on `LEGACY` devices with Auto-AE fallback, and use low-res `ImageAnalysis` (`480x360` or `640x480`, `STRATEGY_KEEP_ONLY_LATEST`).
2. **Enforce Kinematic and Anti-FP Guardrails:** Lock inference to the `33.3 ms` (30 FPS) grid, require `>= 1.5 cm` calibrated ankle lift and `>= 100 ms` physical refractory floor (`<= 600 SPM`), suppress 50/60 Hz AC flicker, and flush denormal floats (`< 1e-12f`).
3. **Follow Zero-GC and Rust JNI Boundaries:**
   - Offload only high-frequency tight loops (200 Hz sub-band audio/HPSS and `<= 7.2 KB` NV21 Y-plane ROI optical differencing) to `libjumpvex_core.so`; never rewrite ONNX Runtime, ML Kit, or Compose UI in Rust.
   - Allocate `ByteBuffer.allocateDirect()` once at session init, validate bounds before unsafe slices, pair `initEngine`/`destroyEngine`, enforce 16 KB ELF alignment (`-Wl,-z,max-page-size=16384`), set `jniLibs.useLegacyPackaging = false`, and forbid `.unwrap()` across JNI (`catch_unwind`).
   - Provide a pure-Kotlin fallback or host `.so` so `./gradlew :app:testDebugUnitTest` never fails with `UnsatisfiedLinkError`.
4. **Manage Thermals and Cloud Boundaries:** Throttle secondary HUD redraws to `10-15 Hz` at `>= THERMAL_STATUS_MODERATE` while keeping the `33.3 ms` AI grid intact. Run heavy training on Kaggle GPU T4 or GitHub Actions (`train-model.yml`), never on local devboxes.

## Gotchas

- **Full-frame YUV conversions:** Never convert full frames `YUV -> ARGB` inside 30/60 FPS live loops; scan NV21 Y-plane ROIs in-place.
- **Clock drift:** Unify CameraX and AudioRecord timestamps on `elapsedRealtimeNanos` + `AudioRecord.getTimestamp()` to avoid 15-40 ms cross-modal drift.

## Promoted Fixes
- [SIG-02] Unify CameraX and AudioRecord clocks on elapsedRealtimeNanos + AudioRecord.getTimestamp().
- [SIG-07] Reuse OrtSession across Studio runs, cache 20-ch features in .jvxsidecar, and route legacy GPUs to XNNPACK.
- [AI-09] Embed norm_mean/norm_std inside StudioMultiScaleGru.forward() and JVX9 headers for raw-feature train-serve parity.
