# Jumpvex Long-Term Memory (<= 60 lines, auto-compacted by evolve_engine.py)
## Hard Benchmarks (v18.1 Baseline)
- 3752/3767 tests; VolAcc 99.60%; StrictAcc 90.26%; ONNX 56.7 us/frame; Studio Fast 0.73x (Redmi Note 9, Helio G85).
## Invariants & Traps
- Zero-GC: pre-allocated `FloatArray`/`IntArray` in 30/60 FPS and 200 Hz loops.
- Vision: ML Kit NV21 + MediaPipe Full 9MB hybrid fallback.
- Audio: 200 Hz STFT; whoosh 2.5-7.0 kHz vs impact <250 Hz; lag 15-45 ms.
- Thermal (arm64-v8a): Race-to-Idle, in-place NV21 ROI <=7.2KB, HPSS <=11f, throttle UI at THERMAL_STATUS_MODERATE.
- Bug Guard: reproduce via failing edge-case test first; guard division/NaN, torn buffer reads & JNI lifetimes.
- Camera: exposure <= 10 ms; Camera2 LEGACY falls back to Auto-AE.
- Schema: 20 channels, `KinematicSignalExtractor.kt` <-> `extract_poses.py`.
- R8 keep: `ai.onnxruntime.**`, `com.google.mediapipe.**`, `*.jvx8`.
## Learned (auto)
