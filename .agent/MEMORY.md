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
- 2026-12-06 [Vision/Pose] [AI-05]: Py3.12 CI requires mediapipe==0.10.21 (0.10.14 lacks Py3.12 wheel) in requirements.txt
- 2026-12-06 [Vision/Pose] [SIG-07]: Legacy Mali-G52/Adreno 3xx-612 & Helio G85 GPUs stall on MediaPipe GPU; force XNNPACK via SocGpuBlacklist.
- 2026-12-06 [SchemaParity] [SIG-01]/[SIG-03]: Flush denormals <1e-12 in Rust/Kotlin DSP filters and mirror exact math in extract_poses.py
- 2026-12-08 [Training/v20] [AI-08]/[AI-09]: Keep per-frame negative weights at 1.0x, pair with positive-frame pos_weight + class-balanced sampling + overfit-1-batch test so positive recall never collapses.
- 2026-12-08 [Vision/Parity] [CAM-02]/[AI-09]: ML Kit Pose Fast masks 3D wristDiffZNorm to 0.0; verify Live/Studio parity before adding any 3D channel in v20.

- 2026-12-08 [TemporalAI] Gradle(SessionConsensusGateTest): e: file://<path>:37:27: Unresolved reference: util
- 2026-12-08 [Release/R8] Gradle(SessionConsensusGateTest): e: file://<path>:158:28 Return type mismatch: expected 'com.jumpropeai.ai.OpticalRopeSignal', actual 'kotlin.Float'.
- 2026-12-08 [TemporalAI] Gradle(SessionConsensusGateTest): e: file://<path>:678:40 Unresolved reference 'hasWorld3D'.
- 2026-12-08 [TemporalAI] x1 pythonGoldenVectorsMatchForBothGatesAndS: java.lang.AssertionError: walk_up kinematic expected:<false>
