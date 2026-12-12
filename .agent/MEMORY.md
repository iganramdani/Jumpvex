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
- Schema: 24 channels (`JVF8`), `KinematicSignalExtractor.kt` <-> `extract_poses.py`.
- R8 keep: `ai.onnxruntime.**`, `com.google.mediapipe.**`, `JVX8`/`JVX9` model loaders.
## Learned (auto)
- 2026-12-06 [Vision/Pose] [AI-05]: Py3.12 CI requires mediapipe==0.10.21 (0.10.14 lacks Py3.12 wheel) in requirements.txt
- 2026-12-06 [Vision/Pose] [SIG-07]: Legacy Mali-G52/Adreno 3xx-612 & Helio G85 GPUs stall on MediaPipe GPU; force XNNPACK via SocGpuBlacklist.
- 2026-12-06 [SchemaParity] [SIG-01]/[SIG-03]: Flush denormals <1e-12 in Rust/Kotlin DSP filters and mirror exact math in extract_poses.py
- 2026-12-08 [Training/v20] [AI-08]/[AI-09]: Keep per-frame negative weights at 1.0x, pair with positive-frame pos_weight + class-balanced sampling + overfit-1-batch test so positive recall never collapses.
- 2026-12-08 [Vision/Parity] [CAM-02]/[AI-09]: ML Kit Pose Fast masks 3D wristDiffZNorm to 0.0; verify Live/Studio parity before adding any 3D channel in v20.
- 2026-12-12 [Rust/Roadmap] [AI-09]: Post-Release-Gate Rust migration target: offload LiveCausalJvx9Core and KinematicSignalExtractor (20-ch One-Euro/VFR math) into libjumpvex_core.so for ARM NEON SIMD, true Zero-GC, and cross-platform portability once v20/v21 passes Hold-Out Gate (>=85% Strict, <=3 FP); keep Compose UI, Camera2, Media3, and ONNX/MediaPipe in Kotlin, verified against golden_vectors_v20.json (atol<=1e-4) with Kotlin JVM fallback.
- 2026-12-12 [Remediation/Post-exp027] [AI-08]/[AI-09]: Locked 5-point remediation plan after exp-027: (1) re-extract/unmask consistent ch19 opticalSubFootRopeEnergy or rope/audio-physics proxy; (2) expand Hold-Out negatives from 1 to 5-8 diverse hard-negative videos; (3) run full calibrate_ai08.py Pareto sweep (thresh<=0.85) + refractory/energy gate; (4) enforce trailing-window causal parity for all new temporal features for Live Android/Rust; (5) semi-auto pre-label the 6 pending Drive positive videos with champion inference for fast user delta verification.
- 2026-12-12 [AI-Playbook] [exp-013..035B]: Distilled 7 core AI/MLOps lessons into `.agent/memory/AI_LESSONS_LEARNED.md` (75.10% OOF record at exp-035B): data/label hygiene > blind layer churn, break bounce/ch19 shortcuts via low-lift & balanced dropout, physics coupling (23-ch ONNX-safe) > blind stacking, anti-Goodhart checkpointing & ch3-free margin loss, X-Ray forensic dual-slot waves, zero-leakage grouped CV, and 1:1 cloud-to-mobile ONNX/Zero-GC parity.
