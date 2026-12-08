---
name: jumpvex-dsp-hardware
description: Domain-specific DSP, Camera2 optics, AI kinematic constants, and free cloud training boundaries (GitHub Actions & Google Colab T4) for Jumpvex Engine v19.
---

# Jumpvex DSP, Hardware & Cloud-Training Domain Skill

## Audio & DSP Constants
- **Airborne Rope Whoosh Band:** `2.5 kHz – 7.0 kHz`
- **Shoe Impact / Kick Drum Band:** `< 250 Hz`
- **STFT Sampling Rate:** `200 Hz` (`5 ms` hop)
- **Valid Rope-Whip-to-Foot-Landing Phase Lag:** `15 – 45 ms`

## Camera & Optics Constants
- **Max Exposure Time (`SENSOR_EXPOSURE_TIME`):** `<= 10 ms` (`1/100 s`) to prevent rope motion blur in `OpticalRopeTracker`.
- **Camera2 LEGACY Safety:** Any `Camera2Interop` shutter/FPS override MUST check `INFO_SUPPORTED_HARDWARE_LEVEL` and fall back safely to Auto-AE on `LEGACY` devices without crashing.

## AI & Kinematics Constants
- **Fixed Temporal Grid:** `LiveCausalJvx8Core` and `StudioOnnxTemporalCore` operate on a fixed `33.3 ms` (`30 FPS`) grid. If actual frame `dt` deviates `> 20%`, apply lightweight linear resampling on the 20-channel feature vector before neural inference.
- **IJRU Speed Sprint (`> 228 SPM` / `> 3.8 Hz`):** Left-right ankle vertical delta ($\Delta Y = Y_{\text{left\_ankle}} - Y_{\text{right\_ankle}}$) and `200 Hz` audio energy become primary cadence indicators over hip vertical displacement.

## Free Cloud Training Boundary (Google & GitHub Accounts Only — No Paid VPS)
- **Local Machine:** Run ONLY `python3 training/vm_pipeline/export_and_verify.py --check` or `--epochs 1` smoke tests.
- **Full Training (`--epochs 160`):**
  1. **GitHub Actions (Automated):** Trigger `.github/workflows/train-model.yml` via `workflow_dispatch` (`pipeline=v20`, `epochs=160`) to run `train_v20.py` + `calibrate_ai08.py` + `eval_holdout.py` and download the `jumpvex-v20-models` artifact (`push` runs fast unit/parity gates only).
  2. **Google Colab T4 GPU (Manual Fallback):** Output a ready-to-paste snippet for the user:
     ```bash
     !git clone https://github.com/iganramdani/Jumpvex.git && cd Jumpvex
     !pip install -r training/vm_pipeline/requirements.txt
     !python3 training/vm_pipeline/train_v20.py --features training/dataset/features_v18.jvxbin --out-dir training/models --epochs 160
     !python3 training/vm_pipeline/calibrate_ai08.py --features training/dataset/features_v18.jvxbin --model training/models/studio_temporal_v20.onnx --output training/models/ai08_grouped_cv_summary_v20.json
     ```

## Thermal-Aware Systems Engineering (Universal arm64-v8a SoCs)
- **DVFS & EAS Scheduler Sympathy ($P \propto C \cdot V^2 \cdot f$):** Race-to-Idle execution with contiguous primitive arrays (`FloatArray`/`IntArray`) or native Rust (`libjumpvex_core.so`); avoid sustained single-thread saturation or busy-wait spinlocks that trigger Prime/Big core voltage spikes.
- **DRAM Bandwidth & Cache Hierarchy Law:** Keep hot-path working sets in L1/L2 cache; process NV21 Y-plane ROIs in-place (`<= 7.2 KB`), forbid full-frame `YUV -> ARGB/RGB` conversions in Live 30/60 FPS loops, and cap HPSS median windows at `9–11 frames`.
- **CameraX Front-End Downscale Guard:** Force low-resolution `ImageAnalysis` streams (`480x360` or `640x480` with `STRATEGY_KEEP_ONLY_LATEST`) to prevent CPU software downscaling.
- **OS Thermal Telemetry (`PowerManager.OnThermalStatusChangedListener`):** Throttle secondary HUD redraws to `10–15 Hz` at `>= THERMAL_STATUS_MODERATE` while keeping the `33.3 ms` AI grid intact.

## Native Rust Hot-Path Offloading Rules (libjumpvex_core.so)
Target `aarch64-linux-android`.
- **Strict YAGNI Scope Boundary:** Offload ONLY high-frequency CPU/GC-heavy tight loops — the **200 Hz Sub-Band Audio & 9–11 frame HPSS pipeline** and **in-place NV21 Y-plane ROI (`<= 7.2 KB`) optical rope differencing** — to native Rust (`app/src/main/rust` -> `libjumpvex_core.so`). NEVER rewrite the **178 KB ONNX temporal model** (handled via reusable `OrtSession`), Google ML Kit/MediaPipe SDK wrappers, or Jetpack Compose UI in Rust.
- **Zero-Copy JNI Memory Contract:** Allocate `ByteBuffer.allocateDirect()` once at session initialization; pass raw buffer pointers to Rust (`env.get_direct_buffer_address`) for in-place SIMD NEON processing, validating `cap >= required_bytes` before constructing unsafe slices. Forbid per-frame `FloatArray`/`ByteArray` JNI copies or heap allocations across the boundary.
- **Lifecycle & Thread-Safety:** Pair every `initEngine(): Long` native pointer with an explicit deterministic `destroyEngine(ptr: Long)` on session teardown, and guard shared buffers against torn reads between `CameraX` and `AudioRecord` threads.
- **JVM Host-Test Parity (`verify_gradle.sh` Safety):** `./gradlew :app:testDebugUnitTest` runs on the host JVM (`x86_64`); never allow `System.loadLibrary("jumpvex_core")` to crash unit tests with `UnsatisfiedLinkError`. Either compile a host shared library for `java.library.path` during unit tests or provide a deterministic pure-Kotlin reference fallback outside Android ART.
- **Zero-Crate Bloat & Panic-Abort Release Profile:** Implement small hot-path kernels (9–11 element HPSS median sorting networks, NV21 ROI differencing) in pure Rust `std` without heavy external crates, commit `Cargo.lock`, and set `panic = "abort"`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"` in `Cargo.toml` `[profile.release]`.
- **Anti-Denormal Float Guard:** Flush subnormal floats (`abs(x) < 1e-12f32 -> 0.0f32`) inside IIR/One-Euro and audio decay loops to prevent 10x–100x ARM Cortex micro-stalls and thermal spikes.

## Anti-False-Positive & Biomechanical Guardrails
- **Calibrated Vertical Ankle Lift (`[SIG-04]`):** Require minimum calibrated vertical ankle lift `>= 1.5 cm` before confirming a jump peak to reject standing rope twirls and arm swings without an actual jump.
- **Physical Cadence & Refractory Cooldown:** Enforce a refractory cooldown of `>= 100 ms` between consecutive jumps (physical ceiling `<= 600 SPM`).
- **Non-Workout & Trip Rejection:** Maintain `0 false jumps` during standing rope twirl and `<= 1 false jump` per video on non-workout segments (standing idle, walking, picking up/setting down the phone, drinking water, or tripping).
- **AC Flicker Suppression & Jitter Parity:** Suppress 50/60 Hz indoor AC lighting flicker on NV21 ROI luma (`[CAM-01]`) and stabilize ankle/heel jitter via `OneEuroFilter` (`[SIG-01]`) with mandatory paired Kotlin/Python numerical golden-vector tests for filter outputs and boundary inputs. `python3 .agent/scripts/verify_schema_parity.py` verifies channel metadata only and cannot establish filter equivalence.
- **16 KB ELF Alignment & `RUST_PANIC_SAFE`:** Compile `libjumpvex_core.so` with `-C link-arg=-Wl,-z,max-page-size=16384` in `app/src/main/rust/.cargo/config.toml`, set `jniLibs.useLegacyPackaging = false` in `app/build.gradle.kts`, and enforce zero `.unwrap()`/`.expect()` or unchecked slice indexing across JNI boundaries (`std::panic::catch_unwind`, `RUST_PANIC_SAFE`).
- **Single-Source PyO3 Fallback & Modular Evolution:** Keep `OneEuroFilter`, `ParabolicPeakInterpolator`, `RopePhaseKalmanSolver` (3D rope phase on wrist `worldLandmarks` + optical/audio BDC hits), and SIMD NV21 ROI scanners in `jumpvex_core` with `try: import jumpvex_core except ImportError:` NumPy fallback in `extract_poses.py`. Keep `PoseBackbone` abstract (LiteRT/RTMPose-Tiny ready), future sequence models (Tiny Mamba/S4/MS-TCN) `< 300 KB` (`< 2%` CPU), and `jumpvex-core` decoupled from `ShuffleClassifier`, `rPPG`, and `2P Battle`.

## Promoted Fixes
- [SIG-02]: Unify CameraX & AudioRecord timestamps on elapsedRealtimeNanos + AudioRecord.getTimestamp() to eliminate 15-40 ms cross-modal clock drift.
- [AI-06]: Enforce 9-11 frame Rust HPSS sub-band split (60-250 Hz impact vs 2.5-8 kHz whoosh) with cross-band coincidence guard and extract_poses.py parity.
- [CAM-02]: Apply Zero-GC ankle-jerk trip & walking rejection plus 3D wrist-Z EB disambiguation before confirming jump peaks.
- [CAM-04]: Gate OpticalRopeTracker via heel ROI mean luma and edge-contrast uncertainty flags when rope visibility degrades.
- [SIG-03]: Run 80 Hz Butterworth wind HPF in Rust (mirrored in extract_poses.py) + 2s adaptive noise floor before percussive onset detection.
- [SIG-05]: Support Bluetooth TWS audio latency offset (-300..0 ms, default -150 ms) in PacemakerSynthesizer to align visual beats with earbuds.
- [SIG-06]: Compute Zero-GC Bilateral Asymmetry Index for left/right ankle lift and wrist amplitude in PlyometricAnalyzer.
- [SIG-07]: Reuse OrtSession across Studio runs, cache 20-ch features in MappedByteBuffer .jvxsidecar (JVXS), and route legacy Mali/Adreno/Helio GPUs to XNNPACK via SocGpuBlacklist.
- [CAM-05]: Apply 3-point parabolic peak interpolation (JumpvexNativeBridge.interpolatePeakMs) on 30/60 FPS & 200 Hz peaks to resolve Rope-to-Landing ms.
- [AI-01]: Train with ankle-foot keypoint dropout and hard negative-class augmentation to suppress non-workout false jumps.
- [AI-02]: Enforce >= 1.5 cm calibrated ankle-lift kinematic phase lock and >= 100 ms physical refractory gate.
- [AI-03]: Compute kinematic derivatives with actual dt and linear-resample onto the locked 33.3 ms (30 FPS) grid when dt drifts > 20%.
- [AI-04]: Validate model generalization against the 21-video strict hold-out dataset and manual ground truth in training/dataset.
- [AI-04]: Enforce zero-leakage hold-out guard (manifest_holdout20.tsv vs training manifests) and 0-FP negative clip gate via eval_holdout.py
- [AI-04]/[AI-02]: Gate candidate jump peaks with bidirectional hip/ankle bounce prominence instead of raw ptp to reject monotonic camera walk-ups and standing rope twirls
- [AI-08]: Keep uncalibrated session consensus opt-in; reset inference at capture gaps and calibrate only on verified athlete/source groups, never synthetic idx-modulo groups.
- [AI-08]: Validate reviewed half-open training intervals against source duration, group membership and hold-out exclusion; reject overlaps, nonfinite times and empty templates before negative mining.
- Schema metadata PASS never establishes numerical transform parity; require paired Kotlin/Python golden-vector tests before claiming equivalent signal transforms.
- [AI-08]: Mine only reviewed training-negative intervals, keep session boundaries and raw/gated candidate provenance, and exclude reserved records including backbone aliases.
- [AI-08]: Align per-frame negative weights through temporal-stretch augmentation (nearest-neighbor + 0-pad) and mask KD teacher supervision on reviewed negative event channels.
- [AI-08]: Enforce 165 ms refractory after the last accepted peak (never after a rejected peak) and select the last sample of flat summits for Python/Android parity.
- [AI-09]: Embed norm_mean/norm_std buffers inside StudioMultiScaleGru.forward() so exported studio_temporal_v20.onnx accepts raw unnormalized features directly in calibrate_ai08.py, eval_holdout.py, and Android.
- [AI-09]: Use GitHub Actions fan-out/fan-in parallel OOF (pipeline=v20 6-runner or pipeline=v20-sweep 20-runner with --studio-only OOF and parallel per-config calibration) to cut 5-fold OOF wall-clock from ~63 min to ~15-
