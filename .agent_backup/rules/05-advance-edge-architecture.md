# Rule 05: Advance Edge Architecture & Biomechanical Precision

## 1. Single-Source Native Rust DSP (`libjumpvex_core.so` + `PyO3`)
- **Single Source of Truth:** All core signal processing primitives (`OneEuroFilter`, `ParabolicPeakInterpolator`, `RopePhaseKalmanSolver`, and SIMD NV21 ROI scanners) MUST live in `app/src/main/rust/` (`jumpvex_core` crate) and compile simultaneously to:
  1. **Android JNI (`arm64-v8a` `cdylib`)** under package `com.jumpropeai.nativebridge`.
  2. **Python Wheel (`PyO3` / `maturin`)** imported by `training/vm_pipeline/extract_poses.py`.
- **Safe Transition Guardrail:** Python imports of `jumpvex_core` MUST use a `try: import jumpvex_core except ImportError:` wrapper with a mathematically identical NumPy fallback so local environments without `maturin` built never break `verify_schema_parity.py`.
- **Zero-Panic JNI (`RUST_PANIC_SAFE`):** Strictly forbid `.unwrap()`, `.expect()`, and unchecked slice indexing across FFI boundaries. Wrap JNI entry points in `std::panic::catch_unwind` and return safe fallback values on error.
- **Zero-GC JNI Bridge:** Never allocate `jbyteArray`, `jfloatArray`, or Kotlin heap objects per frame. Pass data via persistent direct `ByteBuffer`/`FloatBuffer` pools (`GetDirectBufferAddress`) to pass `python3 .agent/scripts/check_zero_gc.py`.

## 2. 16 KB ELF Page Alignment (Android 15/16+ Compatibility)
- Every native `.so` target for `aarch64-linux-android` MUST link with `-C link-arg=-Wl,-z,max-page-size=16384` in `app/src/main/rust/.cargo/config.toml` and set `jniLibs.useLegacyPackaging = false` in `app/build.gradle.kts`.

## 3. Physics-Informed Biomechanics & Sub-Frame Precision
- **Sub-Frame Millisecond Interpolation (`[CAM-05]`):** Apply 3-point parabolic peak interpolation on temporal probability curves (`p[t-1], p[t], p[t+1]`) and 200 Hz STFT envelopes to resolve **Rope Pass (`t_rope`)** and **Landing (`t_land`)** to sub-millisecond precision (`Rope-to-Landing ms`).
- **Continuous 3D Rope Phase ($\theta \in [0, 2\pi)$):** Drive 3D rope arc visualization (`Front / Side / Top`) using `RopePhaseKalmanSolver` locked onto `LEFT_WRIST` and `RIGHT_WRIST` `worldLandmarks` and corrected by optical/audio bottom-dead-center hits.
- **Adaptive One-Euro Filtering (`[SIG-01]`):** Filter ankle/heel landmarks with `OneEuroFilter` before vertical velocity or contact extraction to eliminate 30 FPS jitter with near-zero takeoff latency.

## 4. Helio G85 Thermal Envelope & Model Evolution
- **Target Hardware Budget:** MediaTek Helio G85 (2x Cortex-A75 @ 2.0 GHz + 6x Cortex-A55 @ 1.8 GHz, Mali-G52 MC2, no dedicated NPU). Keep total per-frame pipeline latency **<= 22 ms** (`RealtimeFactor <= 0.80x`) during 3-minute IJRU endurance sessions.
- **Fixed Evaluation Grid:** Keep AI temporal grid locked at **33.3 ms (30 FPS)** and audio STFT at **200 Hz (5 ms hop)**. Never use dynamic AI frame-skipping for thermal relief; throttle secondary UI canvas redraws to `10-15 Hz` via `ThermalGovernor` instead.
- **PoseBackbone Abstraction & Compact Sequence Models:** Keep pose detection behind a clean `PoseBackbone` interface so MediaPipe Pose can migrate to **Google LiteRT / RTMPose-Tiny** (GPU/NPU delegate) without touching Rust DSP or temporal heads. Keep future sequence models (**Tiny Mamba / S4 / Causal MS-TCN**) under **300 KB** (`< 2%` CPU).

## 5. Modular SDK Separation
- Keep `jumpvex-core` (kinematics, rope physics, audio HPSS, temporal inference) strictly decoupled from secondary extensions (`ShuffleClassifier`, `rPPG` torch/flash heart rate, `2P Battle`) to prevent thermal leakage and preserve cross-platform portability.
