# 05 — Advance Edge Architecture & Biomechanics

## [CRITICAL / BLOCKING] Native Rust DSP (`jumpvex_core`) & 16 KB ELF
- **Single-Source DSP:** Keep `OneEuroFilter`, `ParabolicPeakInterpolator`, `RopePhaseKalmanSolver`, and SIMD NV21 ROI scanners in `app/src/main/rust/` (`jumpvex_core`), compiled to Android JNI (`arm64-v8a` `cdylib` -> `com.jumpropeai.nativebridge`) + Python (`PyO3`/`maturin` -> `extract_poses.py`).
- **Python Fallback:** Wrap `import jumpvex_core` in `try/except ImportError` with identical NumPy fallback so `verify_schema_parity.py` never breaks without `maturin`.
- **RUST_PANIC_SAFE:** Forbid `.unwrap()`, `.expect()`, and unchecked indexing across FFI; wrap JNI entry points in `std::panic::catch_unwind`.
- **Zero-GC JNI:** Pass persistent direct `ByteBuffer`/`FloatBuffer` (`GetDirectBufferAddress`); never allocate `jbyteArray`/`jfloatArray` per frame.
- **16 KB Page Alignment:** Link `aarch64-linux-android` with `-C link-arg=-Wl,-z,max-page-size=16384` in `app/src/main/rust/.cargo/config.toml` and `jniLibs.useLegacyPackaging = false` in `app/build.gradle.kts`.

## [WORKFLOW] Biomechanics, Thermal & Modularity
- **Sub-Frame Precision (`[CAM-05]`):** 3-point parabolic peak interpolation on temporal curves + 200 Hz STFT envelopes for `t_rope` & `t_land` (`Rope-to-Landing ms`).
- **3D Rope Phase & Filtering:** Drive 3D arc via `RopePhaseKalmanSolver` on wrist `worldLandmarks` + optical/audio BDC hits; filter ankle/heel with `OneEuroFilter` (`[SIG-01]`).
- **Helio G85 Budget & Evolution:** Total per-frame latency `<= 22 ms` (`<= 0.80x` Live, 200 Hz / 5 ms STFT). Keep `PoseBackbone` abstract (LiteRT / RTMPose-Tiny ready); future sequence models (Tiny Mamba/S4/MS-TCN) `< 300 KB` (`< 2%` CPU).
- **Modular SDK:** Decouple `jumpvex-core` from secondary extensions (`ShuffleClassifier`, `rPPG`, `2P Battle`).
