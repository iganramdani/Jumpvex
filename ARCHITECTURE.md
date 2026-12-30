# Jumpvex Architecture

Jumpvex uses a **Functional Core, Imperative Shell** architecture across three strictly separated languages, targeting real-time 30/60 FPS rope-skipping analysis on **Redmi Note 9 (MediaTek Helio G85, Android 12, 4 GB RAM, `arm64-v8a`, 16 KB ELF alignment)**.

## 1. Three-Language Ownership & Dependency Rule

Dependency arrows point strictly inward: **Android Kotlin / Python ML -> `jumpvex_core` (Rust)**.

- **Rust (`app/src/main/rust/` — `jumpvex_core`):** Pure functional core and Single Source of Truth (SSoT) for all deterministic math, DSP, audio HPSS/Log-Mel, optical ROI, SimCC decoding, 24-ch feature extraction, Mini-VAR gating, and offline/online decoding. Exported via JNI (`--features android`) and PyO3 (`--features python`).
- **Kotlin (`app/src/main/java/com/jumpropeai/`):** Minimal 2-layer Android shell (**UI Layer** + **Data/Engine Layer**; Domain `UseCase` classes strictly optional). Owns CameraX, `MediaCodec`, Jetpack Compose HUD, audio/IMU/PPG listeners, Room/DataStore, ONNX Runtime invocation, and the thin Zero-GC `JumpvexNativeBridge`.
- **Python (`training/vm_pipeline/`, `.agent/scripts/`):** Off-device ML lab only (PyTorch training, 6-Referee Cloud VAR harvesting, X-Ray calibration, ONNX export, CI parity gates).

## 2. Timeless Rust Crate Map (`app/src/main/rust/src/`)

Keep the crate strictly to these domain-named modules (no version tokens in filenames):

- `lib.rs` (< 80 lines): Thin facade declaring modules and public re-exports.
- `audio.rs`: Sub-band HPSS (`SubBandHpssRing`, batch/causal), 80 Hz wind high-pass biquad, adaptive noise floor gate, SuperFlux SFM, radix-2 FFT, Ref 3 Log-Mel 2-ch, audio confidence.
- `vision.rs`: YUV420-to-Y/ARGB converter, optical ROI diff & 5-slope Radon 3-frame detector, sparse Lucas-Kanade tracker, Ref 2 Eyes geometry/crop, `decode_simcc_1d`.
- `dsp.rs`: Parabolic peak interpolation, `OneEuroFilter`, `RopePhaseKalmanSolver`, Catmull-Rom 6-ch batch, `one_euro_pose_step`, RTS zero-phase Kalman 1D, autocorrelation SQI, `decode_offline_viterbi_dp`, session consensus & peak selection gates.
- `mini_var.rs`: Mini-VAR pooling/gating (`evaluate_mini_var_gate`), trick/multiplicity resolvers (`resolve_trick_factorized`), `OnlineModeDecoderState`.
- `pose_roi.rs` *(Shot 2)*: Detector-free Self-Bootstrap ROI tracker, Zero-GC bilinear crop/normalize to NCHW Float32, SimCC frame unprojection.
- `features.rs`: 24-ch kinematic feature extractor via flat little-endian `ByteBuffer` (`Jvf8ExtractorState` -> Halpe26 upgrade in Shot 2).
- `jni_bridge.rs`: All `#[cfg(feature = "android")]` `Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_*` exports wrapped in `catch_unwind`.
- `py_bridge.rs`: All `#[cfg(feature = "python")]` `#[pyfunction]` and `#[pymodule]` exports for `jumpvex_core`.

## 3. Helio G85 Zero-GC & Runtime Invariants

- **In-Place Buffer Mutation:** Hot-loop Rust kernels mutate caller-owned pre-allocated slices (`&mut [f32]`, flat little-endian `ByteBuffer`) instead of allocating `Vec` or `Bitmap` objects per frame.
- **Zero-Panic FFI:** `lib.rs` denies `clippy::unwrap_used` and `clippy::expect_used`; every JNI entry wraps execution in `std::panic::catch_unwind`.
- **Deterministic Testability:** Every Rust core module accepts explicit raw slices/structs so 100% of math and state transitions run under `cargo test` with zero camera, MP4, or emulator dependencies.

## 4. Negative Invariants (Hard Prohibitions)

- **No I/O in Rust Core:** `jumpvex_core` MUST NEVER call `std::fs::*`, `std::net::*`, or `std::process::*` (enforced by `app/src/main/rust/clippy.toml`).
- **No Direct JNI in Android UI:** `com.jumpropeai.ui.*` MUST NEVER import `JumpvexNativeBridge` directly; native calls route through engine/data layers.
- **No Versioned Source Filenames:** Never encode version numbers (`v8`, `v10`, `jvf8`, `jvf9`) in new `.rs`, `.kt`, or `.py` filenames; keep schema versions as constants inside code.
- **No Duplicate Math:** Never re-implement formulas exported by `jumpvex_core` in Kotlin or Python (JVM/NumPy fallbacks exist strictly for non-native unit tests).
- **No Python in APK & No Eval-Lock Edits:** Zero Python ships in the Android APK; locked evaluation scripts/manifests require explicit approval and `[ALLOW-EVAL-EDIT]`.

## 5. Automated CI Fitness Functions

1. **Versionless Filename Ratchet** (`.agent/scripts/verify_schema_parity.py --check-sprawl`): Blocks any new `.rs`/`.kt`/`.py` file matching `(?:^|_)(?:v\d+|jvf\d+)(?:_|\.)` outside the frozen `origin/main` legacy allowlist.
2. **Pure Functional Core Guard** (`app/src/main/rust/clippy.toml` + `.github/workflows/agent-gates.yml`): Enforces `-D clippy::disallowed_methods -D clippy::disallowed_types` across all Rust targets.
3. **Multi-File Parity & Kotlin `ui/` Isolation Guard** (`.agent/scripts/verify_schema_parity.py`): Scans `app/src/main/rust/src/*.rs` for 24-ch clamp bounds, JNI, and PyO3 contract parity, and blocks new `com.jumpropeai.ui.*` references to `JumpvexNativeBridge`.
