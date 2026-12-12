# Jumpvex Long-Term Memory (<= 60 lines, auto-compacted by evolve_engine.py)
## Hard Benchmarks
- Mixed-dataset OOF Champion (`exp-040B`, 51 runs): StrictAcc 75.13%; VolAcc 88.60%; MLP-SupCon 0.025 (field-verified 0 FP on shuffle boxing).
- Pure Freestyle Baseline (`exp-042A`, `exclude_ijrc=true`, 152 videos): StrictAcc 69.88%; NegFP 237 (-55 FP vs exp-035B).
- Baseline Device: Redmi Note 9 (Helio G85, 4 GB RAM, `arm64-v8a`), target Live `RealtimeFactor <= 0.80x` (`<= 22 ms/frame`).
## Invariants & Traps
- Pure Freestyle Pivot: 100% Pure Freestyle & Footwork (NO IJRC/IJRU in code, UI, or primary training).
- Zero-GC: pre-allocated `FloatArray`/`IntArray` & `DirectByteBuffer` in 30/60 FPS and 200 Hz loops.
- Watermark Zero-Touch: NEVER modify `WorkoutCardRenderer.kt` or `JUMPVEX_SIGNATURE` layout.
- Vision & Optical: ML Kit NV21 + MediaPipe Full hybrid; 5-slope Radon slant-stack + grounded-heel ROI + 3-frame min-diff; real EGL14 `GL_RENDERER` probe for `SocGpuBlacklist`.
- Audio & IMU: 200 Hz STFT, 15-tap Blackman-sinc FIR, Dual-Path SuperFlux + SFM; Pacemaker click `< 2 kHz` + `35 ms` echo mute; `PocketImuEngine` world-frame quaternion (`10_000 us`) + Butterworth + 180/360 spin.
- Rust CI (`release.yml`): ALWAYS invoke `cargo ndk --version` (space, NEVER `cargo-ndk --version`) and run `cargo ndk -t arm64-v8a -p 26 -o ../jniLibs build --release --features android` inside `app/src/main/rust` with 16 KB page alignment (`-Wl,-z,max-page-size=16384`).
- Schema & Parity: 24 channels (`JVF8`), `KinematicSignalExtractor.kt` <-> `extract_poses.py`; 27 ONNX-safe derived channels in `StudioMultiScaleGru._kinematic_coupling`; `.jvxsidecar` v3 content-addressed fast-path.
- R8 keep: `ai.onnxruntime.**`, `com.google.mediapipe.**`, `native <methods>`, `JVX8`/`JVX9` model loaders.
## Learned (auto)
- 2026-12-06 [Vision/Pose] [AI-05]: Py3.12 CI requires `mediapipe==0.10.21` in `requirements.txt`.
- 2026-12-06 [Vision/Pose] [SIG-07]: Legacy Mali-G52/Adreno 3xx-612 & Helio G85 GPUs stall on MediaPipe GPU; force XNNPACK via `SocGpuBlacklist` using real EGL14 `GL_RENDERER` probe.
- 2026-12-06 [SchemaParity] [SIG-01]/[SIG-03]: Flush denormals `<1e-12` in Rust/Kotlin DSP filters and mirror exact math in `extract_poses.py`.
- 2026-12-08 [Training/v20] [AI-08]/[AI-09]: Keep per-frame negative weights at 1.0x, pair with positive `pos_weight` + class-balanced sampling + `hard_negative_margin_loss` on `ch0..2` only (never `ch3`).
- 2026-12-12 [AI-Playbook] [exp-013..042A]: Distilled 9 core AI/MLOps lessons into `.agent/memory/AI_LESSONS_LEARNED.md`: Pure Freestyle `exclude_ijrc` drops NegFP (`-55`) but requires rebalancing `pos_weight=4.2`, `p_ch19_drop=0.35` (5/8 worst positives had `ch19=0.00`), and `low_lift_scale_min=0.40`; pair with 27-ch `[SIG-10]` coupling, MLP-SupCon `0.025`, Top-3 Soup, and `[AI-19]` expected-count loss.
- 2026-12-13 [Termux/CI] [Wave9]: Include `<prefix>` (`exp043`, `exp044`) in git bundle filenames so `termux_exp_go.py <prefix>` auto-detects `*<prefix>*bundle*` without `--skip-git`; `cargo-ndk v4` requires `cargo ndk` subcommand syntax.
