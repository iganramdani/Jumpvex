# Jumpvex Long-Term Memory (<= 60 lines, auto-compacted by evolve_engine.py)
## Hard Benchmarks
- Mobile AI Pure Freestyle Record (`exp-050A`, Wave 16A, `69ccb0f`): StrictAcc **72.9058%** | VolAcc **92.3848%** | 284 NegFP | Fused 5-fold ONNX `1.598 MB` (`3.81e-06`), `JVX9` diff `2.09e-07` (`wrist_at_hip` z-space + `soup_top_k=1`). Active 163-vid PF config: `exp-053a` (`hard_neg_mult=2.8`, Lens #21, `ckpt_min_epoch=11`, `refit=40`).
- Global Teacher (`JGT-v12.1A`, `d2c2ade`, ACTIVE STAGE-4 TEACHER, 61 PF / GT=3,106): **92.30%** Zero-Leak / **92.71%** v3-Parity | **ALL-TIME RECORD TIER-1 `92.91% (34/61)`** | Stage-0 AUROC **`0.9717`** (`v12.1B`: **`0.9721`**, `NegFP(47)=296.7`) | `NegFP(20)=197.3` (`-33.9%` vs v11A) | 10-Trick VAR `3,089/3,106 (99.45%)` | Clean 30 Hz `jgt_v12_oof_30hz_distill.npz` (`186.4 KB`) live on `iganramdani/jumpvex-global-teacher-v12a-murni`. (`JGT-v11A` raw reference: `92.61%` ZL, AUROC `0.9477`, TIER-1 `21/61`).
- Active APK vs Release Target: Tagged `v8.3.2` (`versionCode=51`) ships `JVX8` 20-ch (`live_causal_v18.jvxmodel`); Stage 4 Teacher-distilled `JVX9` 24-ch (`2586920bb8dbc29e`) + Fused 5-fold Studio ONNX targets **Public Release `v9.0.0` (`versionCode=52`)** after passing OOF (`>=80%`, `NegFP<=5`) & 26-video Hold-Out (`>=85%`, `NegFP<=3`, Helio G85 `<=0.80x`).
- Baseline Device: Redmi Note 9 (Helio G85, 4 GB RAM, `arm64-v8a`), target Live `RealtimeFactor <= 0.80x` (`<= 22 ms/frame`).
## Invariants & Traps
- Pure Freestyle Pivot: 100% Pure Freestyle & Footwork (`exclude_ijrc: true`; NO IJRC/IJRU in code, UI, or primary training).
- Zero-GC: pre-allocated `FloatArray`/`IntArray` & `DirectByteBuffer` in 30/60 FPS and 200 Hz loops.
- Watermark Zero-Touch: NEVER modify `WorkoutCardRenderer.kt` or `JUMPVEX_SIGNATURE` layout.
- Cloud GPU & Kaggle Lock: NEVER run heavy video/MediaPipe extraction on local VM; lock Kaggle `machineShape="Gpu"` (`GPU T4 x2`) with 10s ghost-queue timeout.
- Rust CI (`release.yml`): ALWAYS invoke `cargo ndk --version` (space, NEVER `cargo-ndk --version`) and build inside `app/src/main/rust` with 16 KB ELF alignment (`-Wl,-z,max-page-size=16384`).
- Schema & Parity: 24 channels (`JVF8`, `2586920bb8dbc29e`), `KinematicSignalExtractor.kt` <-> `extract_poses.py`; `.jvxsidecar` v3 content-addressed fast-path.
- R8 keep: `ai.onnxruntime.**`, `com.google.mediapipe.**`, `native <methods>`, `JVX8`/`JVX9` model loaders.
## Learned (auto)
- 2026-12-06 [Vision/Pose] [AI-05]/[SIG-07]: Py3.12 CI requires `mediapipe==0.10.21`; force XNNPACK via `SocGpuBlacklist` using real EGL14 `GL_RENDERER` probe on Mali-G52/Helio G85.
- 2026-12-08 [Training/v20] [AI-08]/[AI-09]: Keep `hard_negative_margin_loss` on `ch0..2` only (never collapse `ch3` `active_session`).
- 2026-12-13 [Wave16-17]: Keep `gate_bias_scale=0.0`, `soup_top_k=1`, `ckpt_min_epoch=11`, `refit=40`, Lens #21 `opt_rope_leg_diff`, and `shuffle_veto=5.5@0.35`. Retired dead ends: sub-foot Radon `ch19`, 4 audio lenses, `v21_glu`, `soup_top_k=3`, `gate_bias_scale>0`, raw-zero `p_ch19_drop>0`.
- 2026-12-14 [GlobalTeacher] [Stage2-3]: Symmetric `sym108` cache gives 3.9x `uf_rms` separation; handle 8 missing `SaveInta` negs via zero-leakage pose+STFT fallback (no `has_sym` indicator) + Bayes prior-odds shift; use thread-local RNG in 2x T4 parallel training and `GroupKFold` in inner-CV calibration.
- 2026-12-14 [GlobalTeacher] [JGT-v12.1]: Decoupled Slot A `[0.24, 0.36]` recovered `+3.39%` (`92.30%` ZL), record TIER-1 `34/61 @ 92.91%`, AUROC `0.9717`/`0.9721`, `99.45%` 10-trick volume, and clean 30 Hz `oof_rates_clean` for Stage 4; 1D `p0` sweep cannot push `NegFP(47)<250` without hitting `040328_280` (`p0~0.36`) -> defer YOLO11x-in-Stage-0 to Stage 5 `JGT-v13`.
