# Jumpvex Global Teacher (JGT) Training Ledger (Auto-Generated — Do Not Edit Manually)

> **ZERO-TRUST GOVERNANCE NOTICE:** Every Global AI (JGT) experiment (`COMPLETED`, `FAILED`, or `ABORTED`) is permanently archived in `training/global_ai/runs/*.json` and deterministically rendered here by `flight_recorder_jgt.py`. Strictly isolated from Mobile AI (`TRAINING_LOG.md`).

## All-Time Global Teacher Champion

- **Champion Run:** `jgt-v11a-20261214` (`jgt-v11a-shared-altharm-purelr-softlin`, commit `22d1781`)
- **Benchmark (61 PF Videos, GT=3106):** StrictAcc = **93.01%** | MAE = **3.56 jumps** | TIER-1 = **92.28% (21/61)**

## Experiment Ledger

| UTC Date | Run ID | Slot / Mode | Status | Commit | StrictAcc (v3-Par / ZeroLeak) | MAE | TIER-1 | Delta vs Champ | Top Hardest (err) | Hypothesis / Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-13 18:30 | `jgt-v1-colab-t4` | `COLAB/V1_BASELINE` | `COMPLETED` | `colab` | **16.83%** / - | - | - | -76.18% | - | Initial offline GPU teacher prototype on Colab T4 establishing the 61-video Pure Freestyle benchmark (Total GT=3106). |
| 2026-12-13 19:45 | `jgt-v2-pinn-colab-t4` | `COLAB/V2_PINN` | `COMPLETED` | `colab` | **86.73%** / - | 6.76 | 91.1% (7/61) | -6.28% | - | Introducing Physics-Informed Neural Network (PINN) cadence prior and zero-init residual scaling on Colab T4 will jump StrictAcc... |
| 2026-12-13 21:15 | `jgt-v3-colab-t4` | `COLAB/V3_STAGE_AB_BLEND` | `COMPLETED` | `colab` | **89.99%** / - | 5.10 | 91.8% (34/61) | -3.02% | 040449_013:0, 040328_280:0 | Adding time-varying 2s local YIN + GPU Sym-SSM prior, savgol_filter derivatives, STFT audio, and RAFT-Small optical flow (Stage... |
| 2026-12-13 23:05 | `jgt-v4-2-kaggle-t4x2` | `A/V4_2_CACHE_EXTRACT` | `FAILED` | `caee1be` | **0.00%** / - | 496.00 | - | -93.01% | - | Migrating to Kaggle GPU T4 x2 with Pure PyTorch CUDA 13 FP16 YOLO11x-Pose will permanently cache 61/61 poses and improve over M... |
| 2026-12-13 23:45 | `jgt-v5a-murni-kaggle-t4x2` | `A/A_MURNI` | `COMPLETED` | `80bba03` | **75.95%** / - | 12.25 | 76.3% (31/61) | -17.06% | 052613_168:66 | Replacing F.softplus with multiplicative residual scaling and running YOLO11x-Pose (GPU-0) + MediaPipe (GPU-1) in 2x T4 paralle... |
| 2026-12-14 00:07 | `jgt-v5b-brutal-kaggle-t4x2` | `B/B_BRUTAL` | `COMPLETED` | `80bba03` | **76.78%** / - | 11.82 | 76.3% (22/61) | -16.23% | 052613_168:66, 054403_520:38 | Adding 3rd architecture (ConvNeXt-1D) on YOLO11x+BP-RAFT and 25 repo hard negatives on MP+BP-RAFT in 2x T4 parallel will improv... |
| 2026-12-14 00:30 | `jgt-v6a-20261214-002048` | `A/A_MURNI` | `COMPLETED` | `9142bbb` | **90.00%** / 89.31% | 5.09 | 90.6% (23/61) | -3.01% | 040449_013:30, 055205_353:26 | Restoring 100% verbatim JGT-v3 local 2s YIN + GPU Sym-SSM prior, savgol_filter kinematics, STFT audio, zero-init residual heads... |
| 2026-12-14 00:30 | `jgt-v6b-20261214-002404` | `B/B_BRUTAL` | `COMPLETED` | `9142bbb` | **90.10%** / 88.53% | 5.04 | 93.5% (16/61) | -2.91% | 040449_013:32, 055205_353:21 | Adding a 3rd Zero-Init ConvNeXt-1D temporal head, RAFT-fused local 2s YIN prior, and 20 repository hard-negative (GT=0) clips f... |
| 2026-12-14 00:54 | `jgt-v7a-20261214-004821` | `A/A_MURNI` | `COMPLETED` | `4f33d82` | **90.77%** / 90.05% | 4.70 | 89.4% (18/61) | -2.24% | 040449_013:35, 055205_353:23 | Applying all 5 forensic Path-1 fixes (gate bias 3.0, Jury-1 peak-density prior + RAFT-fused de-duplicated Sym-SSM, fair Huber j... |
| 2026-12-14 00:54 | `jgt-v7b-20261214-005313` | `B/B_BRUTAL` | `COMPLETED` | `4f33d82` | **90.22%** / 88.06% | 4.98 | 90.0% (10/61) | -2.79% | 040449_013:43, 055205_353:27 | Layering 5 FPS DINOv2-Small (vit_small_patch14_dinov2) visual VAR camera embeddings with strictly zero-leakage fold-local PCA-1... |
| 2026-12-14 05:34 | `jgt-v8b-20261214-053400` | `B/B_BRUTAL` | `COMPLETED` | `7742dbc` | **90.34%** / 89.96% | 4.92 | 88.1% (15/61) | -2.67% | 040449_013:35, 055205_353:20 | Mounting v7b's permanent 61/61 DINOv2-Small cache and converting it into 7 scene-invariant temporal dynamics channels fed throu... |
| 2026-12-14 05:39 | `jgt-v8a-20261214-053743` | `A/A_MURNI` | `COMPLETED` | `7742dbc` | **90.59%** / 90.10% | 4.79 | 88.9% (13/61) | -2.42% | 040449_013:36, 055205_353:20 | Adding foot-dominant harmonic unlock (lags down to 6 = 5Hz), airborne and side-swing-aware prior_rate (80/20 j1_dens blend), an... |
| 2026-12-14 06:09 | `jgt-v9a-20261214-060520` | `A/A_MURNI` | `COMPLETED` | `ba5ba09` | **89.71%** / 89.32% | 5.24 | 86.9% (18/61) | -3.30% | 040633_539:61, 040449_013:36 | Decoupling Stage-0 Dedicated Jump-Rope Presence Gate (61 Pos + 47 Verified Negs, pose+STFT audio, tau_zero=0.25) from Stage-1 P... |
| 2026-12-14 06:09 | `jgt-v9b-20261214-060308` | `B/B_BRUTAL` | `COMPLETED` | `ba5ba09` | **89.14%** / 88.40% | 5.53 | 83.7% (20/61) | -3.87% | 040633_539:61, 040449_013:36 | Adding explicit pure-bfe_f peak-density as channel 36 (in_ch=36) and applying a 4-second sliding-window Stage-0 presence gate (... |
| 2026-12-14 06:40 | `jgt-v10a-20261214` | `A/A_MURNI` | `COMPLETED` | `d6c1edf` | **91.90%** / 91.41% | 4.13 | 93.2% (18/61) | -1.11% | 040449_013:22, 055205_353:20 | Decoupled 37ch Stage-0 (TAU_HARD=0.12 + peak-floor safety, 100% recall) + Alt-Harmonic Unlock + 35ch Murni |
| 2026-12-14 06:40 | `jgt-v10b-20261214` | `B/B_BRUTAL` | `COMPLETED` | `d6c1edf` | **91.39%** / 90.84% | 4.38 | 91.0% (18/61) | -1.62% | 040633_539:29, 040449_013:23 | Decoupled 37ch Stage-0 + Alt-Harmonic Unlock + 36ch Brutal + Conditional 4s Window Gate (full_p0 < 0.45) |
| 2026-12-14 07:16 | `jgt-v11a-20261214` | `A/A_MURNI` | `COMPLETED` | `22d1781` | **93.01%** / 92.61% | 3.56 | 92.3% (21/61) | CHAMP | 055205_353:19, 052613_168:16 | Shared MP heel/toe is_alt_harm to YOLO11x + ssm_freq align + Pure L2-LogReg Stage-0 (Hard@0.21 + Safety + SoftLinear) |
| 2026-12-14 07:16 | `jgt-v11b-20261214` | `B/B_BRUTAL` | `COMPLETED` | `22d1781` | **92.92%** / 92.52% | 3.60 | 92.2% (20/61) | -0.09% | 055205_353:16, 052613_168:16 | Shared MP heel/toe is_alt_harm to YOLO11x + ssm_freq align + Pure L2-LogReg Stage-0 (Hard@0.21 + Safety + Soft2 + Safety-Bypass... |
| 2026-12-14 10:29 | `jgt-v12a-20261214` | `A/A_MURNI` | `COMPLETED` | `6f8c98c` | **89.76%** / 88.91% | 5.21 | 91.1% (27/61) | -3.25% | 040328_280:74, 040449_013:24 | Fusing symmetric BP-RAFT and fold-local DINOv2 into zero-leakage Stage-0 with missing-file fallback, windowed is_alt_harm(t), v... |
| 2026-12-14 10:29 | `jgt-v12b-20261214` | `B/B_BRUTAL` | `COMPLETED` | `6f8c98c` | **88.17%** / 87.47% | 6.02 | 84.7% (33/61) | -4.84% | 040328_280:89, 055703_487:26 | Aggressive JGT-v12 challenger combining stronger sym108 Stage-0 weighting (alpha=0.72, quadratic soft gate, 0.54 window bypass)... |
| 2026-12-14 11:24 | `jgt-v12.1a-20261214` | `A/A_MURNI` | `COMPLETED` | `d2c2ade` | **92.91%** / 92.30% | 4.09 | - | -0.10% | - | Decoupling Stage-0 soft-ramp (0.24..0.36 linear, no stacked window-gate), restoring v11 full-clip is_alt_global lock, guarding ... |
| 2026-12-14 11:24 | `jgt-v12.1b-20261214` | `B/B_BRUTAL` | `COMPLETED` | `d2c2ade` | **92.59%** / 90.60% | 3.61 | - | -0.42% | - | Tightening Stage-0 soft-ramp (0.27..0.42 power=1.25) and restricting window-gate to p0 < 0.38, plus full-clip is_alt_global loc... |

## Cross-Backbone Matrix (YOLO11x-Pose vs MediaPipe)

| Run ID | Mode | YOLO11x-Pose | MediaPipe | Cross 50/50 | Runtime |
|---|---|---|---|---|---|
| `jgt-v5a-murni-kaggle-t4x2` | `A_MURNI` | 75.32% | 74.83% | **75.95%** | 766s |
| `jgt-v5b-brutal-kaggle-t4x2` | `B_BRUTAL` | 76.78% | 71.80% | **75.98%** | 1210s |
| `jgt-v6a-20261214-002048` | `A_MURNI` | 88.25% | 89.82% | **89.80%** | 508s |
| `jgt-v6b-20261214-002404` | `B_BRUTAL` | 89.26% | 90.10% | **89.94%** | 780s |
| `jgt-v7a-20261214-004821` | `A_MURNI` | 89.80% | 89.89% | **90.77%** | 326s |
| `jgt-v7b-20261214-005313` | `B_BRUTAL` | 90.06% | 86.76% | **89.80%** | 684s |
| `jgt-v8b-20261214-053400` | `B_BRUTAL` | 89.03% | 90.29% | **90.23%** | 422s |
| `jgt-v8a-20261214-053743` | `A_MURNI` | 89.59% | 90.22% | **90.57%** | 385s |
| `jgt-v9a-20261214-060520` | `A_MURNI` | 89.14% | 88.25% | **89.60%** | 367s |
| `jgt-v9b-20261214-060308` | `B_BRUTAL` | 88.38% | 88.15% | **89.13%** | 352s |
| `jgt-v10a-20261214` | `A_MURNI` | 90.22% | 91.17% | **91.77%** | 366s |
| `jgt-v10b-20261214` | `B_BRUTAL` | 89.59% | 90.69% | **91.30%** | 345s |
| `jgt-v11a-20261214` | `A_MURNI` | 92.21% | 91.72% | **92.94%** | 359s |
| `jgt-v11b-20261214` | `B_BRUTAL` | 92.05% | 91.84% | **92.92%** | 337s |
| `jgt-v12a-20261214` | `A_MURNI` | 89.27% | 88.81% | **89.70%** | 633s |
| `jgt-v12b-20261214` | `B_BRUTAL` | 87.47% | 87.12% | **88.16%** | 748s |
| `jgt-v12.1a-20261214` | `A_MURNI` | 92.44% | 91.38% | **92.54%** | 611s |
| `jgt-v12.1b-20261214` | `B_BRUTAL` | 90.53% | 89.70% | **90.88%** | 828s |

## Recurring Hardest-Video Watchlist

| Video ID | Appearances in Top-6 | Latest GT | Latest Pred | Latest AbsErr |
|---|---|---|---|---|
| `VID_20261122_052613_168` | 17 | 30 | 49.7 | 19.7 |
| `VID_20261123_040449_013` | 15 | 108 | 83.9 | 24.1 |
| `VID_20261122_055205_353` | 13 | 41 | 57.0 | 16.0 |
| `VID_20261122_054519_197` | 9 | 10 | 21.1 | 11.1 |
| `VID_20261123_040631_603` | 9 | 139 | 150.1 | 11.1 |
| `VID_20261123_040633_539` | 8 | 61 | 42.3 | 18.7 |
| `VID_20261123_040328_280` | 5 | 92 | 3.1 | 88.9 |
| `VID_20261211_115858_235` | 5 | 38 | 52.4 | 14.4 |
| `VID_20261123_040730_979` | 3 | 108 | 89.4 | 18.6 |
| `VID_20261123_080907_287` | 3 | 51 | 38.3 | 12.7 |

## Stage 5 Referee 1 (`JGT-v13` 37-ch Pose & Body Rhythm, Colab T4, 2026-12-15)

| Run ID | Dataset Scope | OOF AUROC | Pos MAE | NegFP (>1) | Runtime | Notes |
|---|---|---|---|---|---|---|
| `jgt-v13-core170-20261215` | 170 Core PF (`99` Pos / `71` Neg) | **0.9771** | 15.626 | 4 / 71 | 8.1 min | Pilot run validating uniform 5-10s random window cropping. |
| `jgt-v13-full1656-20261215` | 1,656 Clips (`287` Pos / `1,369` Neg) | **0.9971** | **5.044** | **22 / 1,369** (98.39% clean) | 31.91 min | 5-Fold OOF (F0 MAE=4.75/FP=2, F1 6.58/4, F2 4.26/6, F3 5.73/2, F4 3.87/8). Quarantine Rescue (4.93 min, `1,090` clips): `273` Pos (`213` High `w=0.80`, `60` Med `w=0.60`) + `623` Clean Neg (`<0.35`, `w=0.80`) + `194` Rejected. Core-170 30Hz distill `PosMAE=5.15`; crushed all Top-6 negative villains (`0.00-6.46`). |

## Stage 5 Referee 2 v2 & Referee 3 Audio (2026-12-18)

| Run ID | Referee / Modality | Platform | Dataset Scope | Mean Fold AUROC | Pooled OOF AUROC | ONNX Size & Parity | Notes |
|---|---|---|---|---:|---:|---|---|
| `colab-cpu-20261218-jgt-referee2-v2` | Referee 2 v2 (`Wrist-Crop Handle`, `MobileNetV3-Small`) | Colab CPU | 185 Core PF (`verified_groups.csv`, 5-Fold) | — | **0.9526** | `3.828 MB` (`parity_pass=True`, `6.26e-07`) | Stored in `MyDrive/Jumpvex/jgt/JGT_v13_Referee2_WristHandle_Out/`. |
| `kaggle-cpu-20261218-jgt-referee2-v2` | Referee 2 v2 (`Wrist-Crop Handle`, `MobileNetV3-Small`) | Kaggle 5-CPU (`0%` GPU, ~9.5 min) | 185 Core PF (cleaned 3 mislabels, IJRU excluded) | **0.9635** | **0.9569** | `3.828 MB` (`parity_pass=True`) | 3/5 folds `>= 0.985` (F0 `0.9851`, F1 `0.9876`, F3 `0.9937`). Mean-vs-Pooled gap cut `-62%` (`0.0173 -> 0.0066`). |
| `colab-cpu-20261218-jgt-referee3-audio` | Referee 3 (`Audio Whip & Slap`, Log-Mel CNN) | Colab CPU | 167 Audible Core PF | — | **0.8045** | `0.242 MB` (`parity_pass=True`, `4.84e-08`) | Joint Eyes+Ears AUROC **`0.9608`**. Stored in `MyDrive/Jumpvex/jgt/JGT_v13_Referee3_AudioWhip_Out/`. |
| `kaggle-cpu-20261218-jgt-referee3-audio` | Referee 3 (`Audio Whip & Slap`, Log-Mel CNN) | Kaggle 1-CPU (`0%` GPU, 122.1s) | 142 Audible Core PF (`8` silent skipped) | **0.7999** | **0.8021** | `0.242 MB` (`parity_pass=True`, `6.41e-07`) | BGM/Mute-gated Joint Eyes(80%)+Ears(20%) AUROC **`0.9603`** (`+0.0068` over Eyes alone `0.9534`). |

## Stage 5 Full 3-Referee VAR Panel OOF Audit (`jgt_v13_var_3referee_panel.py`, `tau=2.0`, 2026-12-18)

| Evaluation Scope & Mode | OOF AUROC | `GOLD_POSITIVE` Purity | `GOLD_HARD_NEGATIVE` Purity | `Ropeless Veto` Precision | `QUARANTINE` |
|---|---:|---:|---:|---:|---:|
| 149-Vid Overlap: Wasit 1 Pose Only | 0.9651 | 76/78 (97.44%) | 59/66 (89.39%) | — | 5 (4 pos, 1 neg) |
| 149-Vid Overlap: Wasit 2 v2 Eyes Only | 0.9633 | 78/83 (93.98%) | 38/39 (97.44%) | 34/35 (97.14%) | 27 (8 pos, 19 neg) |
| 149-Vid Overlap: Wasit 3 Ears Only | 0.7920 | 45/52 (86.54%) | 14/15 (93.33%) | — | 82 (41 pos, 41 neg) |
| 149-Vid Overlap: 2-Ref (Eyes + Ears) | 0.9696 | 78/80 (97.50%) | 36/37 (97.30%) | 26/26 (100.00%) | 32 (8 pos, 24 neg) |
| **149-Vid Overlap: Full 3-Ref VAR (Pose + Eyes + Ears)** | **0.9829** | **75/75 (100.00%)** | **47/50 (94.00%)** | **26/26 (100.00%)** | **24 (9 pos, 15 neg)** |
| **185-Vid Full Pool: Full 3-Ref VAR (149 x 3-Ref + 36 x 2-Ref)** | **0.9773** | **97/97 (100.00%)** | **52/56 (92.86%)** | **30/30 (100.00%)** | **32 (13 pos, 19 neg)** |

- **Verified Pose-Villain Interception (Zero Leakage):** All 3 overlapping Pose NegFP villains were caught by the 3-Referee VAR panel (`batch_process_2` -> `GOLD_HARD_NEGATIVE` via Ropeless Veto; `VID_20261128_081347_668` & `VID_20261128_112031_395` -> `QUARANTINE`).

## Stage 5 Referee 4 Roadmap (`DINOv2-Small` + `RAFT-Small` Full-Frame Vision, Queued 2026-12-18)

- **Pipeline:** `training/vm_pipeline/colab_cli_jgt_referee4_dinoraft.py` + `training/vm_pipeline/jgt_referee4_dinoraft.py` on Colab T4 GPU.
- **Scope:** Uniform re-extraction of all `185` Core PF MP4s (excluding 26 Hold-Out & IJRC) using `DINOv2-Small` (5 FPS, 384-d full-frame) + `RAFT-Small` (15 FPS, 4-ch `[oh_flow, uf_flow, body_flow, bg_flow]`), followed by 5-Fold `GroupKFold` training and **Full 4-Referee VAR** evaluation.
