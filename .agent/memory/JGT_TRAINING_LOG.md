# Jumpvex Global Teacher (JGT) Training Ledger (Auto-Generated — Do Not Edit Manually)

> **ZERO-TRUST GOVERNANCE NOTICE:** Every Global AI (JGT) experiment (`COMPLETED`, `FAILED`, or `ABORTED`) is permanently archived in `training/global_ai/runs/*.json` and deterministically rendered here by `flight_recorder_jgt.py`. Strictly isolated from Mobile AI (`TRAINING_LOG.md`).

## All-Time Global Teacher Champion

- **Champion Run:** `jgt-v3-colab-t4` (`jgt-v3-local-yin-symssm-raft-blend`, commit `colab`)
- **Benchmark (61 PF Videos, GT=3106):** StrictAcc = **89.99%** | MAE = **5.10 jumps** | TIER-1 = **91.79% (34/61)**

## Experiment Ledger

| UTC Date | Run ID | Slot / Mode | Status | Commit | StrictAcc (v3-Par / ZeroLeak) | MAE | TIER-1 | Delta vs Champ | Top Hardest (err) | Hypothesis / Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-13 18:30 | `jgt-v1-colab-t4` | `COLAB/V1_BASELINE` | `COMPLETED` | `colab` | **16.83%** / - | - | - | -73.16% | - | Initial offline GPU teacher prototype on Colab T4 establishing the 61-video Pure Freestyle benchmark (Total GT=3106). |
| 2026-12-13 19:45 | `jgt-v2-pinn-colab-t4` | `COLAB/V2_PINN` | `COMPLETED` | `colab` | **86.73%** / - | 6.76 | 91.1% (7/61) | -3.26% | - | Introducing Physics-Informed Neural Network (PINN) cadence prior and zero-init residual scaling on Colab T4 will jump StrictAcc... |
| 2026-12-13 21:15 | `jgt-v3-colab-t4` | `COLAB/V3_STAGE_AB_BLEND` | `COMPLETED` | `colab` | **89.99%** / - | 5.10 | 91.8% (34/61) | CHAMP | 040449_013:0, 040328_280:0 | Adding time-varying 2s local YIN + GPU Sym-SSM prior, savgol_filter derivatives, STFT audio, and RAFT-Small optical flow (Stage... |
| 2026-12-13 23:05 | `jgt-v4-2-kaggle-t4x2` | `A/V4_2_CACHE_EXTRACT` | `FAILED` | `caee1be` | **0.00%** / - | 496.00 | - | -89.99% | - | Migrating to Kaggle GPU T4 x2 with Pure PyTorch CUDA 13 FP16 YOLO11x-Pose will permanently cache 61/61 poses and improve over M... |
| 2026-12-13 23:45 | `jgt-v5a-murni-kaggle-t4x2` | `A/A_MURNI` | `COMPLETED` | `80bba03` | **75.95%** / - | 12.25 | 76.3% (31/61) | -14.04% | 052613_168:66 | Replacing F.softplus with multiplicative residual scaling and running YOLO11x-Pose (GPU-0) + MediaPipe (GPU-1) in 2x T4 paralle... |
| 2026-12-14 00:07 | `jgt-v5b-brutal-kaggle-t4x2` | `B/B_BRUTAL` | `COMPLETED` | `80bba03` | **76.78%** / - | 11.82 | 76.3% (22/61) | -13.21% | 052613_168:66, 054403_520:38 | Adding 3rd architecture (ConvNeXt-1D) on YOLO11x+BP-RAFT and 25 repo hard negatives on MP+BP-RAFT in 2x T4 parallel will improv... |

## Cross-Backbone Matrix (YOLO11x-Pose vs MediaPipe)

| Run ID | Mode | YOLO11x-Pose | MediaPipe | Cross 50/50 | Runtime |
|---|---|---|---|---|---|
| `jgt-v5a-murni-kaggle-t4x2` | `A_MURNI` | 75.32% | 74.83% | **75.95%** | 766s |
| `jgt-v5b-brutal-kaggle-t4x2` | `B_BRUTAL` | 76.78% | 71.80% | **75.98%** | 1210s |

## Recurring Hardest-Video Watchlist

| Video ID | Appearances in Top-6 | Latest GT | Latest Pred | Latest AbsErr |
|---|---|---|---|---|
| `VID_20261122_052613_168` | 3 | 30 | 95.6 | 65.6 |
| `VID_20261123_040449_013` | 1 | 0 | 0 | 0.0 |
| `VID_20261123_040328_280` | 1 | 0 | 0 | 0.0 |
| `VID_20261122_055205_353` | 1 | 0 | 0 | 0.0 |
| `VID_20261122_054519_197` | 1 | 0 | 0 | 0.0 |
| `VID_20261122_054403_520` | 1 | 144 | 105.9 | 38.1 |
| `VID_20261211_115602_230` | 1 | 43 | 75.2 | 32.2 |
| `VID_20261123_041650_213` | 1 | 92 | 62.0 | 30.0 |
| `VID_20261123_040730_979` | 1 | 108 | 135.1 | 27.1 |
| `VID_20261123_041533_326` | 1 | 105 | 78.9 | 26.1 |
