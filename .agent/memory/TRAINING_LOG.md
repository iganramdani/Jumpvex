# Jumpvex AI Training Ledger (Auto-Generated — Do Not Edit Manually)

> **GOVERNANCE NOTICE FOR `.agent`:** Every training run (`COMPLETED` or `FAILED`) is permanently recorded here from `training/experiments/runs/*.json`. Before modifying `train_v20.py` or `training/configs/active_config.json`, inspect the latest metrics, top offending intervals, and failure modes below.

| UTC Date | Run ID | Status | Commit | Experiment ID | Strict Acc | Vol Acc | Neg FP | Promotion | Top Offenders | Hypothesis / Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-09 18:30 | `48213889428` | `COMPLETED` | `9c05f75` | `exp-013-v20-baseline-unweighted` | **67.14%** | 90.70% | **391** | `no_eligible_candidate` | CLKpw_TnrVw_0jump.mp4:99FP, B9g15IxopP1_0jump.mp4:83FP, DcRI-guKCXn_0jump.mp4:63FP | Baseline v20 run with studio_session_ranges and per-step EMA prior to restoring AI-08 frame negative weights and active shuffle veto. |
| 2026-12-10 20:51 | `48634518848` | `COMPLETED` | `d932815` | `exp-014-v21-physics-margin-negweights` | **33.10%** | 39.55% | **33** | `no_eligible_candidate` | CYZar6Xq9DO_0jump.mp4:12FP, freestyle_micrelease.mp4:11FP, DcRI-guKCXn_0jump.mp4:4FP | Replacing disconnected Evidential DS head with ONNX-connected Shuffle-Suppression Veto + Hard-Negative Margin Loss + 2nd-order vertical a... |
| 2026-12-11 08:50 | `48742250916` | `COMPLETED` | `108d70d` | `exp-015-v21-apocalyptic-clean-math` | **64.27%** | 83.66% | **275** | `no_eligible_candidate` | CLKpw_TnrVw_0jump.mp4:82FP, DcRI-guKCXn_0jump.mp4:35FP, CYZar6Xq9DO_0jump.mp4:30FP | Fixing synthetic hard-negative hn_b poisoning, Soft Dice 0-jump gradient explosion, frame-level negative interval masking, bilateral GT p... |
