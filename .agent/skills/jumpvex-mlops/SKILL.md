---
name: jumpvex-mlops
description: Enforce Jumpvex Zero-Trust MLOps governance across TRAINING_LOG.md, active_config.json, immutable AI-08 evaluators, ONNX head connectivity, per-channel OOF X-Ray diagnostics, and golden-vector parity. Use whenever planning experiments, editing training configs or train_v20.py, diagnosing failed runs, or checking release governance locks.
---
# Jumpvex Zero-Trust MLOps Governance

Prevent silent hyperparameter drift, metric gaming, and repeated architectural failures across every training iteration.

## When to Use

- Before any training code edit, config update, or cloud training dispatch (Kaggle GPU T4 or GitHub Actions).
- Reviewing experiment logs (`TRAINING_LOG.md`, `training/experiments/runs/*.json`, `run_digest.json`, `xray_oof_report.json`) or verifying governance locks.

## Steps

1. **Read Before Write:** Inspect `.agent/STATE.md`, `.agent/memory/TRAINING_LOG.md`, and `training/configs/active_config.json` first so failed patterns (disconnected ONNX heads, audio bypassing bilateral symmetry, `ch19` train/eval mismatch) are never replayed.
2. **Kaggle Flight Recorder Sync + Auto Metric-Diff:** Whenever a completed Kaggle GPU log is received, immediately run `python3 training/vm_pipeline/flight_recorder.py` (with `--digest-out` for compact ~3 KB `run_digest.json` + automatic delta vs `parent_run_id`) to write `training/experiments/runs/<run_id>.json` and rebuild `.agent/memory/TRAINING_LOG.md` before starting the next experiment.
3. **Per-Channel OOF X-Ray (`xray_oof.py`):** Inspect `xray_oof.py` output (run automatically in Kaggle Cell 6) on Top Error Videos and Top Offending Negatives to separate `p3_suppressed`, `p12_starved_p0_ok`, `low_peak_prob`, and kinematic-gate issues before designing the next experiment.
4. **Single Source of Truth Config:** Store all hyperparameters in `training/configs/active_config.json` (and optional Slot B duel config), incrementing `experiment_id`, updating `parent_run_id`, and writing a falsifiable `hypothesis` (>= 25 chars) and accurate `code_diff_summary`.
5. **Respect Immutable Evaluators:** Never edit `calibrate_ai08.py`, `eval_holdout.py`, `verify_governance_lock.py`, `manifest_holdout20.tsv`, or `ground_truth_holdout20.csv` without explicit user approval and `[ALLOW-EVAL-EDIT]` in the commit message.
6. **Fix False Positives at the Source:** Suppress false positives via training objectives, sampling, and kinematic features (`train_v20.py`), never by inflating thresholds on hold-out.
7. **Verify Locks:** Run `python3 training/vm_pipeline/verify_governance_lock.py --base origin/main` before committing.

## Gotchas

- **ONNX dead-code elimination (DCE):** Any auxiliary head not mathematically connected to exported `logits` in `eval()` is silently stripped on export.
- **Auxiliary loss hijacking checkpoints:** Never let noisy auxiliary BCE (such as raw `val_shuf`) dominate checkpoint selection; use `checkpoint_selection_score(val_mean, agg80, val_neg_max, neg_fp50)` past `min_checkpoint_epoch`.
- **Channel 3 (`active_session`) collapse:** Keep `hard_negative_margin_loss` on `channels=3` (`ch 0..2` only); penalizing `ch 3` with large `margin_weight` collapses `p3 -> 0` on unseen athletes and multiplies `agg` by `0.30-0.35`.
- **Shuffle veto & Dice floor:** Pool 1s local temporal context (`avg_pool1d` 31-frame) before `shuffle_head`, apply `1.0x` veto on `ch 0` + `0.6x` secondary veto on `ch 1..2` (leaving `ch 3` clean), and gate `count_calibration_loss` to strong peak targets (`target_max >= 0.8`) so `0.5` soft targets on standard `ch 1/2` do not create a `0.50` Dice loss floor.

## Promoted Fixes
- [MLOps] Boot sequence: read TRAINING_LOG.md and active_config.json before any train-bound edit or cloud dispatch.
- [MLOps] Never weaken hold-out gates or edit locked evaluators to suppress neg FP; fix in train objective and features.
- [MLOps] Embed `channel_mask` buffer in ONNX when `p_ch19_drop >= 1.0` and use local 31-frame temporal SE pooling (`avg_pool1d`) for train-vs-session parity.
- [MLOps] Always inspect `xray_oof.py` per-channel diagnostics (`p0`, `p12`, `p3`) and `flight_recorder.py` Auto Metric-Diff before tuning hyperparameters.
