---
name: jumpvex-mlops
description: Enforce Jumpvex Zero-Trust MLOps governance across TRAINING_LOG.md, active_config.json, immutable AI-08 evaluators, ONNX head connectivity, and golden-vector parity. Use whenever planning experiments, editing training configs or train_v20.py, diagnosing failed runs, or checking release governance locks.
---
# Jumpvex Zero-Trust MLOps Governance

Prevent silent hyperparameter drift, metric gaming, and repeated architectural failures across every training iteration.

## When to Use

- Before any training code edit, config update, or cloud training dispatch (Kaggle GPU T4 or GitHub Actions).
- Reviewing experiment logs (`TRAINING_LOG.md`, `training/experiments/runs/*.json`) or verifying governance locks.

## Steps

1. **Read Before Write:** Inspect `.agent/STATE.md`, `.agent/memory/TRAINING_LOG.md`, and `training/configs/active_config.json` first so failed patterns (disconnected ONNX heads, audio bypassing bilateral symmetry) are never replayed.
2. **Kaggle Flight Recorder Sync:** Whenever a completed Kaggle GPU log is received, immediately run `python3 training/vm_pipeline/flight_recorder.py` to write `training/experiments/runs/<run_id>.json` and rebuild `.agent/memory/TRAINING_LOG.md` before starting the next experiment.
3. **Single Source of Truth Config:** Store all hyperparameters in `training/configs/active_config.json`, incrementing `experiment_id`, updating `parent_run_id`, and writing a falsifiable `hypothesis` (>= 25 chars) and accurate `code_diff_summary`.
4. **Respect Immutable Evaluators:** Never edit `calibrate_ai08.py`, `eval_holdout.py`, `verify_governance_lock.py`, `manifest_holdout20.tsv`, or `ground_truth_holdout20.csv` without explicit user approval and `[ALLOW-EVAL-EDIT]` in the commit message.
5. **Fix False Positives at the Source:** Suppress false positives via training objectives, sampling, and kinematic features (`train_v20.py`), never by inflating thresholds on hold-out.
6. **Verify Locks:** Run `python3 training/vm_pipeline/verify_governance_lock.py --base origin/main` before committing.

## Gotchas

- **ONNX dead-code elimination (DCE):** Any auxiliary head not mathematically connected to exported `logits` in `eval()` is silently stripped on export.
- **Auxiliary loss hijacking checkpoints:** Never let noisy auxiliary BCE (such as raw `val_shuf`) dominate `best_val` checkpoint selection.

## Promoted Fixes
- [MLOps] Boot sequence: read TRAINING_LOG.md and active_config.json before any train-bound edit or cloud dispatch.
- [MLOps] Never weaken hold-out gates or edit locked evaluators to suppress neg FP; fix in train objective and features.
