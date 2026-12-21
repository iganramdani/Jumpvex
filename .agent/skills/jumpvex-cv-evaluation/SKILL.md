---
name: jumpvex-cv-evaluation
description: Enforce Jumpvex source-disjoint grouped 5-fold CV calibration, hold-out release gates, and AI-08 negative-interval diagnostics across calibrate_ai08.py, eval_holdout.py, and diagnose_ai08_negatives.py. Use whenever interpreting OOF summaries, tuning calibration diagnostics, or checking the 26-video hold-out gate.
---
# Jumpvex Grouped CV and Hold-Out Evaluation

Guarantee leak-free generalization measurement and strict anti-ghost-jump enforcement before any model ships to Android.

## When to Use

- Analyzing `ai08_grouped_cv_summary_v20.json`, OOF fold metrics, top error videos, or offending negative intervals.
- Running `eval_holdout.py --check-only` or verifying release-gate eligibility.

## Steps

1. **Use Source-Disjoint Grouped 5-Fold CV:** Calibrate thresholds and physical gates strictly on grouped folds from `verified_groups.csv` (never synthetic index-modulo splits); treat empty folds as hard errors.
2. **Keep Hold-Out Untouched:** Never tune hyperparameters, thresholds, or gates on the reserved 26-video hold-out set (`manifest_holdout20.tsv`).
3. **Enforce Calibrated Release Gate Criteria:** OOF Promotion (`calibrate_ai08.py`) requires `StrictAcc >= 80.0%`, `negative_fp <= 20`, and `threshold <= 0.80`; 26-video Hold-Out Release (`eval_holdout.py`) requires `StrictAcc >= 85.0%`, `total_negative_fp <= 12`, and `max_negative_fp <= 5`.
4. **Diagnose Negatives Coherently:** Keep `diagnose_ai08_negatives.py` aligned with `aggregate_jump_scores` and `studio_session_ranges` so mined false peaks reflect real inference behavior.

## Gotchas

- **Do not edit locked evaluators:** Fix calibration failures in `train_v20.py` or dataset labels, not by modifying `calibrate_ai08.py` or `eval_holdout.py`.
- **Unconstrained vs zero-FP gap:** Always inspect both `unconstrained_best` and `best_strict_by_fp_budget` (0, 1, 3, 5, 10, 15, 20 FP) to separate recall ceilings from false-positive overlap.
