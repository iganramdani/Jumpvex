---
name: jumpvex-cv-evaluation
description: Jumpvex grouped CV, hold-out evaluation gates, and AI-08 calibration rules (calibrate_ai08.py, eval_holdout.py, StrictAcc, VolAcc, neg FP).
---

# Jumpvex CV & Evaluation

## Scope
`training/vm_pipeline/calibrate_ai08.py`, `ai08_calibration.py`, `eval_holdout.py`, `diagnose_ai08_negatives.py`.

## Evaluation & Calibration Rules
1. **Source-Disjoint Grouped 5-Fold CV:** All threshold, gate, and decoder calibration MUST run strictly on source-disjoint grouped 5-fold CV over training data. Empty folds are hard errors.
2. **No Hold-Out Tuning:** NEVER tune hyperparameters, thresholds, or gates on the reserved hold-out set.
3. **Hold-Out Release Gate:** Target `StrictAcc >= 94%`, `VolAcc` within spec, and `0` negative-clip false positives (`neg FP == 0`).
4. **AI-08 Negative Diagnosis:** Peak mining inside reviewed negative intervals must stay coherent with score aggregation and session splits (`diagnose_ai08_negatives.py`).
