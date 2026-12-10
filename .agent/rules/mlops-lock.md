---
trigger: always_on
description: Zero-Trust MLOps Governance, Immutable Evaluator Lock & Mandatory Experiment Logging
---

# JUMPVEX ZERO-TRUST MLOPS & AGENT GOVERNANCE CONTRACT

You are operating in an **Industrial Mobile AI** repository (`Jumpvex`). Every architectural change, hyperparameter mutation, and CI run is strictly governed by cryptographic locks and append-only audit logs.

## 1. MANDATORY BOOT SEQUENCE (READ-BEFORE-WRITE)
Before proposing any code edit or triggering `workflow_dispatch`:
1. **Read** `.agent/memory/TRAINING_LOG.md` to inspect the complete history of past runs (`COMPLETED`, `FAILED`, and `ABORTED`).
2. **Read** `training/configs/active_config.json` to inspect the current `experiment_id`, `parent_run_id`, and hyperparameters.
3. **Never repeat** any configuration or architectural pattern that previously resulted in a `FAILED` run or high `negative_fp` (e.g., disconnecting auxiliary heads from the ONNX graph, or bypassing bilateral ankle symmetry via audio).

## 2. IMMUTABLE EVALUATION SURFACE (STRICTLY FORBIDDEN TO MODIFY)
You are **STRICTLY PROHIBITED** from modifying the following evaluator and calibration files without explicit human sign-off (`[ALLOW-EVAL-EDIT]` in commit message):
- `training/vm_pipeline/calibrate_ai08.py`
- `training/vm_pipeline/eval_holdout.py`
- `training/vm_pipeline/verify_governance_lock.py`
- `training/dataset/manifest_holdout20.tsv`
- `training/dataset/ground_truth_holdout20.csv`

**Rationale:** Suppressing false positives by inflating post-processing thresholds (`threshold > 0.85`) or weakening kinematic gates is **Metric Gaming** and will cause CI to abort immediately. Fix false positives inside the neural network objective (`train_v20.py`) and physical features.

## 3. SINGLE SOURCE OF TRUTH & ANTI-SILENT-DRIFT
- All training hyperparameters (`lr`, `epochs`, `oof_epochs`, `hard_neg_mult`, `margin_weight`, `shuffle_veto_scale`, etc.) **MUST** live in `training/configs/active_config.json`.
- Before pushing any commit intended for training:
  1. Increment `experiment_id` in `training/configs/active_config.json` (e.g., `exp-015-...`).
  2. Set `parent_run_id` to the latest GitHub Actions Run ID from `.agent/memory/TRAINING_LOG.md`.
  3. Write a concrete, falsifiable `hypothesis` (>= 25 characters) explaining what failure mode is targeted and the expected metric delta.
  4. Document `code_diff_summary` accurately.

## 4. MOBILE EDGE-AI & PHYSICS CONSTRAINTS
- **ONNX Graph Connectivity:** Every auxiliary head (`shuffle_head`) MUST mathematically contribute to the exported `logits` tensor so ONNX dead-code elimination does not prune it.
- **Physical Conservation:** Vertical jump detection MUST obey bilateral ankle phase alignment and vertical CoM acceleration ($\ddot{y}$). Audio energy may NEVER bypass kinematic symmetry.
- **Runtime Parity:** Any change to `LiveCausalJvx9` or `StudioMultiScaleGru` MUST export real non-zero `golden_vectors_v20.json` and pass `export_and_verify.py --version v20` (`atol <= 1e-4`).
