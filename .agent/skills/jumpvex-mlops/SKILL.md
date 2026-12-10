---
name: jumpvex-mlops
description: Zero-Trust MLOps governance for Jumpvex — TRAINING_LOG boot, active_config experiment_id/parent_run_id/hypothesis, immutable AI-08 evaluators, anti metric-gaming, ONNX auxiliary-head connectivity, bilateral kinematic physics, golden-vector export parity.
---

# Jumpvex MLOps Governance

## Scope
`.agent/rules/01-jumpvex-core.md` (Zero-Trust MLOps Lock), `.agent/memory/TRAINING_LOG.md`, `training/configs/active_config.json`, `training/experiments/runs/*.json`, governance around `train_v20.py` / `train-model.yml` without editing locked evaluators.

## Mandatory Boot (READ-BEFORE-WRITE)
1. Read `.agent/memory/TRAINING_LOG.md` (COMPLETED / FAILED / ABORTED history).
2. Read `training/configs/active_config.json` (`experiment_id`, `parent_run_id`, hypers).
3. Never replay FAILED architectural patterns (e.g. disconnecting aux heads from ONNX graph, audio bypass of bilateral ankle symmetry).

## Immutable Evaluation Surface
Forbidden without human `[ALLOW-EVAL-EDIT]` in commit message:
- `training/vm_pipeline/calibrate_ai08.py`
- `training/vm_pipeline/eval_holdout.py`
- `training/vm_pipeline/verify_governance_lock.py`
- `training/dataset/manifest_holdout20.tsv`
- `training/dataset/ground_truth_holdout20.csv`

Fix false positives in the **network objective / features** (`train_v20.py`, sampling, kinematics) — not by inflating post-process thresholds on hold-out.

## Experiment Protocol
1. Increment `experiment_id` (e.g. `exp-015-...`).
2. Set `parent_run_id` to latest GHA Run ID from TRAINING_LOG.
3. Write falsifiable `hypothesis` (>= 25 characters) with expected metric delta.
4. Document `code_diff_summary` accurately.
5. All hypers (`lr`, `epochs`, `oof_epochs`, `hard_neg_mult`, `margin_weight`, `shuffle_veto_scale`, ...) live only in `active_config.json`.

## Mobile Edge Constraints
- Every auxiliary head must contribute to exported `logits` (survive ONNX DCE).
- Jump detection: bilateral ankle phase + vertical CoM acceleration; audio never overrides kinematic symmetry.
- After Live/Studio model changes: real non-zero `golden_vectors_v20.json` + `export_and_verify.py --version v20` (`atol <= 1e-4`).

## Cross-Skill Handoff
- Training code / sampling / OOF -> load `jumpvex-training-pipeline` (narrowest domain skill for code edits).
- Thresholds / StrictAcc / neg FP diagnosis -> `jumpvex-cv-evaluation` (scripts only; do not unlock eval files).
- Export / ONNX / JVX9 -> `jumpvex-model-export-parity`.
- This skill governs **process & locks**; it does not replace domain skills for surgical code changes.

## Promoted Fixes
- [MLOps] Boot sequence: TRAINING_LOG + active_config before any train-bound edit or workflow_dispatch.
- [MLOps] Never weaken hold-out gates or edit locked evaluators to suppress neg FP; fix in train objective + features.
