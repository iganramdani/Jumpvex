---
name: jumpvex-training-pipeline
description: Guide Jumpvex v20/v21 training pipeline engineering in train_v20.py, train_v18.py, mine_negatives.py, and cloud notebooks (Kaggle GPU T4 and GitHub Actions). Use whenever modifying loss functions, windowing, hard-negative sampling, OOF loops, EMA/checkpointing, or cloud training workflows.
---
# Jumpvex Training Pipeline

Maintain clean, leak-free, GPU-ready v20/v21 training loops across 5-fold grouped OOF and 100% final refit runs.

## When to Use

- Editing `training/vm_pipeline/train_v20.py`, `train_v18.py`, `mine_negatives.py`, or `Jumpvex_v20_Kaggle_GPU_Retrain.ipynb` / `train-model.yml`.
- Debugging OOF convergence, collapse, hard-negative oversampling, focal/margin/count losses, or CUDA device mismatches.

## Steps

1. **Enforce Data Integrity:** Load `features_v18.jvxbin` with reviewed zero-jump overrides and negative intervals (`intervals.csv`); reject hold-out leaks and duplicate records.
2. **Preserve Windowing and Sampling:** Keep `make_windows` frame-level `neg_frames` masks aligned through `apply_biomechanical_augment` (nearest-neighbor temporal stretch, zero-padded tails) and oversample hard negatives via `epoch_window_indices` without dropping normal windows.
3. **Align Losses with Decoder Scoring:** Keep `pos_weight`, `focal_gamma`, `count_calibration_loss` (positive windows only), and `hard_negative_margin_loss` (`channels=3`, `ch 0..2` only so `ch 3` `active_session` never collapses) wired from `active_config.json`.
4. **Guard Training Stability:** Preserve gradient clipping, cosine warmup schedule, per-batch EMA (`0.995`), `min_checkpoint_epoch` guard, and epoch-20 collapse fail-fast checks.
5. **Respect Cloud Boundaries:** Run only `--epochs 1` smoke tests or unit tests locally; run full OOF + refit on Kaggle GPU T4 (via Termux stdlib REST API or notebook) or GitHub Actions.

## Gotchas

- **CUDA device mismatch in augmentation:** Always align `fw` and `hn_mask` to `x.device` before masking or temporal stretching.
- **Channel 3 recall ceiling:** `eval_holdout.aggregate_jump_scores` multiplies `p0 * (0.35 + 0.65 * p3)`; log composite `val_agg80` and `val_neg_max` so channel 3 never silently caps recall.
