---
name: jumpvex-training-pipeline
description: Jumpvex VM training pipeline (train_v20.py, train_v18.py, hard-neg balancing, pos_weight, overfit-1-batch, OOF, train-model.yml, Colab boundary).
---

# Jumpvex Training Pipeline

## Scope
`training/vm_pipeline/train_v20.py`, `train_v18.py`, `mine_negatives.py`, `features_*.jvxbin`, `AI-0*`, `.github/workflows/train-model.yml`.

## Pipeline Order
1. **Data & Manifests:** Load `features_*.jvxbin` + `training/dataset/` manifests/intervals. Enforce no hold-out leakage and no duplicate records.
2. **Windowing & Mismatch:** `make_windows` builds windows with `hard_neg` flags (non-positive windows from zero-GT clips or reviewed negative spans). Forbidden centers zero event targets.
3. **Sampling & Imbalance:** Use class-balanced sampling + `hard_neg_mult` (`1.0x`+ oversampling) via `epoch_window_indices` without dropping normal windows. Keep `pos_weight`, focal BCE (`focal_gamma`), and `count_loss_weight` wired through CLI & `train-model.yml`.
4. **Sanity & Stability:** Run `overfit-1-batch` before full runs. Keep padding masks, biomechanical augmentations, EMA, LR schedule, grad clipping, and early-epoch collapse fail-fast checks.
5. **OOF & Refit:** Apply identical mismatch/data rules to OOF grouped CV and refit modes.
6. **Colab / Cloud Boundary:** Heavy training runs on GHA (`train-model.yml`) or Colab; never run long multi-epoch GPU training locally on devbox.
