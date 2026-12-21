---
name: jumpvex-mlops
description: Enforce Jumpvex Zero-Trust MLOps governance across TRAINING_LOG.md, active_config.json, immutable AI-08 evaluators, Teacher-Student 30 Hz distillation, ONNX/JVX9 parity, per-channel OOF X-Ray diagnostics, and v9.0.0 release gates.
---
# Jumpvex Zero-Trust MLOps Governance

Prevent silent hyperparameter drift, metric gaming, and repeated architectural failures across every Mobile AI training iteration targeting **Public Release `v9.0.0` (`versionCode = 52`, `JVX9` 24-ch + Fused 5-fold Studio ONNX)**.

## Steps

1. **Read Before Write & Full-Skill Audit:** Inspect `.agent/STATE.md`, `.agent/memory/TRAINING_LOG.md`, `.agent/memory/AI_LESSONS_LEARNED.md`, and `training/configs/active_config.json` before edits. Delegate every completed Kaggle/GHA training log audit to a dedicated Full-Skill Subagent before tuning hyperparameters.
2. **Flight Recorder Sync & OOF X-Ray:** Immediately sync completed Kaggle logs via `training/vm_pipeline/flight_recorder.py` (`--digest-out` + Auto Metric-Diff) and inspect `xray_oof.py` per-channel diagnostics (`p0`, `p12`, `p3`). Keep Global AI runs strictly isolated in `training/global_ai/runs/`.
3. **Preserve Proven Winners & Avoid Dead Ends:**
   - Keep: `exclude_ijrc: true`, `gate_bias_scale: 0.0`, shift-invariant z-space `wrist_at_hip`, `soup_top_k=1`, `ckpt_min_epoch=11`, `refit=40`, Lens #21 `opt_rope_leg_diff` (`avg31(z_ch19 - z_ch18)`), `shuffle_veto=5.5@0.35`, `hard_negative_margin_loss` on `channels=3` (`ch 0..2`), Fused 5-fold `studio_ensemble_v20.onnx`, and Stage 4 30 Hz distillation from `JGT-v12`.
   - Retired (never replay): sub-foot Radon `ch19` backfill, 4 audio lenses, `v21_glu`, `soup_top_k=3`, `gate_bias_scale > 0`, raw-zero `p_ch19_drop > 0`, removing Lens #21, softening `shuffle_veto`.
4. **Immutable Evaluators & `v9.0.0` Release Gates:** Never edit `calibrate_ai08.py`, `eval_holdout.py`, `verify_governance_lock.py`, `manifest_holdout20.tsv`, or `ground_truth_holdout20.csv` without `[ALLOW-EVAL-EDIT]`. Current tagged `v8.3.2` (`versionCode = 51`) ships `JVX8` 20-ch; promoting `JVX9` 24-ch (`2586920bb8dbc29e`) to `v9.0.0` requires OOF `StrictAcc >= 80.0%` (`NegFP <= 20`, `thresh <= 0.80`), 26-video Hold-Out `StrictAcc >= 85.0%` (`TotalNegFP <= 12`, `MaxSingleNegFP <= 5`), and Helio G85 Live `<= 0.80x`.
5. **Verify Locks:** Run `python3 training/vm_pipeline/verify_governance_lock.py --base origin/main`, `eval_holdout.py --check-only`, and `verify_schema_parity.py` before committing.
