# exp-067 Fold-0 Fast-Fail Forensic Summary (2026-12-17)

## Stage 1: Verdict & Bit-Exact Fold-0 Replay (`34` PF videos, `1,547` GT, `0` Hold-Out 26 overlap)

- **Git HEAD:** `508d07a` (Colab T4 Fold-0 Fast-Fail Screening on `Core=170 + Extra=3,618`, runtime `16.57 min`, `Tesla T4`, `torch=2.14.1+cu130`)
- **Overall Decision:** `NO_GO_INVESTIGATE` (`3-Class Leakage Gate`: PASS, `0` Hold-Out 26 overlap)
- **Verdict Telemetry Key Bugs Found & Fixed in `a5aa95f`:** `colab_cli_exp067_fastfail.py` read `best_val_diag` instead of `val_diag` (reporting `fold_corr_p0_p3=0.0`) and `offenders`/`fp` instead of `offending_intervals`/`false_peaks` (reporting `villain_fp=0`). Corrected metrics below come from bit-exact replay of `oof_fold_0.npz` and `fold_0_summary.json`.
- **Arm A (`exp067a`, `v22_moderntcn` Pure ModernTCN + `clean4` loss):**
  - `best_agg80=0.3730`, `val_corr_p0_p3=+0.3628`, `val_p3_at_peak_p50=0.9931`, `val_p3_notch_delta=0.0645`, `selected_best_epoch=42`, `min_val_epoch=52`, `val_drift_pct=0.87%`, `best_neg_max=0.9388`, `best_neg_fp50=0.00322`.
  - `@0.45`: `StrictAcc=61.47%` / `VolAcc=63.41%` (`981/1,547`), `NegFP=20` (`15` Vid0 + `5` Pause), `DeadPos=0`.
  - `@0.75`: `StrictAcc=46.61%` / `VolAcc=47.38%`, `NegFP=9` (`6` Vid0 + `3` Pause), `raw_p0` counterfactual `47.12%` (`+0.51%`).
  - `@0.80`: `StrictAcc=41.89%` / `VolAcc=42.53%`, `NegFP=8`, `DeadPos=1`.
  - Top Villains `@0.45`: `CLKpw_TnrVw_0jump.mp4` (`9` FP, `max_agg=0.9359`), `VID_20261128_112922_562.mp4` (`5` FP, `max_agg=0.8878`), `VID_20261128_050035_626.mp4` (`1` FP).
  - Worst Positives `@0.45`: `VID_20261128_045635_193.mp4` (`GT=86`, `2@-84`), `VID_20261123_040328_280.mp4` (`GT=92`, `23@-69`).
  - Corrected 6-Gate: **3/6 PASS (`B, C, F`)**.
- **Arm B (`exp067b`, `v22_moderntcn_gru` ModernTCN + Bi-GRU + `clean4` loss):**
  - `best_agg80=0.3608`, `val_corr_p0_p3=+0.3413`, `val_p3_at_peak_p50=0.9954`, `val_p3_notch_delta=0.0489`, `selected_best_epoch=33`, `min_val_epoch=51`, `val_drift_pct=1.18%`, `best_neg_max=0.9372`, `best_neg_fp50=0.00413`.
  - `@0.45`: `StrictAcc=63.67%` / `VolAcc=67.03%` (`1,037/1,547`), `NegFP=29` (`26` Vid0 + `3` Pause), `DeadPos=0`.
  - `@0.75`: `StrictAcc=47.06%` / `VolAcc=48.09%`, `NegFP=11` (`8` Vid0 + `3` Pause), `DeadPos=1`.
  - `@0.80`: `StrictAcc=41.18%` / `VolAcc=42.08%`, `NegFP=9`, `DeadPos=1`.
  - Top Villains `@0.45`: `VID_20261128_112922_562.mp4` (`14` FP), `CLKpw_TnrVw_0jump.mp4` (`10` FP), `VID_20261128_112005_510.mp4` (`2` FP).
  - Bi-GRU lifted `VID_20261123_040328_280.mp4` from `23 -> 45` (`+22` jumps) and overall VolAcc by `+3.62%` (`63.41% -> 67.03%`).
  - Corrected 6-Gate: **2/6 PASS (`B, C`)**.

## Stage 2: Autograd & Literature Root-Cause Proof

1. **L3 `clip_topk_hard_negative_bce_loss` Gradient Monopolization (`89.3%` of total grad norm):**
   - With `clean4_hn_weight=1.25` and no logit margin floor, `L3` produced `||g||=0.01680` (`89.3%` of total gradient norm, `17x` Focal BCE `0.00099` and `20x` Tversky `0.00084`), hammering already-quiet negative frames and globally depressing positive peak logits (`best_agg80=0.36-0.37`).
2. **L2 MS-TCN `truncated_mse_smoothing_loss` Flattened 1-3 Frame Jump Impulses:**
   - Designed for long contiguous action segments (Farha & Gall, CVPR 2019), `w=0.15, tau=4.0` produced `dL/dz0=+0.000012` at offset `+/-1` (pulling peak shoulders DOWN) and `-0.000022` at offset `+/-3` (pulling valleys UP), smearing sharp 30 Hz jump impulses.
3. **Excessive `head_dropout=0.30` + Under-Trained `oof_epochs=55` (`min_val_epoch=51-52`):**
   - ModernTCN (Luo & Wang, ICLR 2024) defaults to `head_dropout=0.05` (6x lower than `0.30`), and both arms were still dropping validation loss at epoch 51-52 when capped at `ckpt_max_epoch=50`.
4. **Silent `clean4` Guardrail No-Op & Yeung et al. Tversky Sign Verification:**
   - Verified `train_v20.py:1112` implements Yeung et al. Tversky (`delta*fn + (1-delta)*fp`), so `delta > 0.5` already boosts recall (`0.60 -> 0.65` in `exp-068`, avoiding a catastrophic flip to `0.40`).
   - Verified `clean4` branch previously bypassed `shuffle_loss` and `pause_boundary_suppression_loss`; wired live and unit-tested in `a5aa95f` for `exp-068b`.

## Stage 3: Actionable Pivot (`exp-068a/b`, Commit `a5aa95f`)

- **Arm A (`exp-068a` Control):** `v22_moderntcn_gru`, `clean4_smooth_weight=0.0`, `clean4_hn_weight=0.12`, `clean4_hn_margin=-3.2`, `pos_weight=4.2`, `clean4_tversky_delta=0.65`, `clean4_count_weight=0.20`, `extra_neg_ratio=0.45`, `hard_neg_mult=2.2`, `lr=0.0012`, `wd=0.015`, `head_dropout=0.15`, `oof_epochs=65`, `ckpt_max_epoch=60`, `jgt_distill_weight=0.02`.
- **Arm B (`exp-068b` Guardrails):** Identical + `shuffle_veto=5.5@0.35`, `shuffle_loss_weight=0.35`, `pause_boundary_weight=0.25`, `pause_suppress_ch3=false`.
- **Falsifiable Fold-0 Targets:** `best_agg80 >= 0.52`, `StrictAcc@0.45 >= 76.0%`, `045635_193 >= 40` jumps, Arm B combined villain FP (`112922_562 + CLKpw_TnrVw`) at `thr=0.75 <= 2`.
