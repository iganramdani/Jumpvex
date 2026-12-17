# exp-068 Fold-0 Fast-Fail Forensic Summary (2026-12-17)

## Stage 1: Verdict & Bit-Exact Fold-0 Replay (`34` PF videos, `1,547` GT, `0` Hold-Out 26 overlap)

- **Git HEAD:** `a5aa95f` (Colab T4 Fold-0 Fast-Fail Screening on `Core=170 + Extra=3,618`, `Tesla T4`, `torch=2.14.1+cu130`)
- **Overall Decision:** `NO_GO_INVESTIGATE` (`3-Class Leakage Gate`: PASS, `0` Hold-Out 26 overlap, `0` IJRC overlap, `0` group overlap)
- **Arm A (`exp068a`, `v22_moderntcn_gru` + Rebalanced `clean4` Control, `shuffle_veto=0.0`, `pause_boundary=0.0`):**
  - `best_agg80=0.5866` (`+0.2258 / +62.6%` vs `exp067b` `0.3608`), `val_corr_p0_p3=+0.2655`, `val_p3_at_peak_p50=0.9934`, `selected_best_epoch=41`, `min_val_epoch=9`, `val_drift_pct=3.39%`, `best_neg_max=0.9693`, `best_neg_fp50=0.00859`.
  - `@0.45`: **`StrictAcc=77.05%` / `VolAcc=79.90%`** (`+13.38 pp` vs `exp067b` `63.67%`), `NegFP=26` (`21` Vid0 + `5` Pause), `DeadPos=1`.
  - `@0.75`: `StrictAcc=66.00%` / `VolAcc=67.68%`, `NegFP=18` (`13` Vid0 + `5` Pause).
  - `@0.85`: `StrictAcc=58.63%` / `VolAcc=60.05%`, `NegFP=16` (`11` Vid0 + `5` Pause).
  - `FP<=5 @ thr<=0.85`: `30.90%` (`5` FP `@0.85`, `kin=0.05, w=0.02`); `FP<=2 @ thr<=0.85`: `None`.
  - Gates: **3/6 PASS (`A, B, C`)**. FR v2 Alert: `1 CRITICAL DEAD_POSITIVE_COLLAPSE` (`VID_20261128_045635_193.mp4`, `GT=86`, `pred=0`).
- **Arm B (`exp068b`, `+ shuffle_veto=5.5@0.35`, `shuffle_loss_weight=0.35`, `pause_boundary_weight=0.25`, `pause_suppress_ch3=false`):**
  - `best_agg80=0.5890`, `val_corr_p0_p3=+0.2697`, `val_p3_at_peak_p50=0.9951`, `selected_best_epoch=49`, `min_val_epoch=15`, `val_drift_pct=8.38%`, `best_neg_max=0.9736`, `best_neg_fp50=0.00763`.
  - `@0.45`: `StrictAcc=74.92%` / `VolAcc=77.12%`, `NegFP=20` (`15` Vid0 + `5` Pause), `DeadPos=1`.
  - `@0.75`: `StrictAcc=64.51%` / `VolAcc=65.68%`, `NegFP=14` (`9` Vid0 + `5` Pause).
  - `@0.85`: `StrictAcc=57.08%` / `VolAcc=58.24%`, `NegFP=13` (`9` Vid0 + `4` Pause).
  - `FP<=5 @ thr<=0.85`: **`44.99%`** (`5` FP `@0.85`, `kin=0.05, w=0.02`, `+14.09 pp` vs Arm A); `FP<=2 @ thr<=0.85`: `None`.
  - Gates: **3/6 PASS (`A, B, C`)**. FR v2 Alert: `1 CRITICAL DEAD_POSITIVE_COLLAPSE` (`VID_20261128_045635_193.mp4`).

## Stage 2: Per-Video & Counterfactual Proof

1. **`CLKpw_TnrVw_0jump.mp4` Solved:** Dropped from `10` FP (`exp067b`) to `2` (`exp068a`) / `1` (`exp068b`) at `thr=0.45`, and **`0` FP at `thr >= 0.75`** on both arms.
2. **Single Remaining 0-Jump Villain at `thr >= 0.75` (`VID_20261128_112922_562.mp4`):** Accounts for `100%` of 0-jump FPs at `thr >= 0.75` (`13/13` in `exp068a`, `p0 p50=0.9379`; `9/9` in `exp068b`, `p0 p50=0.9183`). Dropping `clean4_hn_weight` `1.25 -> 0.12` left too little top-k hard-negative ceiling pressure.
3. **5 `Pause-in-Pos` Leaks Overpowered `pause_boundary_weight=0.25`:** `111157_360`, `111219_148`, `040730_979`, `041635_192`, `041828_251` all peaked at `p0=0.92..0.98` (`0` FP reduction at `0.45..0.80` in `exp068b`).
4. **Collateral Damage from `shuffle_veto=5.5@0.35`:** Cut `112922_562` by `-25%..-31%` and lifted `FP<=5` to `44.99%`, but cut positive `VID_20261211_120030_402.mp4` by `-50%` (`20 -> 10`) and `040730_979` (`93 -> 85`).
5. **Single OOD Collapse (`VID_20261128_045635_193.mp4`, `GT=86`, `-5.56 pp`):** Collapsed to `0` (`ch13=0.599`, `ch19=0.512`, `ch22=0.702`), same as `v20` `exp064b`. Without this single OOD clip, `exp068a` already operates near `~80%+` StrictAcc.

## Stage 3: Next-Step Pivot (`exp-069a/b`, Single-Root Drive Folder `MyDrive/Jumpvex/experiments/exp069/`)

- **Arm A (`exp-069a`, Hard-Neg Ceiling + Pause Suppression, Zero Collateral Veto):** Branch from `exp068a` (`shuffle_veto=0.0`), raise `clean4_hn_weight: 0.12 -> 0.28` (`margin: -3.2 -> -2.5`), enable `pause_boundary_weight=0.45` (`pause_suppress_ch3=false`, `_jgt_ramp`-gated), and raise `ckpt_neg_max_weight: 1.5 -> 2.0`.
- **Arm B (`exp-069b`, Top-5% Sniper Hard-Neg + Higher Hard-Neg Coverage, Zero Collateral Veto):** `clean4_hn_weight=0.40`, `clean4_hn_topk_frac=0.05`, `clean4_hn_margin=-2.8`, `extra_neg_ratio=0.55` (`<= 0.60`), `pause_boundary_weight=0.60` (`pause_suppress_ch3=false`).
