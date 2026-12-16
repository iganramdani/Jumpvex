# exp-064 Fast-Fail 2-Fold Forensic Summary (2026-12-16)

## Verdict & Pooled 2-Fold Metrics (`68` PF videos, `2,725` GT, `42` neg intervals)

- **Git HEAD:** `346e86b` (built on `ade4874` exp-064 patch)
- **Overall Decision:** `NO_GO_INVESTIGATE`
- **Arm A (`exp064a`, `focal_gamma_pos=0.25`):**
  - `UB StrictAcc = 77.9817%` (`VolAcc = 83.0459%`, `NegFP = 74` = `61` 0-jump + `13` mixed `@0.45`)
  - `fp_le_2_best = 25.578% / 2 FP @0.85`
  - `villain_fp = 2` (`112922_562: 1`, `071856_406: 1`, `041057_815: 0` -> Gate F PASS)
  - `val_agg80 = 0.4873 (F0) / 0.5470 (F1)`, `corr_p0_p3 = 0.3003 / 0.2721`, `best_epoch = 45 / 34`
  - Gates: `3/6` (`B, C, F`)
- **Arm B (`exp064b`, `focal_gamma_pos=0.0` Asymmetric Focal):**
  - `UB StrictAcc = 78.7156%` (new 2-fold record, `+1.18%` vs `exp-063b` `77.54%`), `VolAcc = 82.3853%`
  - `NegFP = 55` (`42` 0-jump + `13` mixed `@0.45`)
  - `fp_le_2_best = null` (`@0.85`: `43.52% / 9 FP` = `5` 0-jump + `4` mixed `pause_in_pos`)
  - `villain_fp = 21` (`112922_562: 15`, `071856_406: 0` [crushed from 22], `041057_815: 6`)
  - `val_agg80 = 0.4956 (F0) / 0.5660 (F1)` (mean `0.5308`, missed Gate A by `0.0044` on F0)
  - `corr_p0_p3 = 0.2947 / 0.2703`, `best_epoch = 43 / 49`
  - Gates: `2/6` (`B, C`)

## Root-Cause Code & Counterfactual Audit

1. **`neg_lse` Post-Veto Blinding Bug (`train_v20.py:159-228, 2399-2407`):**
   - `hard_negative_lse_burst_loss` (`neg_lse`) was computed on post-veto `studio_out` while `shuffle_veto` (`train_v20.py:648-658`) is `.detach()`ed during training.
   - Whenever `shuffle_veto` subtracted up to `-3.575` logits on hard-negative frames, `neg_lse` saw a low logit and stopped penalizing `raw_logits`.
   - On OOF, `18/20` 0-jump negatives were already `0 FP @0.45`, and only `2` villains leaked (`112922_562` max `0.8822`, `041057_815` max `0.9053`) at exact burst pockets where `shuffle_prob < 0.35` (`p0_raw_max == p0_post_veto_max`).
   - **Fix (`exp-065b`):** Apply `hard_negative_lse_burst_loss` on **pre-veto `raw_logits`** (`_last_raw_logits`, `ch0..2` only, `dL/dz3 == 0.0`).
2. **`pause_in_pos` Tail Leakage (`4` videos > `0.85` in Arm B vs `0` in Arm A):**
   - `055205_353` (`0.8731`), `052613_168` (`0.8667`), `111219_148` (`0.8605`), `041828_251` (`0.8586`) all had `gate_prob = 0.96-0.97`, `shuffle_prob = 0.04-0.06` (`veto = 0.0`), and `p3 = 0.989-0.998`.
   - `pause_boundary_weight = 0.25` (with `pause_suppress_ch3 = false`) was too weak under `focal_gamma_pos = 0.0`.
   - **Fix (`exp-065`):** Raise `pause_boundary_weight: 0.25 -> 0.85` (safe because `pause_suppress_ch3 = false`) and `neg_lse_weight: 0.75 -> 1.15`.
3. **CPU Counterfactuals (`calibrate_ai08.py` on Arm B `.npz`, Zero Retraining):**
   - `gate_prob` hard gating (`>=0.25/0.40`) removed `0` FPs; logit bias (`scale=0.5..1.5`) yielded max `27.12%` (`FP<=5`) / `NONE` (`FP<=2`); multiplicative `agg * gate^1.0` maxed at `44.66%` (`5 FP @0.80`). Both villains defeated `gate_prob` (`0.88-0.92`).
   - `100%` of FP peaks at `thr >= 0.70` had BOTH `p0 >= thr` and `p3 >= 0.80` (median `p3 = 0.983`).
4. **Fold-0 Dead Positive (`VID_20261128_045635_193.mp4`, `GT=86`):**
   - Died at raw backbone before veto (`p0_raw_max=0.0137`, `shuffle_prob p50=0.9535`, `gate_prob=0.0445`).
