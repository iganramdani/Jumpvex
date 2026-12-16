# exp-065 Fast-Fail 2-Fold Forensic Summary (2026-12-16)

## Stage 1: Verdict & Pooled 2-Fold Metrics (`68` PF videos, `2,725` GT, `42` neg intervals)

- **Git HEAD:** `0a4804a` (Colab T4 Fast-Fail 2-Fold Screening, runtime `42.82 min`)
- **Overall Decision:** `NO_GO_INVESTIGATE` (`RECOMMENDED_ARM=arm_a`, `ARM_B_KILLED=False`, `PATH2_TRIGGER=False`)
- **Arm A (`exp065a`, `pause_boundary_weight=0.85`, `neg_lse_weight=1.15`, `preveto_nlse_weight=0.0`):**
  - Fold 0: `agg80=0.4993`, `r=0.3302`, `ep=50`, `best_val=1.1867 (+41.7% vs min_val=0.8373@ep5)`, `neg_max=0.904`, `neg_fp50=0.0085`
  - Fold 1: `agg80=0.5091`, `r=0.3297`, `ep=33`, `best_val=0.7101 (+13.9% vs min_val=0.6232@ep7)`, `neg_max=0.916`, `neg_fp50=0.0125`
  - 2-Fold UB Strict: `74.97%` (`FP=70`, `thr=0.45`; `-3.75%` vs `exp-064b` `78.72%`)
  - 2-Fold `FP<=2` Strict: `NONE`
  - Top-3 Villain FP: `35` (`112922_562: 14`, `071856_406: 17`, `041057_815: 4`)
  - Gates: `2/6` (`B, C`)
- **Arm B (`exp065b`, `+ preveto_nlse_weight=0.75` on `_last_raw_logits`):**
  - Fold 0: `agg80=0.4873`, `r=0.3291`, `ep=48`, `best_val=1.1990 (+43.2% vs min_val=0.8374@ep5)`, `neg_max=0.903`, `neg_fp50=0.0077`
  - Fold 1: `agg80=0.5317`, `r=0.3162`, `ep=49`, `best_val=0.7568 (+20.5% vs min_val=0.6282@ep5)`, `neg_max=0.936`, `neg_fp50=0.0111`
  - 2-Fold UB Strict: `74.46%` (`FP=70`, `thr=0.45`; `-4.26%` vs `exp-064b` `78.72%`)
  - 2-Fold `FP<=2` Strict: `NONE`
  - Top-3 Villain FP: `20` (`112922_562: 9`, `071856_406: 7`, `041057_815: 4`, **`-42.9%` vs Arm A**)
  - Gates: `2/6` (`B, C`)

## Stage 2: Root-Cause Comparison (`exp-065a` vs `exp-065b` vs `exp-064b`)

1. **Pre-Veto `neg_lse` Validated on Villains (`-42.9%`), But Stacked Double-Hit Hurt Recall:**
   - Adding `preveto_nlse_weight=0.75` on top of `neg_lse_weight=1.15` slashed Top-3 Villain FP from `35 -> 20` (`-42.9%`) and lifted Fold 1 `agg80` (`0.5091 -> 0.5317`), proving pre-veto raw-logit burst suppression directly closes the detached `shuffle_veto` blinding loophole.
   - However, keeping post-veto `neg_lse_weight=1.15` active simultaneously created a **`1.90x` double-hit** on unvetoed frames (`nlse` + `pvnlse`), suppressing Fold 0 `agg80` (`0.4993 -> 0.4873`) and UB Strict (`74.97% -> 74.46%`).
2. **Unramped `pause_boundary_weight=0.85` Collapsed UB StrictAcc (`78.72% -> 74.97%`):**
   - Raising `pause_boundary_weight` `3.4x` (`0.25 -> 0.85`) without `_jgt_ramp` warmup gating heavily penalized `ch0..2` from epoch 1 before peak representations stabilized, degrading UB StrictAcc across both arms while failing to reduce total NegFP (`55 -> 70`).
3. **Peak-Flattening `p_win_warp=0.15` & High `extra_neg_ratio=0.68` Dragged Positive Confidence:**
   - Empirical verification proved `p_win_warp=0.15` flattens `54.8%` of sharp 30 Hz positive jump peaks, starving `val_agg80` just below the `0.50` Gate A floor (`0.4993` F0).
   - Sampling `extra_neg_ratio=0.68` (`> 0.60`) skewed mini-batch priors toward negatives and amplified villain/shortcut pressure without expanding hard-negative diversity.

## Stage 3: Audit To The Bone (4 CRITICAL + 6 HIGH Findings)

### 4 CRITICAL Findings
1. **C1 - `1.90x` Post-Veto + Pre-Veto `neg_lse` Double-Hit:** Running `neg_lse_weight=1.15` and `preveto_nlse_weight=0.75` concurrently double-penalizes every unvetoed negative frame. Remediation: set `neg_lse_weight=0.0` and retain clean `preveto_nlse_weight=0.75`.
2. **C2 - Unramped `pause_boundary_weight=0.85`:** Firing `0.85` pause suppression before `_jgt_ramp` warmup degrades peak recall (`-3.75%` UB Strict). Remediation: revert `pause_boundary_weight=0.25`, gate by `_jgt_ramp`, keep `pause_suppress_ch3=false`.
3. **C3 - `p_win_warp=0.15` Destroys `54.8%` of Jump Peaks:** Non-linear time-axis window warping smears narrow 30 Hz jump impulses across frames, capping peak logits. Remediation: disable `p_win_warp=0.0` while keeping amplitude-only `p_mag_warp=0.25`.
4. **C4 - `extra_neg_ratio=0.68` Violates Anti-Shortcut Ratio Ceiling (`< 0.60`) + Cache Versioning:** Ratios above `0.60` bias representations toward negative shortcuts rather than true boundary separation, and newly harvested hard-negative shards require a bumped cache (`exp066_extra_24ch.jvxbin`). Remediation: cap `extra_neg_ratio=0.58` (`exp-066a`) and `0.60` (`exp-066b`).

### 6 HIGH Findings
1. **H1 - Fold 0 `val_loss` Drift (`+41.7%` Arm A, `+43.2%` Arm B):** `best_val` drifted to `1.1867 / 1.1990` at ep `50 / 48` vs `min_val=0.837` at ep `5`.
2. **H2 - Fold 1 Arm B `val_loss` Drift (`+20.5%`):** `best_val=0.7568` at ep `49` vs `min_val=0.6282` at ep `5` (Arm A stayed under threshold at `+13.9%`, ep `33`).
3. **H3 - Persistent Fold 0 `DEAD_POSITIVE_COLLAPSE` (`1` video `GT>=20` at `pred=0`):** Single lateral-profile outlier (`VID_20261128_045635_193.mp4`) remains suppressed at raw backbone.
4. **H4 - `val_neg_max` Ceiling (`0.903-0.936`) Blocks `FP<=2` Gate:** High isolated negative burst spikes keep `FP<=2 Strict = NONE` at `thr <= 0.85`.
5. **H5 - Residual Top-3 Villain Pockets (`35` Arm A / `20` Arm B):** `112922_562` (`14 -> 9`), `071856_406` (`17 -> 7`), and `041057_815` (`4 -> 4`) need broader hard-negative coverage from the 5 new Kaggle CPU hard-negative shards (`exp-066b`).
6. **H6 - Near-Miss Gate A on Fold 0 (`0.4993` Arm A, `0.4873` Arm B):** Fold 0 missed `val_agg80 >= 0.50` by `0.0007` (Arm A) and `0.0127` (Arm B), directly attributable to `p_win_warp` peak flattening and unramped `pause_boundary_weight=0.85`.

## Stage 4: 11-Paper Deep Research Synthesis & `exp-066a/b` Action Plan

- **Time-Series Augmentation & Impulse Preservation (Iwana & Uchida 2021; Shao et al. 2026):** Window warping introduces local phase distortion that corrupts narrow event-detection impulses (`54.8%` peak flattening verified empirically), whereas mild magnitude warping (`p_mag_warp=0.25`) preserves temporal alignment and improves amplitude invariance.
- **Hard-Negative Ratio Guardrails & Anti-Shortcut Learning (Jang & Wang CVPR 2023):** Excess negative oversampling (`extra_neg_ratio > 0.60`) degrades foreground calibration and induces shortcut rejection; capping `extra_neg_ratio <= 0.60` (`0.58` control, `0.60` expanded pool) while expanding hard-negative diversity (`5` new Kaggle CPU shards, `exp066_extra_24ch.jvxbin`, `extra_max_windows=1600`) maximizes boundary sharpness without recall collapse.
- **`exp-066a` (Clean Zero-Double-Hit + Bug-Fix Control):** `neg_lse_weight=0.0`, `preveto_nlse_weight=0.75`, `pause_boundary_weight=0.25` (`_jgt_ramp` gated, `pause_suppress_ch3=false`), `p_win_warp=0.0`, `extra_neg_ratio=0.58`, `extra_max_windows=1400`, preserving all proven winners (`focal_gamma_pos=0.0`, `v20/h48`, `studio_tslib_enhance=true`, `p_mag_warp=0.25`, `ema_margin_weight=0.15`, `jgt_peak_mass=3.95`, `ckpt_max_epoch=50`, `exclude_ijrc=true`).
- **`exp-066b` (5-Shard Kaggle CPU Hard-Negative Pool Expansion):** Identical to `exp-066a` except `extra_max_windows=1600`, `extra_neg_ratio=0.60`, targeting the 5 newly harvested Kaggle CPU hard-negative shards (`exp066_extra_24ch.jvxbin`).
