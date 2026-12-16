# exp-063 Fast-Fail 2-Fold Screening Forensic Summary (2026-12-16)

- **Run Context:** Colab T4 (`Jumpvex_exp063_FastFail_2Fold_1CLICK_T4.ipynb`), git `0947e5b`, Core 170 Pure Freestyle + Pure `JGT-v13` 30 Hz distillation (`jgt_v13_core_30hz_distill.npz`) + `2,824` Extra Train (`extra_loss_weighting=true`, `pause_boundary_weight=0.25`, `pause_suppress_ch3=false`, `ckpt_max_epoch=50`).
- **2-Fold Screening Slice:** Folds `0` & `1` (`68` val videos, `2,725` GT, `42` reviewed negative intervals, 0 runtime errors).
- **Automated Cell 4 Verdict:** `NO_GO_INVESTIGATE | RECOMMENDED_ARM=arm_b | ARM_B_KILLED=False | PATH2_TRIGGER=False` (Arm B passed `3/6` gates: **B, C, F**; Arm A passed `2/6` gates: **B, C**).

## 1. 2-Fold Screening Results (`exp-062 -> exp-063`)

| Metric / Gate | Arm A (`exp063a`, no TSLib, `nlse=0.55`, `ex=800`) | Arm B (`exp063b`, TSLib Studio+Live, `nlse=1.10`, `ex=1400`) |
| :--- | :--- | :--- |
| Fold 0 `val_agg80` / `r(p0,p3)` / `ep` | `0.4157` / `+0.2707` / `ep 36` | `0.4406` / **`+0.2802`** / `ep 45` |
| Fold 1 `val_agg80` / `r(p0,p3)` / `ep` | `0.3713` / `+0.2633` / `ep 37` | `0.4226` / **`+0.2843`** / `ep 29` (`alerts: []`) |
| 2-Fold UB Strict (`thr=0.45`) / VolAcc / NegFP | `73.03%` / `77.80%` / `69` | **`77.54%`** (`+4.51%`) / **`81.80%`** / `64` |
| `fp_le_2_best` (Gate E) | `null` | `25.72%` / `1 FP` @ `thr=0.85` |
| Top-3 Villain FP (`112922`/`071856`/`041057`) | `22 / 11 / 5` (`38`) | **`1 / 0 / 0`** (**`1`**, `-97.4%`) |
| Gates A-F | `2/6` PASS (`B, C`) | **`3/6` PASS (`B, C, F`)** |

## 2. Proven Forensic Root Causes (4-Stage Read-Only Audit + Counterfactuals)

1. **TSLib Studio+Live Breakthrough Crushed Rhythmic-Bounce Villains (`38 -> 1 FP`) & Lifted UB `+4.51%`:** `studio_tslib_enhance=true` + `neg_lse=1.10` + `extra_max_windows=1400` unlocked Gate F (`combined villain FP = 1 <= 6`), lifted UB StrictAcc from `73.03%` to `77.54%`, and kept `p3` correlation healthy (`+0.2802 / +0.2843`, Gate B PASS) while `ckpt_max_epoch=50` locked Gate C PASS.
2. **Primary Bottleneck Is Logit Compression (`p50 z0 = +1.44`, `sigmoid = 0.808`), Not Calibration:**
   - Empirical logit audit on `exp063b_oof_fold_{0,1}.npz` (`n=46` active positive videos): per-video median peak logit `z0` is `p10=+0.92`, `p50=+1.44`, `p90=+1.90`. Meanwhile Top-3 Villain max logits sit at `+1.78..+2.04`.
   - Counterfactual proof on 68 OOF videos: Temperature scaling alone (`T=0.70`) FAILS (`@0.85: 62.72% / 20 FP`, FP explodes `3 -> 20`). True logit separation (`+1.0 pos, -0.3 neg`) lifts `@0.85` from `32.44% / 3 FP` to **`76.04% / 0 FP`** (`@0.80: 81.98% / 4 FP`).
3. **Checkpoint Selector `val_loss` Goodhart Drift (`w_val=0.65, w_agg=0.60, cap=0.55`):** Fold 1 stopped early at `ep=29` (`agg80=0.4226, nfp50=0.01095`). Re-scoring all 55 telemetry epochs with **`SOFT` (`w_val=0.45, w_agg=0.85, cap=0.65`)** selects `F0 ep=48 (agg80=0.4464, nfp50=0.00882)` and `F1 ep=48 (agg80=0.4984, nfp50=0.00973)` — strictly improving `agg80` AND reducing `neg_fp50` on BOTH folds.
4. **Telemetry & Outlier Findings:** `fold_{k}_summary.json` previously logged terminal epoch 55 `last_pareto_probe` instead of evaluating the selected `best_studio` checkpoint. Fold 0 dead positive `VID_20261128_045635_193.mp4` (`GT=86`, `3.16%` of 2-fold GT, `51.43s`) has only 1 active interval (`2000-2500 ms`) in `intervals.csv` and `shuffle_prob.mean=0.9549`.

## 3. Next Experiment (`exp-064` Small-Batch-Safe Logit Separation A/B)

- **Shared Base (`exp-063b` TSLib winner + calibrated headroom + `SOFT` selector + `best_pareto_probe` fix):** `studio_tslib_enhance=true`, `neg_lse_weight=0.75`, `jgt_peak_mass=3.95`, `ckpt_val_weight=0.45`, `ckpt_agg80_weight=0.85`, `ckpt_agg80_cap=0.65`, `ema_margin_weight=0.15`, `ema_margin_gap=1.20`, `ema_margin_momentum=0.95`.
- **Arm A (`exp-064a`, `active_config.json`):** Symmetric focal control (`focal_gamma=0.25`, `focal_gamma_pos=0.25`) isolating EMA-Anchored Distributional Margin + `SOFT` selector.
- **Arm B (`exp-064b`, `exp064b_config.json`):** Adds Asymmetric Focal Loss (`focal_gamma_pos=0.0`, `focal_gamma=0.25`) to remove positive-peak focal damping while keeping hard-negative focus.
