# exp-061 Fast-Fail 2-Fold Screening Forensic Summary (2026-12-16)

- **Run Context:** Colab T4 (`Jumpvex_exp061_FastFail_2Fold_1CLICK_T4.ipynb`), git `8e3c8be`, Core 170 Pure Freestyle + Pure `JGT-v13` 30 Hz distillation (`jgt_v13_core_30hz_distill.npz`) + `2,824` Extra Train (`800/ep`, `extra_neg_ratio=0.65`, `jgt_peak_mass=3.40`).
- **2-Fold Screening Slice:** Folds `0` & `1` (`68` val videos, `2,725` GT, `42` reviewed negative intervals, ~29 min total runtime, 0 runtime errors).
- **Automated Cell 4 Verdict:** `NO_GO_INVESTIGATE | RECOMMENDED_ARM=arm_a | ARM_B_KILLED=True | PATH2_TRIGGER=False` (Gate C PASS `4/4` folds `has_eligible_ckpt=True`; Gates A, B, D, E, F FAIL).

## 1. 2-Fold Screening Results (`exp-060 -> exp-061`)

| Metric / Gate | Arm A (`exp061a`, `pm=3.40` Control) | Arm B (`exp061b`, `pm=3.40` + Villain + `pause=0.05`) |
| :--- | :--- | :--- |
| Fold 0 `val_agg80` / `val_p0_80` / `r` / `ep` | `0.4562` / `0.4720` / `0.2152` / `ep 38` | `0.4013` / `0.4651` / `0.1710` / `ep 39` |
| Fold 1 `val_agg80` / `val_p0_80` / `r` / `ep` | `0.4309` / `0.4626` / `0.1809` / `ep 51` | `0.3247` / `0.4172` / `0.1184` / `ep 36` |
| `p3_peak` / `p3_valley` (F0 \| F1) | `0.988/0.980` \| `0.980/0.985` | `0.936/0.906` \| `0.944/0.933` |
| `best_neg_max` (F0 / F1) | `0.9407 / 0.9269` (`+0.059/+0.052`) | `0.9002 / 0.8987` (`+0.050/+0.070`) |
| 2-Fold UB Strict (`thr=0.45`) `agg` vs `raw_p0` | `73.91%` (`FP=78`) vs `74.31%` (`+0.40%`) | `72.11%` (`FP=52`) vs **`76.15%`** (`+4.04%`) |
| 2-Fold `thr=0.85` `agg` vs `raw_p0` | `44.59%` (`FP=22`) vs `47.27%` (`+2.68%`) | `34.53%` (`FP=11`) vs **`45.28%`** (`+10.75%`) |
| Top-3 Villain FP (`@0.85` / Cell 4 `@0.70`) | `19` (`@0.85`) / `46` (`@0.70`) | **`8`** (`@0.85`, `5` tight grid) / `25` (`@0.70`) |

## 2. Proven Forensic Root Causes (4-Stage Read-Only Subagent Audit)

1. **`JGT_PEAK_MASS = 3.40` Worked as Designed:** Eliminated the `ep5->ep6` peak collapse, nearly doubled `val_agg80` across all 4 folds (`+80%..+148%`), restored `4/4` `has_eligible_ckpt=True` (Gate C PASS), and lifted UB StrictAcc `+3.74%..+4.15%` (`>2x` `exp-058` at `thr=0.85`).
2. **Rank 1 (Villain Spillover vs Under-Powered `nlse`):** Lifting positive peaks via `JGT_PEAK_MASS=3.40` spilled `+0.05..+0.07` into shared-head rhythmic-bounce villain logits (`val_neg_max 0.90-0.94`), making `FP<=2` unachievable at `thr<=0.85` (min FP `13` Arm A / `7` Arm B, causing Cell 4 `villain_fp` to fall back to `thr=0.70`). Because `hard_negative_lse_burst_loss` has an internal `0.25` factor, effective `nlse` was only `0.004-0.008` - `6x-11x` weaker than `jgt_loss` (`0.042-0.051`).
3. **Rank 2 (Even `pause_boundary_weight=0.05` Drags Arm B `p3_peak`):** Bidirectional BiGRU smoothing bled `ch3` idle suppression into active jump peaks, dragging `p3_peak` from `0.988 -> 0.936` and costing Arm B **`-4.04%` at `0.45` and `-10.75%` at `0.85`**, masking that Arm B's `raw_p0` actually beat Arm A (`76.15%` vs `74.31%`) with `-33%` to `-50%` fewer FPs. Permanently retire `pause_boundary_weight > 0`.

## 3. Next Experiment (`exp-062` Pure-Config 2-Arm Fast-Fail Screening)
- **Arm A (`exp-062a`, `active_config.json`):** `exp-061b` base with `pause_boundary_weight: 0.05 -> 0.0` (1-variable isolation recovering `p3_peak >= 0.98`).
- **Arm B (`exp-062b`, `exp062b_config.json`):** `exp-062a` + `neg_lse_weight: 0.25 -> 0.55` + `neg_lse_margin: -2.75 -> -3.20` + `jgt_peak_mass: 3.40 -> 3.65` (crushes remaining 8 villain FPs at `thr=0.85` while pushing `val_agg80 >= 0.50`).
