# exp-062 Fast-Fail 2-Fold Screening Forensic Summary (2026-12-16)

- **Run Context:** Colab T4 (`Jumpvex_exp062_FastFail_2Fold_1CLICK_T4.ipynb`), git `f58a1a0`, Core 170 Pure Freestyle + Pure `JGT-v13` 30 Hz distillation (`jgt_v13_core_30hz_distill.npz`) + `2,824` Extra Train (`188` Gold + `410` Silver + `2,226` Pure Hard Neg including `305` rhythmic-bounce + `623` JGT-v13 rescue; `800/ep`, `extra_neg_ratio=0.65`, `pause_boundary_weight=0.0`).
- **2-Fold Screening Slice:** Folds `0` & `1` (`68` val videos, `2,725` GT, `42` reviewed negative intervals, 0 runtime errors).
- **Automated Cell 4 Verdict:** `NO_GO_INVESTIGATE | RECOMMENDED_ARM=arm_a | ARM_B_KILLED=False | PATH2_TRIGGER=False` (Arm B **Gate B PASS** `val_corr_p0_p3 = +0.2476 / +0.2211`; Gates A, C, D, E, F FAIL).

## 1. 2-Fold Screening Results (`exp-061 -> exp-062`)

| Metric / Gate | Arm A (`exp062a`, `pause=0.0`, `pm=3.40`, `nlse=0.25`) | Arm B (`exp062b`, `pause=0.0`, `pm=3.65`, `nlse=0.55@-3.20`) |
| :--- | :--- | :--- |
| Fold 0 `val_agg80` / `r(p0,p3)` / `ep` (drift) | `0.4488` / `+0.2184` / `ep 37` (`+29.39%`) | `0.4306` / **`+0.2476`** / `ep 36` (`+26.81%`) |
| Fold 1 `val_agg80` / `r(p0,p3)` / `ep` (drift) | `0.4236` / `+0.1938` / `ep 54` (`+26.67%`) | `0.4347` / **`+0.2211`** / `ep 54` (`+26.69%`) |
| `val_p3_at_peak_p50` (F0 / F1) | `0.985` / `0.980` | `0.9871` / `0.9813` |
| 2-Fold UB Strict (`thr=0.45`) / VolAcc / NegFP | `73.25%` / `78.68%` / `77` | `73.25%` / `78.61%` / `75` |
| `fp_le_2_best` (Gate E) | `null` | `null` |
| Top-3 Villain FP (`112922`/`071856`/`041057`) | `25 / 13 / 7` (`45`) | `24 / 11 / 6` (`41`) |
| Gates A-F | `0/6` PASS | **Gate B PASS** (`1/6`) |

## 2. Proven Forensic Root Causes (4-Stage Read-Only Subagent Audit)

1. **`p3` Drag Fully Cured (Gate B PASS, Zero Code Bugs):** Dropping `pause_boundary_weight` (`0.05 -> 0.0`) and raising `jgt_peak_mass` (`3.40 -> 3.65`) restored `val_p3_at_peak_p50 = 0.987/0.981` and pushed `val_corr_p0_p3` past `+0.20` on both folds (`+0.2476 / +0.2211`). Counterfactual `raw_p0` vs `agg` proved `p3` is now net-helpful (cuts 4-5 FP on Fold 0 at `thr=0.75-0.80` for `-0.32%..-1.36%` StrictAcc).
2. **75 NegFPs Split Evenly Between Two Independent Sources (`41` Villain + `~34` `pause_in_pos`):**
   - **3 Rhythmic-Bounce Villains (`41 FP`):** `VID_20261128_112922_562.mp4` (`24`), `VID_20261213_071856_406.mp4` (`11`), `VID_20261123_041057_815.mp4` (`6`). All other pure negative videos stayed safe (`<= 0.056`, 0 FP). Because `hard_negative_lse_burst_loss` has an internal `0.25 * 0.65` scale, `train nlse` was only `0.013-0.020` (`<3%` of total loss), and `extra_max_windows=800` only sampled `4%` of `19,726` Extra Train windows per epoch.
   - **Pause Segments Inside Positive Videos (`~34 FP` across `11/20` slices):** Turning off `pause_boundary_weight` (which previously suppressed `ch3` via `ch3_bce` and caused BiGRU `p3` bleed) alongside `jgt_distill_amask_weight=0.0` left zero event-head suppression on idle frames inside positive videos (`111157_360`, `111219_148`, `041828_251`, `040339_484`).
   - **Fold-0 Dead Positive (`1` video):** `VID_20261128_045635_193.mp4` (`GT=86`, `pred=0`, `p0_raw.max=0.067-0.117`) is a 90-deg lateral view missed by the backbone (not `shuffle_veto`).
3. **Fold-1 Selector Goodharting Failed Gate C (`best_epoch=54 > 52`):** On Fold 1, `val_loss` drifted gently (`0.747 -> 0.784`) while `val_agg80` crept up (`0.368 -> 0.435`), pushing `ckpt_score` to `ep 54` even though `pareto_probe@0.45` peaked at `ep 30-40` (`78.4%-78.7%`, `28-29 FP`) and degraded by `ep 55` (`77.8%`, `31 FP`).

## 3. Next Experiment (`exp-063` Surgical 2-Arm Fast-Fail Screening)

- **Arm A (`exp-063a`, `active_config.json`):** `exp-062b` base + `pause_suppress_ch3=false` with `pause_boundary_weight=0.25` (suppresses `ch0..2` on `pause_in_pos` with strictly zero `dL/dz3` gradient) + `ckpt_max_epoch=50` (locks Gate C PASS while preserving 55-epoch cosine LR).
- **Arm B (`exp-063b`, `exp063b_config.json`):** `exp-063a` + `neg_lse_weight: 0.55 -> 1.10` (`margin=-3.20`) + `extra_max_windows: 800 -> 1400` (`extra_neg_ratio: 0.65 -> 0.68`) to scale rhythmic-bounce hard-negative coverage (`+75%/ep`) and burst suppression (`2x`) on top of the ch3-safe pause fix.
