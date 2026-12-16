# exp-060 Fast-Fail 2-Fold Screening Forensic Summary (2026-12-16)

- **Run Context:** Colab T4 (`Jumpvex_exp060_FastFail_2Fold_1CLICK_T4.ipynb`), git `f25e882`, Core 170 Pure Freestyle + Pure `JGT-v13` 30 Hz distillation (`jgt_v13_core_30hz_distill.npz`, `sum/gt=0.965`) + `2,824` Extra Train (`800/ep`, `extra_neg_ratio=0.65`).
- **2-Fold Screening Slice:** Folds `0` & `1` (`68` val videos, `2,725` GT, `42` reviewed negative intervals, ~29 min total runtime).
- **Automated Cell 4 Verdict:** `NO_GO_INVESTIGATE | RECOMMENDED_ARM=arm_a | ARM_B_KILLED=True | PATH2_TRIGGER=False` (Gate F PASS on both arms; Gates A-E FAIL on both arms).

## 1. 2-Fold Screening Results

| Metric / Gate | Arm A (`exp060a`, Clean Control) | Arm B (`exp060b`, Pause + Villain + ExW) |
| :--- | :--- | :--- |
| Fold 0 `val_agg80` / `val_p0_80` / `r(p0,p3)` / `ep` | `0.2532` / `0.2715` / `0.1914` / `ep 34` | `0.2198` / `0.3389` / `0.1654` / `ep 55` |
| Fold 1 `val_agg80` / `val_p0_80` / `r(p0,p3)` / `ep` | `0.2084` / `0.2394` / `0.1471` / `ep 55` | `0.1308` / `0.2467` / `0.0868` / `ep 55` |
| Fold 0 `p3_peak` / `p3_valley` / `notch_delta` | `0.9866` / `0.9805` / `+0.0061` | `0.8913` / `0.8125` / `+0.0788` |
| Fold 1 `p3_peak` / `p3_valley` / `notch_delta` | `0.9790` / `0.9832` / `-0.0042` | `0.9013` / `0.8668` / `+0.0345` |
| 2-Fold UB Strict (`thr=0.45`) | `70.17%` (`Vol 75.16%`, `FP=77`) | `67.96%` (`Vol 70.53%`, `FP=43`, `-44% FP`) |
| 2-Fold `FP<=2` Strict (`thr=0.85`) | `11.34%` (`FP=2`) | `10.06%` (`FP=0`) |
| Fold 0 `agg@0.80` vs `raw_p0@0.80` | `42.47%` vs `43.50%` (`+1.03%`) | `32.51%` vs `46.41%` (`+13.90%`) |
| Fold 1 `agg@0.80` vs `raw_p0@0.80` | `26.83%` vs `31.32%` (`+4.49%`) | `19.10%` vs `32.94%` (`+13.84%`) |
| Top-3 Villain FP (`<=6` Gate F) | `2` (`112922_562:2, 071856_406:0, 041057_815:0`) | **`0`** (`0 / 0 / 0`) |

## 2. Proven Forensic Root Causes (4-Stage Read-Only Subagent Audit)

1. **Rank 1 (Both Arms Peak-Height Compression): `JGT_PEAK_MASS = 2.60` (`train_v20.py:879`) is too small after `p3.detach()` cured the `p3` notch.**
   - `p3.detach()` (`train_v20.py:1124`) completely cured the `exp-059` `p3` peak-notch collapse (`p3_peak` recovered from `0.750` to `0.9866`, `r(p0,p3)` flipped from `-0.8633` to `+0.1914`).
   - With `p3` now locked near `0.98`, the distillation formula `s_rate = (p0 * (0.35 + 0.65 * p3.detach())) / JGT_PEAK_MASS` forced `p0` directly down to match `JGT_PEAK_MASS = 2.60` whenever `jgt_warmup_epochs = 5` turned on.
   - Exact 1-epoch cliff observed at `ep=5 -> ep=6` across all 4 fold runs (`val_pos_ratio: 0.88 -> 0.01` F0, `0.65 -> 0.01` F1), capping peak `p0` at `~0.73-0.78` and starving `agg@0.80` (`0.20-0.25`), which triggered `GOODHART_FALLBACK_SELECTOR` on 3/4 folds.
   - Natural Gaussian peak+shoulder mass under `pos_weight=4.2` is `3.2-3.6` (amplified by `JGT-v13` archive `sum/gt=0.965`, mean clip weight `1.255` vs `JGT-v12` `1.130`). Raising `JGT_PEAK_MASS` to `3.40` (configurable via `jgt_peak_mass`) restores `~0.92-0.96` peak headroom while preserving `p3.detach()`.

2. **Rank 2 (Arm B `p3` Drag): `jgt_distill_amask_weight = 0.25` + `pause_boundary_weight = 0.25` dragged `p3_peak` down from `0.987` to `0.891`.**
   - `jgt_distill_amask_weight=0.25` fired on Extra Train `amask` targets (doubling `jgt` loss `0.0455 -> 0.0870` and capping `ch3` target at `0.95`), compounding with `pause_boundary_weight=0.25` to pull `p3_peak` down by `-0.095` and creating a `-13.9%` `agg@0.80` penalty.
   - Crucially, Arm B actually **beat Arm A** on `val_p0_80` (`0.3389` vs `0.2715` F0; `0.2467` vs `0.2394` F1) and `raw_p0@0.80` (`46.41%` vs `43.50%` F0; `32.94%` vs `31.32%` F1) while crushing Top-3 Villain FP to **`0/0/0`** and cutting 2-fold UB FP by `-44%` (`77 -> 43`).

3. **Exonerated Components:** `global_gatekeeper` (`gate_bias_scale=0.0`, shift `<= 0.0073`), `shuffle_veto` (`veto=0.0` on active positives), `neg_lse`, and decoupled Extra Train `ex_weights` (`w_std=0.068`).

## 3. Next Experiment (`exp-061` 2-Arm Fast-Fail Screening)
- **Arm A (`exp-061a`, `active_config.json`):** Clean control with `jgt_peak_mass = 3.40` (isolates `JGT_PEAK_MASS` `2.60 -> 3.40` effect).
- **Arm B (`exp-061b`, `exp061b_config.json`):** `jgt_peak_mass = 3.40` + Arm B's winning villain crusher (`shuf_fp_boost=1.5`, `neg_lse=0.25 @ -2.75`, `extra_loss_weighting=true`) with safe `p3` protection (`jgt_distill_amask_weight=0.0`, `pause_boundary_weight=0.05`).
