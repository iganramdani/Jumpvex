# Jumpvex `exp-069a/b` Fold-0 Fast-Fail 4-Stage Forensic Summary (2026-12-17)

- **Git Commit:** `09dff67`
- **Hardware:** Google Colab Tesla T4 (`colab_cli_exp069_fastfail.py`, ~5.7 min Arm A + ~5.5 min Arm B)
- **Drive Output Root:** `MyDrive/Jumpvex/experiments/exp069/`
- **3-Class Leakage Gate:** PASS (`34` val videos: `24` pos + `10` zero-jump, `TotalGT = 1,547`, `16` reviewed negative intervals, `0` Hold-Out 26 overlap, `0` IJRC overlap, `0` group overlap).

## 1. 6-Gate & 768-Candidate `calibrate_ai08.py` Comparison (`exp-068a` vs `exp-069a` vs `exp-069b`)

| Metric (Fold 0) | `exp-068a` (Control) | `exp-069a` (Arm A) | `exp-069b` (Arm B — Top-5% Sniper) |
| --- | :---: | :---: | :---: |
| Gate A (`best_agg80 >= 0.50`) | 0.5866 (PASS) | 0.5683 (PASS) | 0.5639 (PASS) |
| Gate B (`val_corr_p0_p3 > 0.20`) | +0.2655 (PASS) | +0.2725 (PASS) | +0.2734 (PASS) |
| Gate C (`best_epoch < 52`) | 41 (PASS) | 47 (PASS) | 45 (PASS) |
| Gate D (`UB Strict >= 79.0%`) | 77.05% (FAIL) | 74.92% (FAIL) | 73.69% (FAIL) |
| Gate E (`FP<=2 Strict >= 74.0%`) | 15.84% (FAIL) | 24.24% (FAIL) | 45.18% (FAIL) |
| Gate F (`Villain FP@0.75 <= 6`) | 13 (FAIL) | 12 (FAIL) | 1 (PASS) |
| Gates Passed | 3/6 (A, B, C) | 3/6 (A, B, C) | 4/6 (A, B, C, F) |
| `best_val` / `val_drift_pct` | 0.36145 / 3.39% | 0.37856 / 6.88% | 0.37340 / 5.72% |
| `best_neg_fp50` | 0.00859 | 0.00808 | 0.00345 (-59.8%) |
| `UB Best` (`thr=0.45`) | 77.05% / 79.90% / 26 FP | 74.92% / 77.76% / 25 FP | 73.69% / 74.85% / 13 FP |
| `FP<=5 Best` (768 grid) | 39.17% (5 FP, `thr=0.90`) | 60.83% (5 FP, `thr=0.70`) | 67.42% (4 FP, `thr=0.70`, default) |
| `FP<=2 Best` (768 grid) | 15.84% (2 FP, `thr=0.95`) | 24.24% (2 FP, `thr=0.95`) | 45.18% (2 FP, `thr=0.90`) |
| `0-FP Best` (768 grid) | 3.88% (`thr=0.98`) | 6.40% (`thr=0.98`) | 5.82% (`thr=0.98`) |

## 2. Breakthroughs & Exact Remaining 4 FPs in `exp-069b` (`thr=0.70..0.80`)

- **9/10 Zero-Jump Videos at 0 FP Across `0.45..0.90`:** `VID_20261128_112005_510.mp4`, `CLKpw_TnrVw_0jump.mp4`, and `Dd2HPX1gfmh_0jump.mp4` dropped to `0 FP` even at `thr=0.45`.
- **Single Remaining 0-Jump Peak (`VID_20261128_112922_562.mp4`):** Crushed from `13 FP` (`exp-068a`) to `1 FP` at `thr=0.70..0.80` (`52433 ms`, score `0.8077`) and `0 FP` at `thr=0.85`.
- **3 Boundary-Edge `Pause-in-Pos` Leaks:**
  1. `VID_20261122_111219_148.mp4 [2000-2500]`: 1 peak at `2033 ms` (`z0=+3.6356`, `z3=+4.0523`, score `0.9635`).
  2. `VID_20261123_041828_251.mp4 [2000-2500]`: near-identical twin peak at `2033 ms` (`z0=+3.6501`, `z3=+4.0832`, score `0.9642`).
  3. `VID_20261123_041635_192.mp4 [33000-33500]`: 1 peak at `33200-33267 ms` (`z0=+1.9918`, `z3=+5.2434`, score `0.8769`), spaced `367 ms` after a `32833 ms` jump.

## 3. Root-Cause Diagnosis of Recall Gap & Dead Positive

1. **Sniper Over-Suppression on Low-Lift Positives:** `clean4_hn_weight=0.40` + `extra_neg_ratio=0.55` trimmed `VID_20261211_120030_402.mp4` (`20 -> 10 / 28`, `-50%`), `040730_979` (`93 -> 85 / 108`), and `040328_280` (`66 -> 61 / 92`), lowering UB StrictAcc by `-3.36 pp`.
2. **`VID_20261128_045635_193.mp4` (`GT=86`, `-5.56 pp`, `0/86` in all 3 runs):** 24-ch feature audit proved extreme wide-shot OOD scale (`ch14 torsoScaleRatio` mean `0.125` vs `0.166` median of 23 Fold-0 positives, **`z = -4.26`**; `ch13` **`z = +2.00`**), suppressing both `z0` (`p50=-6.10, max=-2.28`) and `z3` (`p50=-4.66`).

## 4. Verdict & `exp-070a/b` Next Action

- **Verdict:** `NO_GO_FASTFAIL_FOLD0` for Full 5-Fold Release (`UB 73.69%` still `-6.31 pp` below `80.0%`).
- **`exp-070a`:** Ease Top-5% Sniper (`clean4_hn_weight=0.30@-2.8, topk=0.05`) + `extra_neg_ratio=0.48` to recover `+2.5..+3.5 pp` UB StrictAcc while keeping Gate F PASS (`112922_562 <= 2 FP @0.75`).
- **`exp-070b`:** Keep stronger Sniper (`clean4_hn_weight=0.35@-2.8, topk=0.05`, `extra_neg_ratio=0.50`) paired with Tversky recall tilt (`clean4_tversky_delta=0.72`, `clean4_tversky_weight=0.42`, verified `delta*fn + (1-delta)*fp` convention at `train_v20.py:1112`).
