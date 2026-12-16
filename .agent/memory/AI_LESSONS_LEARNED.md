# Jumpvex AI & MLOps Engineering Playbook (Lessons Learned)

Distilled from 39 controlled training runs (`exp-013` through `exp-035B`, pushing source-disjoint 5-fold OOF Strict Accuracy from a post-cleanup low of `24.27%` to the `75.10%` all-time record on 160 training videos / 6,104 GT jumps).

## 1. Data & Label Hygiene Beats Blind Architecture Churn
- Relabeling misclassified non-rope drills (boxing/footwork/shuffle) to verified `0`-jump negatives (`exp-023`), correcting physically impossible ultra-sprint GT counts at 30 FPS (`exp-024`, `100 ms` refractory floor), and fixing the `0.50` bilateral target ceiling on `ch1/ch2` to full `1.0` (`exp-031`, `+2.72%` to `71.59%`) delivered larger, cleaner gains than hyperparameter sweeps.
- Always audit top error videos visually/forensically before assuming the neural network lacks capacity.

## 2. Models Exploit Shortcuts Unless Explicitly Broken
- **Vertical-amplitude shortcut:** Relying on high bounce amplitude (`ch00..03`) caused calm, low-lift positive sessions to collapse to `pred=0`. Positive-only `apply_low_lift_positive_augment` (`p_low_lift_aug=0.35`, `exp-035B`) cured 3/4 dead-zero positives and set the `75.10%` record.
- **Optical-rope (`ch19`) over-reliance:** Very low `p_ch19_drop=0.05` caused distant/dark-rope freestyle positives (`ch19=0`, high `ch18`) to collapse to `pred=0`. Balance `p_ch19_drop` (`0.15-0.25`) so optical rope stays strong without becoming a single point of failure.

## 3. Physics-Informed Features Outperform Blind Layer Stacking
- Major jumps (`68.87%` -> `72.76%` -> `73.25%` -> `75.10%`) came from ONNX-safe domain physics in `StudioMultiScaleGru._kinematic_coupling` (23 derived channels from 24-ch `JVF8`): 2D vertical wrist height/velocity (`ch20/21`), analytic wrist-to-hip Phase-Locking Value (`wh_plv`), rolling cadence periodicity (`hip_per`, `wri_per`), leg-chaos volatility (`opt_leg_vol` on `ch18`, inverted AUROC `0.826`), rope-vs-leg-chaos contrast (`opt_rope_leg_diff`), and bilateral foot-pitch mean (`ch08/ch09`).
- Always verify every candidate feature empirically on real OOF data; immediately remove inverted/noisy features (e.g., `wrist_orbit_2d` AUROC `0.426` removed in `exp-029`, `elbowHipDist` replaced by `elbowRelShoulderY` in `exp-034`).

## 4. Align Checkpoint Selection & Losses with Downstream Reality (Anti-Goodhart)
- Decouple auxiliary `shuffle_head` BCE from validation `val_loss`, cap `agg80` reward at `0.60`, and penalize `val_neg_over50` inside `checkpoint_selection_score` so early/overfit epochs never hijack `best_val`.
- Keep `hard_negative_margin_loss` strictly on `channels=3` (`ch0..2`); penalizing `ch3` (`active_session`) collapses `p3 -> 0` on unseen athletes and causes full-video `pred=0`.
- Gate `count_calibration_loss` to strong peak targets (`target_max >= 0.8`) and skip all-zero windows to prevent gradient explosion near `S -> 0`.

## 5. Forensic Log-First Discipline & Dual-Slot Wave Duels
- Never edit model code before running `xray_oof.py` / raw log forensics to classify exact failure modes (`p3_suppressed`, `p12_starved_p0_ok`, inter-peak merging, or monster ropeless negatives).
- Run Kaggle T4 x2 in 2-slot waves: **Slot A** = isolated champion upgrade (low risk), **Slot B** = bolder hypothesis / lab arm, with mandatory `flight_recorder.py` sync after every completed wave.

## 6. Zero-Leakage Evaluation Integrity
- Lock the 26-video hold-out set (20 positive, 6 negative) and enforce source-disjoint 5-fold grouped CV (`verified_groups.csv`) via `verify_governance_lock.py` and `eval_holdout.py --check-only`. Every gain must generalize to unseen athletes, cameras, and lighting.

## 7. Cloud-to-Mobile Parity & Edge Efficiency
- Keep all temporal pooling local and ONNX-safe (`avg_pool1d` 31f/91f) so 6-second training windows (`T=192`) match 2-minute inference sessions (`T=600..3500`) identically.
- Maintain 1:1 24-channel `JVF8` parity (`extract_poses.py` <-> Kotlin `KinematicSignalExtractor`), `Zero-GC` in 30/60 FPS mobile loops, `dynamo=False` ONNX opset 17 export compatibility, and adaptive CPU/GPU execution for mid-range devices (Helio G85, 4 GB RAM).
## 8. 3-Tier Real-Advance AI Roadmap & Zero-Leakage Group Audit (2026-12-12)
- **Zero-Leakage Group Imbalance Proof (26 hold-out videos excluded):**
  - Top 5 positive groups hold `53.8%` of GT jumps (`Top 10 = 73.0%`), while `56.7%` of positive groups (`17/30`) and `90.4%` of negative groups (`47/52`) are single-video groups—explaining why standard ERM sacrifices minority groups (`source-sebastiaogiebt1962`, `source-house-step-dark-wall`, `source-rhythm-training`, `source-boxernaghiyev`).
  - Top offending negative `VID_20261123_041415_375.mp4` (`75-80 FP`) belongs to `source-alwaysghadi` (`13` positive videos / `853` jumps vs `1` negative video from the same studio).
  - Hard-negative category blind spots for Active Learning: `running_askip_walk` has only `1` video (`112031_395` -> `31-39 FP` whenever held out in CV), and `standing_gesture_idle` has only `3` videos (`110618_416` -> `35-39 FP`).
- **Tier 1 (Immediate Wave 5/6, Zero Android Schema Cost):**
  1. **Supervised Contrastive Loss (`SupCon`)** on `h_fused`/`shuf_ctx` to pull all positive skipping styles together and push ropeless hard negatives apart in embedding space.
  2. **Group DRO (Worst-Group Loss Weighting)** to prevent dominant groups from starving singleton/minority positive and negative groups.
  3. **SWA + OOF Temperature Scaling (`sigmoid(z / T)`)** to cure negative overconfidence (`0.94+`) at zero mobile cost.
  4. **Active + Confident Learning Data Flywheel** targeting `running_askip_walk` and `standing_gesture_idle` hard-negative gaps.
- **Tier 2 (Post-Studio `>= 80%` Gate):**
  5. **Knowledge Distillation (Studio BiGRU Teacher -> Live Causal `JVX9` Student)** once Studio is clean (`>= 80%` OOF, `<= 5` FP).
  6. **Studio Offline Ensemble (3-5 seeds/folds)** if needed as a final push to clear the 26-video Hold-Out Release Gate.
- **Tier 3 (Deferred):**
  7. Masked Time-Series SSL Pretraining; 8. QAT `INT8` (deferred while `JVX9` `h48` stays ultra-light and Zero-GC); 9. Production Shadow Mode / Drift Monitoring post-launch.

## 9. Pure Freestyle Pivot, Wave 9 Real Advance & CI Lessons (2026-12-13, `exp-036..043B`)
- **MLP-Head SupCon (`exp-040B`, `75.13%` mixed OOF):** Adding a training-only 32-dim MLP projection head for Supervised Contrastive Loss (`0.025`) delivered the all-time mixed OOF record and field-verified **0 FP** on real shuffle boxing videos on Android.
- **Validation-Gated Top-3 Checkpoint Soup (`exp-041B`):** Averaging the top-3 validation checkpoints only when the soup improves validation score beat late SWA (`3/5` folds adopted vs `0/5`).
- **100% Pure Freestyle Pivot (`exp-042A`, `exclude_ijrc=true`):** Dropping the 8 IJRC ultra-speed sprint videos (`1,114` GT jumps) immediately cut `negative_fp` by `-55` (`292 -> 237`), proving IJRC flat-hip sprints directly conflicted with ropeless negative rejection. However, forensic zero-leakage X-Ray proved `5/8` worst freestyle positives had `ch19=0.00` (`-376` jumps = `-7.54%` Strict) and calm low-lift positives dropped — requiring Wave 9 rebalancing (`pos_weight=4.2`, `p_ch19_drop=0.35`, `low_lift_scale_min=0.40`).
- **Wave 9 AI & Decoder Upgrades (`[SIG-10]`, `[AI-19]`):** Expanded `StudioMultiScaleGru._kinematic_coupling` from `23 -> 27` ONNX-safe channels (`footPitch_LR_corr`, `ankle_LR_vcorr`, `amdf_60_360`, `plv_wy_ank`), added shift-invariant `expected_count_loss` gated to active positive windows, added `.jvxfix` zero-PII active-learning ingestion (`ingest_jvxfix.py`), and upgraded `ModeDecoder.kt` to a Zero-GC 2-state Viterbi HMM session gate + Cadence-Aware Semi-Markov DP (`>= 100 ms` floor).
- **Android/Rust/CI Engineering Traps:**
  - `cargo-ndk v4` exits with code 1 if invoked as `cargo-ndk --version`; always use `cargo ndk --version` and run `cargo ndk` inside `app/src/main/rust` with 16 KB ELF page alignment (`-Wl,-z,max-page-size=16384`).
  - Always include `<prefix>` (e.g., `exp044`) in git bundle filenames so `termux_exp_go.py <prefix>` auto-matches `*<prefix>*bundle*` without `--skip-git`.
  - Keep **Watermark Zero-Touch** (`WorkoutCardRenderer.kt` untouched) and never place Kotlin `data class` inside a function body.

## 10. Wave 10-13 Real Advance Industrial AI Lessons (2026-12-13, `exp-044..047B`)
- **`ch19` (`optRope`) Covariate Shortcut Proven & Masked (`p_ch19_drop=1.0`):** Zero-leakage forensics on the 152 Pure Freestyle training videos proved `29/90` positives lacked `OPT:` tokens, `57/62` negatives were `0.00`, and on the `66` real-OPT videos `ch19` AUROC was inverted (`0.4852`) due to Python/Rust mismatch. Keep `p_ch19_drop=1.0` (`mask_ch19=True` in ONNX, zero schema change) until `backfill_ch19_optical.py` matches Rust 3-frame Radon 1:1 and clears an `AUROC >= 0.75` gate.
- **Wave 10-11 Anti-Overfit Limits (`exp-044B`, `exp-045B`):** Larger `v21_glu` capacity (`96.7k` params, `69.70%` Strict) and heavy simultaneous regularization (`ohem=0.20`, `p_ch19_drop=0.60`, `p_extra24_drop=0.50`, `wd=0.06`, `tmask=0.20`, `tstretch=0.25`, `69.22%` Strict) both regressed below the `exp-043A` `70.82%` baseline on the frozen 152-video dataset.
- **Wave 12 Breakthrough — Masked Motion SSL + OOF Distillation (`exp-046B`, NEW Pure Freestyle Record `71.76%` Strict / `89.48%` Vol / `abs_err=1409`):**
  - Per-fold zero-leakage **Masked Motion Self-Supervised Pretraining** (`25 ep`, `mask_ratio=0.30`, SSL MSE `0.94 -> 0.39` across all 5 folds) broke the frozen-dataset ceiling (`+0.94%` Strict, `+4.19%` Vol, `-47` abs_err vs `exp-043A`) and rescued previously collapsed positive clips (`065845_547` `0 -> 73`, `030647_646` `56 -> 69`).
  - **Refit OOF Teacher-Student Distillation** (`alpha=0.30`, `T=2.0`) ran cleanly across all `152` refit videos (`distill_loss 1.185 -> 0.168` Studio, `1.795 -> 0.198` Live, `0` fallback).
  - **Failure Mode Found in Unregularized `global_gatekeeper`:** Without dropout, label smoothing, train-detach, or a bias floor, `clip_gate_head` memorized training folds (`gate_loss=0.003`) and zeroed `2` positive OOF clips (`055703_487` `-42`, `052607_947` `-41` = `-83` jumps).
- **Wave 13 Dual-Slot Hardening (`exp-047A` & `exp-047B`, commit `bea8882`):**
  - Slot A (`exp-047A`): Clean `mask_ch19` + SSL `25 ep` + OOF Distillation `0.30` with `global_gatekeeper=false` to isolate the SSL+Distill gain without gatekeeper false-negatives.
  - Slot B (`exp-047B`): SSL `30 ep` + OOF Distillation `0.30` + hardened `global_gatekeeper` (`Dropout(0.45)`, label smoothing `0.05/0.95`, detached `gate_bias` during training, `-3.5` floor) + `hard_neg_mult=5.0` + `margin_weight=5.0`.
- **Wave 14 Roadmap (Post-Wave 13):** Unify `backfill_ch19_optical.py` 1:1 with Rust 3-frame Radon (`AUROC >= 0.75` gate), ingest `+35` targeted clips (`18` hyper-kinematic ropeless negatives across `>=12` groups + `17` dark-rope/distant/silent positives across `>=10` groups) + `.jvxfix` active-learning corrections, and distill final Studio Teacher into Live Causal (`LiveCausalJvx9Core`) for Helio G85 `<= 0.80x`.

## 11. Wave 14 Forensics, Radon `ch19` Block & 25-Lens AUROC Breakthrough (2026-12-13, `exp-048A/B` -> `exp-049A/B`)
- **Wave 14 Results (`exp-048A/B`, commit `83b5394`, Flight Recorder 62 runs):**
  - Slot A (`exp-048A`, `kaggle-gpu-20261213-121404`, aux-only `gate_bias_scale=0.0` + `mask_ch19` + SSL `25 ep` + OOF distill `0.30`): set a new Pure Freestyle **89.60% Vol** record (`+0.12%` vs `046B`) with **71.12% Strict** (`abs_err=1441`, `305` NegFP, `th=0.45`), confirming auxiliary `gate_loss` supervision preserves backbone recall without inference-time veto collapse.
  - Slot B (`exp-048B`, `kaggle-gpu-20261213-121018`, `p_ch19_drop=0.35`): regressed **-1.36% Strict** (`69.76%` Strict, `86.55%` Vol, `279` NegFP, `abs_err=1509`), re-confirming that legacy optical `ch19` harms Pure Freestyle recall.
  - **Late-Epoch SWA Overfit Bug (`10/10` Fold Rejections):** Across both slots, `swa_start_frac=0.70` was rejected on `10/10` OOF folds (`ckpt_score` strictly worse than best single epoch), yet `refit_studio` still unconditionally averaged overfit epochs `70..100`. Fixed in Wave 15 by disabling SWA cleanly when `swa_start_frac <= 0.0` or `>= 1.0` in both OOF and `refit_studio`, and replacing late SWA with validation-gated Top-3 Checkpoint Soup (`soup_top_k=3`).
- **Colab 1:1 Rust Radon `ch19` Audit (BLOCKED):** Full Pure Freestyle backfill with 1:1 Rust 3-frame Radon achieved **AUROC `0.4830`** (well below the `>= 0.75` release gate), proving pixel-level sub-foot rope Radon cannot separate freestyle jump-rope from ropeless negatives on compressed mobile footage. Permanently retired optical Radon from `ch19`.
- **25-Lens Zero-Leakage AUROC Discovery (`ch19` Reassignment + 30 Derived Lenses):**
  - Zero-leakage 25-lens evaluation on the 152 Pure Freestyle training videos discovered pure 2D pose biomechanics that break the rope-blind Bayes floor without optical flow:
    - **`ch19` -> `ankleStanceWidthNorm`** (`|leftAnkleX - rightAnkleX| / torsoScale`, clipped `[0, 6]`): **AUROC `0.8882`** overall / **Hard-8 `0.8764`** (activated in Wave 15 via `p_ch19_drop=0.0`).
    - **`stance_w_std`** (31-frame rolling std of `ch19`): **AUROC `0.8563`** / **Hard-8 `0.8278`**.
    - **`wrist_guard_high`** (31-frame rolling mean of `sigmoid((ch20 - 0.65) * 6.0)`, boxing guard proxy): **AUROC `0.8228`** / **Hard-8 `0.7722`**.
    - **`wrist_at_hip`** (31-frame rolling mean of `exp(-((ch20 - 0.10) / 0.40)^2)`, jump-rope hip-parked wrist proxy): **AUROC `0.8029`** / **Hard-8 `0.7292`**.
- **Wave 15 Packaging & Parity Guardrails:** Always run `export_and_verify.py --version v20 --check` unconditionally after `refit-final` in Kaggle (closing the Wave 14 audit gap), save per-fold `studio_fold0..4.pt` checkpoints during `--mode oof-fold`, and export/budget-verify the Paket #2 Fused 5-Fold Studio ONNX Ensemble (`studio_ensemble_v20.onnx`, `<= 2.5 MB`, `atol <= 1e-4`).

## 12. Wave 15 (`exp-049A/B`) Forensic Findings & Wave 16 (`exp-050A/B`) Discipline
- **Live `ankleStanceWidthNorm` (`ch19`) + 30 Derived Lenses Set a New All-Time Pure Freestyle VolAcc Record (`90.7415%`):**
  - `exp-049A` (`kaggle-gpu-20261213-134135`, git `4ea70eb`) achieved **`90.7415%` VolAcc** (`+1.14%` over `exp-048A` `89.5992%`), **`71.5832%` StrictAcc** (`+0.46%`), `abs_err=1418` (`-23`), and **`290` NegFP** (`-15`, slashing hard wide-stance negative `VID_20261128_112031_395.mp4` from `35 FP -> 5 FP` while lifting `065845_547` from `73 -> 79/140`).
  - **Fused 5-Fold Studio ONNX Ensemble Verified End-to-End:** `studio_ensemble_v20.onnx` exported cleanly at **`1.598 MB`** (`<= 2.5 MB` Helio G85 budget) with `max_abs_diff=3.81e-06` (`<< 1e-4`), alongside `JVX9` & `ONNX v20` (`diff=4.17e-07`).
- **Triple Suppression Collapse (`exp-049B`) Confirms `gate_bias_scale=0.0` & `hard_neg_mult=3.5` Permanently:**
  - `exp-049B` (`gate_bias_scale=0.25`, `hard_neg_mult=4.2`, `margin_weight=4.2`, `expected_count_weight=0.10`) regressed severely (`67.3547%` Strict, `79.0982%` Vol, `303` NegFP), re-collapsing `052607_947` (`41 -> 0`) and `052646_683` (`40 -> 0`). Never re-enable inference-time clip-gate bias or stack multiple recall-suppressing weights.
- **Top-3 EMA Checkpoint Soup Rejected 10/10 Folds:** Averaging 3 adjacent EMA epochs lost to `best_single` on `ckpt_score` in all 10 folds across both slots; retired (`soup_top_k=1`).
- **Verified `wrist_at_hip` Z-Score Center Shift Bug Fixed for Wave 16:** Passing z-scored `ch20` into `exp(-((ch20 - 0.10)/0.40)^2)` shifted the Gaussian peak from physical hip (`0.10`) to mid-torso (`0.40`), reducing Pos-vs-Neg AUROC from `0.7377` to `0.6904`. Fixed in `train_v20.py` by passing physical-unit `raw_ch20` (`clean[..., 20:21] * channel_mask[20]`) to `wrist_at_hip` while keeping z-scored `wrist_guard_high` (`AUROC 0.8185`).

## 13. Wave 16 (`exp-050A/B`) All-Time Pure Freestyle Record & Raw-Zero Masking Pitfall (2026-12-13)
- **All-Time Pure Freestyle OOF Record (`exp-050A`, `kaggle-gpu-20261213-144355`, git `69ccb0f`):** Shift-invariant z-space `wrist_at_hip = exp(-((ch20_t + 0.675) / 1.035)^2)` + `soup_top_k=1` achieved **`72.9058%` StrictAcc** (`+1.32%`), **`92.3848%` VolAcc** (`+1.64%`), `abs_err=1352` (`-66`), and **`284` NegFP** (`-6`, cutting `112031_395` below 5 FP and lifting `065845_547` `79 -> 86/140`), with Fused 5-Fold ONNX `1.598 MB` (`diff=3.81e-06`) and `JVX9` `diff=2.09e-07`.
- **Raw-Zero `p_ch19_drop > 0` Regresses on 2D Stance Width (`exp-050B`, `71.5431%` Strict, `314` NegFP):** Zeroing raw `ch19` (`ankleStanceWidthNorm`) during training forges a narrow-feet jump-rope stance on wide-stance negatives, spiking NegFP by `+30`. Keep `p_ch19_drop=0.0` permanently.

## 14. Wave 17 (`exp-051A/B`) Constructive Lens #21 Proof, `ckpt11`/`refit40` Wins & 90-Deg Occlusion Diagnosis (2026-12-13)
- **Keep `ckpt_min_epoch=11` (`warm+6`) & `refit=40`:** Lowering the OOF checkpoint floor to epoch 11 improved Fold 0 (`val 1.0530 -> 1.0388`, `fp50 0.0628 -> 0.0536`, `score -0.9973 -> -0.9202`), and capping `refit-final` to `40` epochs cut Kaggle runtime by **5.2 min** (`30.2 -> 24.9 min`) with cleaner `JVX9` parity (`1.19e-07`).
- **Restore Lens #21 (`opt_rope_leg_diff = avg31(z_ch19 - z_ch18)`):** Zero-leakage AUROC on all 156 non-holdout PF videos proved `avg31(z_ch19 - z_ch18)` (`AUROC 0.7909`, Cohen's `d = -1.031`) outperforms `stance_w_mu` alone (`AUROC 0.7843`, `d = -0.984`) because `ch19` is lower on jump rope (`d = -0.984`) while `ch18` is higher (`d = +0.347`), constructively reinforcing both signs. Replacing Lens #21 caused `exp-051A`'s `-0.48%` drop (`72.91% -> 72.42%`, `290` NegFP).
- **Keep `shuffle_veto = 5.5 @ 0.35`:** Softening `shuffle_veto` to `3.5 @ 0.45` (`exp-051B`: `72.10%` Strict, `297` NegFP) leaked `+7` NegFP and failed to rescue `VID_20261128_045635_193.mp4` (`0/86`), which is a 90-degree lateral side-profile video where far elbow/wrist confidence collapses (`0.07-0.11`) and the backbone itself outputs `p3_mu = 0.00` (untouched by `shuffle_veto`).
- **Wave 18 Priority:** Expand the Pure Freestyle negative dataset with verified solo high-impact non-rope clips (Jumping Jacks, Criss-Cross Jacks, High Knees, Butt Kicks, Jump Squats) extracted via mobile-safe Colab (`colab_extract_new_negatives.py`) before launching `exp-052A/B`.

## 15. Stage 4 Scaling (`exp-053`..`exp-057`), 6-Stage Kaggle Dataset Harvest & `JGT-v13` Quarantine Rescue (2026-12-14..15)
- **Core-170 & Stage 4 Distillation Progression (`exp-053` -> `exp-057b`):**
  - `exp-053` (`45afd40`) restored Lens #21 and `hard_neg_mult=2.8`; `exp-054` (`f3cc97f`..`60250f8`) wired `JGT-v12.1A` 30 Hz distillation (`JGT_PEAK_MASS=3.10`, 12-ep warmup ramp) and `neg_lse` burst suppression.
  - `exp-055a/b` (`94b4e6d`, 170 Core Pure Freestyle + 13 verified positives) jumped from `72.91%` (152-vid) to **`76.62%` / `76.58%` UB StrictAcc** with `284` / `249` NegFP.
  - `exp-056` (`8180ed0`) fixed dot-stem JGT matching (`99/99`), added absent `amask` sentinel guard, and vectorized `neg_lse`.
  - `exp-057b` (`1,623` 3-Tier Extra Train, `extra_neg_ratio=0.65`, `neg_lse=0.15`) achieved `76.4269%` UB StrictAcc, `83.086%` VolAcc, and slashed **NegFP by `-52.5%` (`284 -> 135`)**, revealing that 8 rhythmic-bounce villains caused `113/135 (83.7%)` of remaining FPs.
- **6-Stage 0%-GPU Kaggle CPU Dataset Harvest & `JGT-v13` Referee 1 Pipeline (All Private on Kaggle/Drive, Zero Repo Bloat):**
  1. **Core Snapshot (`iganramdani/jumpvex-core-dataset-cpu`):** `430` files (`195.16 MB`, `testzip()` verified).
  2. **3-Tier Raw Merge (`iganramdani/jumpvex-merge-3-tier-extra-train-cpu`):** `2,713` clips (`707.94 MB`: `188` Tier 3A Gold `JumpScore` + `1,227` Tier 3B Silver + `1,298` Tier 3C Pure Hard Neg `GT=0`).
  3. **2-Referee Auto-Label (`iganramdani/jumpvex-autolabel-tier3b-gpu`):** `1,623` clean clips (`188` Gold `w=1.0`, `137` Silver `w=0.6`, `1,298` Hard Neg `w=1.0`) + `1,090` quarantined. Uncovered short-clip domain shortcut (`AUROC 0.9999`, `Blind Countix MAE 10.278`), fixed in `JGT-v13` via uniform `5-10s` (`150-300f`) random window cropping. Also locked DSP guardrail: First Prominent Peak (`r >= 0.85 * max`, smallest lag) instead of plain `argmax` in `extract_cadence_prior_30hz`.
  4. **0%-GPU JVF8 24-Ch Pre-Extractor (`iganramdani/jumpvex-preextract-3tier-jvf8-cpu`):** `1,623/1,623` clips (`89.83 MB`, `905,016` frames, `schema=2586920bb8dbc29e`).
  5. **5-Shard 20-Core CPU Quarantine Forensics (`iganramdani/jumpvex-qcpu-s0..s4`, `1.96 min`):** `1,090/1,090` (`30.73 MB`), `89.9%` (`980/1,090`) rescuable. Re-judged by **`JGT-v13` Referee 1** (Colab T4, 5-fold OOF **`AUROC=0.9971 | PosMAE=5.044 | NegFP(>1)=22/1,369`**) in `4.93 min` -> **`273` Rescued Pos (`213` High `w=0.80`, `60` Med `w=0.60`) + `623` Clean Neg (`<0.35`, `w=0.80`) + `194` Rejected**.
  6. **5-Shard 20-Core CPU Rhythmic-Bounce Hard Negatives (`iganramdani/jumpvex-hncpu-s0..s4`, `26.96 min`):** `305/305` pure `GT=0` clips (`594,457` frames, `5.57h` = `231` `pushupbench` + `74` `Qualcomm Exercise`), yielding `2,824` Full Arsenal Extra Train clips (`2,994` total with 170 Core).

## 16. Full Arsenal (`exp-058`) & Pure `JGT-v13` Forensic Autopsy (`exp-059`) (2026-12-15)
- **Full Arsenal 170-Video Pure Freestyle Benchmark (`exp-058`, `colab-t4-20261215-exp058`):**
  - Scaling Extra Train to `2,824` clips (`800/epoch`, `neg_ratio=0.65`) on proven `v20/h48` (`gate_bias_scale=0.0`, `neg_lse=0.15`, `hard_neg_mult=2.8`, 62.18 min on Colab T4) set a new 170-vid record: **`76.9406%` UB StrictAcc**, `82.4201%` VolAcc, `total_abs_err=1212`, and **`106` NegFP** (`-178` vs `exp-055a` `284`) at `thr=0.45`, with `FP<=5 Strict=20.99%` (`thr=0.85`) and `0-FP=0.00%` (`thr=0.95`).
- **`exp-059` Regression & 4-Link Forensic Root Cause Chain (Full-Skill Read-Only Audit, 0 Hold-Out Overlap):**
  - `exp-059` (`v21_glu/h96`, `gate_bias_scale=0.85`, `clip_gate_weight=0.55`, `neg_lse=0.25`, Pure `JGT-v13` Core 30Hz distillation `170` clips `PosMAE=5.15`) regressed to **`75.6469%` UB StrictAcc** (`-1.29%`), `80.175%` VolAcc, **`120` NegFP** (`+14`), `0-FP Strict=9.6842%` (`thr=0.80`), despite clean export parity (`JVX9 v1 in=24 out=19 blk=5 h=32`, `ONNX diff=1.79e-07`).
  - **Nuclear Bug #1 (`train_v20.py:1055-1056`, Missing `p3.detach()`):** `jgt_30hz_distillation_loss` computes `s_rate = (p0 * (0.35 + 0.65 * p3)) / 2.60` without detaching `p3`. Backpropagation carved a `-4.5` logit dip into `p3` directly at jump peaks (`Pearson r(p0, p3) = -0.8633`; valley `p3=0.982` vs peak `p3=0.750`), crushing `agg >= 0.80` from `71.04%` (`p0`) down to `11.11%` (`agg`). Counterfactual (`raw_p0` vs `agg`) lifted `StrictAcc @ 0.80` from `9.68%` to **`57.76%` (`+48.08%`)**.
  - **Critical Bug #2 (`train_v20.py:1977-1988`, Broken Fallback Selector):** `val_agg80` fell to `0.04-0.09 < 0.25` on `5/5` folds, triggering fallback `fb_key = (agg80, ckpt_score)` which ignored `val_loss` and `val_neg_fp50` and selected overfit terminal epochs (`64/65, 44/65, 61/65, 56/65, 65/65`).
  - **Critical Bug #3 (`train_v20.py:501-516`, Retired `v21_glu/h96` + `gate_bias_scale=0.85`):** Active `gate_bias_scale=0.85` suffered global `softmax(dim=1)` train-serve length mismatch (`T=192` train vs `T=1666` eval) and combined with `v21_glu/h96` overfitting. Both `v21_glu/h96` and `gate_bias_scale > 0` are permanently retired.
  - **Feature Separability & Structural Findings:** The Top-6 negative villains (`071856_406:27`, `112922_562:21`, `041057_815:14`, `batch_process.mp4:14`, `105456_950:10`, `111710_824:8` = `94/120 FP = 78.3%`) ARE strongly separable on 24-ch (`L21_opt_rope_leg_diff AUROC=0.9798`, `ch19_stanceW_mu AUROC=0.9512`), and `JGT-v13` crushed all 6 (`0.00-6.46`). Oracle zeroing all 6 leaves `26` pause/intro FPs inside positive videos (`055205_353:4`, `054122_000:3`) because `jgt_distill_amask_weight=0.0`. Three dead positives (`045635_193` GT=86 `z3=-9.89`, `065845_547` GT=62 `z3=-7.15`, `081546_748` GT=25 `z3=-4.42`) are killed by the backbone (not `shuffle_veto`). Extra Train tier weights (`ex_weights` `1.0/0.6/1.25`) are currently ignored inside loss functions.

## 17. Fast-Fail 2-Fold Autopsy (`exp-060a/b`): `JGT_PEAK_MASS=2.60` Cliff & Safe `p3` Protection (2026-12-16)
- **Fast-Fail 2-Fold Screening Worked as Designed (~29 min saved ~70% GPU quota):** Running Folds `0` & `1` (`68` val videos, `2,725` GT, `42` neg intervals) with Flight Recorder v2 caught a severe peak-compression regression immediately (`NO_GO_INVESTIGATE`; Gates A-E FAIL, Gate F PASS on both arms) before wasting a 5-fold run.
- **Root Cause #1 (Both Arms): `JGT_PEAK_MASS = 2.60` (`train_v20.py:879`) compresses `p0` once `p3.detach()` cures the `p3` notch.**
  - `p3.detach()` (`train_v20.py:1124`) completely cured `exp-059`'s `p3` peak-notch (`p3_peak` jumped `0.750 -> 0.9866`, `r(p0,p3)` flipped `-0.8633 -> +0.1914`).
  - However, with `p3` near `1.0`, dividing `p0 * (0.35 + 0.65 * p3.detach())` by `2.60` under `JGT-v13` (`sum/gt=0.965`, mean clip weight `1.255`) created an exact 1-epoch cliff at `ep=5 -> ep=6` (`val_pos_ratio: 0.88 -> 0.01` F0, `0.65 -> 0.01` F1), capping peak `p0` at `~0.73-0.78` (`val_agg80 = 0.253/0.208`). Natural peak+shoulder mass under `pos_weight=4.2` is `3.2-3.6`; `JGT_PEAK_MASS` is upgraded to **`3.40`** (and wired as configurable `jgt_peak_mass` in `train_v20.py` & configs).
- **Root Cause #2 (Arm B): `jgt_distill_amask_weight=0.25` + `pause_boundary_weight=0.25` dragged `p3_peak` down `0.987 -> 0.891` (`-13.9%` `agg@0.80`).**
  - Arm B's villain suppressor (`shuf_fp_boost=1.5`, `neg_lse=0.25 @ -2.75`, decoupled `extra_loss_weighting=true`) actually **beat Arm A** on `val_p0_80` (`0.3389` vs `0.2715` F0) and `raw_p0@0.80` (`46.41%` vs `43.50%` F0) while crushing Top-3 Villain FP to **`0/0/0`** and cutting 2-fold UB FP by `-44%` (`77 -> 43`).
  - Permanently retire `jgt_distill_amask_weight=0.25 + pause_boundary_weight=0.25` combined; in `exp-061b`, set `jgt_distill_amask_weight=0.0` and mild `pause_boundary_weight=0.05`.

## 18. Fast-Fail 2-Fold Autopsy (`exp-061a/b`): `JGT_PEAK_MASS=3.40` Breakthrough, Retiring `pause_boundary_weight > 0` & Balancing `nlse` (2026-12-16)
- **`JGT_PEAK_MASS = 3.40` (`8e3c8be`) Eliminated the `ep5->ep6` Peak Collapse:** `val_agg80` nearly doubled across all 4 folds (`0.253->0.456`, `0.208->0.431` Arm A; `0.220->0.401`, `0.131->0.325` Arm B), `4/4` folds passed `has_eligible_ckpt=True` (Gate C PASS: `ep 38/51`, `39/36`), UB StrictAcc jumped `+3.74%..+4.15%`, and `thr=0.85` StrictAcc exceeded `exp-058` by `>2x` (`44.59%` Arm A / `45.28%` `raw_p0` Arm B vs `20.99%`).
- **Permanently Retire `pause_boundary_weight > 0`:** Even `pause_boundary_weight = 0.05` bled through bidirectional BiGRU smoothing into active jump peaks, dragging `p3_peak` from `0.988` down to `0.936` and stealing **`-4.04%` at `thr=0.45` and `-10.75%` at `thr=0.85`**. Without that `p3` drag, Arm B's `raw_p0` (`76.15%` @ `0.45`, `45.28%` @ `0.85`) beat Arm A while cutting FP by `-33%` to `-50%` (`52` vs `78` @ `0.45`; `11` vs `22` @ `0.85`; Villain FP=`8` @ `0.85`).
- **Balance `neg_lse` Against `jgt_loss`:** Lifting `JGT_PEAK_MASS` spilled `+0.05..+0.07` onto shared-head villain logits (`val_neg_max 0.90-0.94`) because `hard_negative_lse_burst_loss`'s internal `0.25` factor kept effective `nlse` at `0.004-0.008` (`6x-11x` weaker than `jgt_loss=0.042-0.051`). In `exp-062b`, raise `neg_lse_weight: 0.25 -> 0.55` and tighten `neg_lse_margin: -2.75 -> -3.20` alongside `jgt_peak_mass: 3.40 -> 3.65` and `pause_boundary_weight: 0.0`.
