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
