# Jumpvex Global Teacher (JGT) — Engineering Lessons Learned

> Isolated knowledge base for the offline GPU **Jumpvex Global Teacher (JGT)** pipeline (`training/global_ai/`). Read before designing `JGT-v12+` experiments so resolved bugs and regressions are never replayed.

## 1. Kaggle GPU T4 x2 Infrastructure & API Invariants
- **CUDA 13 (`+cu130`) vs `onnxruntime-gpu`:** Standard `onnxruntime-gpu` wheels silently fall back to CPU on Kaggle CUDA 13. Always run heavy vision/pose/flow backbones in **Pure PyTorch CUDA FP16** (`YOLO11x-Pose`, `RAFT-Small`, `DINOv2`).
- **Zero Re-Extraction via Permanent Caches:** Mount `iganramdani/jumpvex-global-teacher-v4` (`kernelDataSources`, 61/61 `YOLO11x-Pose` `.npz`), `iganramdani/jumpvex-global-mp4-v4` (`datasetDataSources`), and **`iganramdani/jumpvex-global-sym108-cache`** (`datasetDataSources`, 11.44 MB: symmetric 15 FPS 4-ch `raft_sym/*.npy` + 5 FPS 384-d `dino_sym/*.npy`, 61/61 pos + 39/47 neg). Always fail-fast assert `len(yolo_index) >= 55`, `len(raft_sym_index) >= 90`, and `len(dino_sym_index) >= 90`.
- **Exact `slug == kebab(newTitle)` Parity & HTTP 200 Push Guard:** Kaggle `/api/v1/kernels/push` returns `HTTP 409 Conflict` if `slug != kebab(newTitle)`, and returns HTTP 200 with `hasError: true` / `versionNumber: 0` when rejecting a push. Always validate push JSON and guard against stale `"complete"` statuses for the first 25s.
- **Machine Shape Lock & 10s Ghost-Queue Auto-Heal:** Always lock `"machineShape": "Gpu"` (`GPU T4 x2` only; never switch to `NvidiaTeslaT4`/P100) with a 10-second ghost-queue auto-heal timeout.
- **Thread-Safe 2x T4 Parallel RNG:** Never call global `np.random.seed()` / `torch.manual_seed()` unsynchronized inside `ThreadPoolExecutor(max_workers=2)`. Use thread-local `np.random.RandomState(seed)`, `torch.Generator(device=dev)`, and a lock around model init.
- **Jupyter Cell Bytecode Verification:** `ast.parse()` does not catch top-level `nonlocal` errors inside notebook cells. Always validate every cell with `compile(code, "<cell>", "exec")` before bundling.

## 2. Physics Prior, Zero-Leakage Stage-0 & Loss Invariants
- **Never Simplify Local 2s YIN + Sym-SSM Core:** Preserving 2s `estimate_local_cadence_yin` + GPU Sym-SSM + `savgol_filter` + STFT + zero-init multiplicative residual scaling (`prior * gate * torch.exp(delta)`) is mandatory (`JGT-v11A`: `92.61%` ZL / `93.01%` v3-Parity). Never use `F.softplus(x)` as a per-frame density head or `intervals.csv` as full-video masks.
- **Zero Missingness-Leakage on `sym108`:** 8 truncated `SaveInta.com_...` negative clips lack `sym108` files. Never feed a `has_sym108` indicator or cross-class imputation into Stage-0; train Model A (37-ch pose+STFT on all clips) + Model B (pose+RAFT+DINO+fold-local PCA on `sym108` clips with exact Bayes prior-odds shift) and score missing clips strictly via Model A.
- **GroupKFold Inner-CV & Full-Length Window Gate:** Use `GroupKFold(n_splits=3)` on `athlete_group` for nested inner-CV `tau_eff` calibration, and interpolate `stage0_win` to `len(r_np)` whenever YOLO11x and MediaPipe frame counts differ.
- **Dual Reporting:** Always log BOTH **Zero-Leakage Final-Epoch OOF** and **v3-Parity Best-Epoch OOF**, plus `NegFP(47)`, `NegFP(20)`, `PosRecall`, and `Stage-0 AUROC`.

## 3. Target Hardest Video Archetypes (`JGT-v12+`)
- **Fast 3 Hz / Mixed-Cadence Boxer & Shuffle Footwork:** `VID_20261123_040449_013`, `VID_20261123_040328_280` (solved via windowed `is_alt_harm(t)` + visibility-weighted cross-backbone fusion).
- **Feet-Planted Side Swings:** `VID_20261122_052613_168`, `VID_20261122_054519_197` (solved via side-view-immune, boxer-protected Planted-Foot Side-Swing Zero-Gate).
- **Tutorial / Walk / Outro Segments:** `VID_20261122_055205_353` (solved via tightened `amask` wrist-idle & edge walk-up trim).

## 4. JGT-v12 Forensic Proof & JGT-v12.1 Decoupling Rules (2026-12-14)
- **Sym108 Stage-0 Breakthrough Verified:** Adding symmetric BP-RAFT + DINOv2 lifted 5-fold OOF AUROC from `0.9477` to **`0.9710` (A) / `0.9714` (B)** and slashed `NegFP(47)` by 62%-65% (`598.9 -> 211.4` A; `417.7 -> 158.4` B) with `61/61` PosRecall and `0/8` SaveInta fallback leakage. Tightened `amask` delivered `+0.22%` net gain (`055205_353` error `18.6 -> 9.7`), and Vis-Weighted fusion beat 60/40 and 50/50 across all metrics.
- **Never Double-Stack Stage-0 Soft-Ramp x Window-Gate:** Wide/steep soft-ramp (`TAU_SOFT_HI=0.55/0.60`, `power=1.5/2.0`) stacked with `stage0_win` crushed low-`p0` positives (`VID_20261123_040328_280`: `92 -> 17.5` A / `3.1` B, costing `-7.75%/-9.45%` on Fold 3). Keep Slot A linear `[0.24, 0.36]` without window-gate stacking and Slot B `[0.27, 0.42]` (`power=1.25`) with window-gate only below `0.38`.
- **Protect TIER-1 & Distillation Targets:** Require `stage0_gate_pos >= 0.99` for `TIER-1` auto-accept (preventing Goodhart spread collapse on attenuated clips), restore full-clip `alt_t=1.0` lock when `is_alt_global == True` (recovers `+11.1` jumps on `040449_013`), and always export unattenuated `oof_rates_clean` into `jgt_v12_oof_30hz_distill.npz`.

## 5. JGT-v12.1 Verification & Stage 4 Distillation Verdict (2026-12-14)
- **JGT-v12.1A (`A_MURNI`, `d2c2ade`) Confirmed Active Stage-4 Teacher:** Recovered `+3.39%` over v12A to **`92.30%` ZL / `92.71%` v3P** (`61/61` PosRecall), set all-time records on **TIER-1 auto-accept (`34/61` @ `92.91%`, vs v11A `21/61` @ `92.28%`)** and **Stage-0 AUROC (`0.9717`; `v12.1B` `0.9721`)**, cut `NegFP(20)` by `-33.9%` vs v11A (`298.5 -> 197.3`), matched 10-Trick VAR volume at **`3,089 / 3,106` (`99.45%`)**, and exported clean unattenuated 30 Hz `oof_rates_clean` (`jgt_v12_oof_30hz_distill.npz`, `186.4 KB`).
- **1D Stage-0 `p0` Threshold Ceiling Proven (`JGT-v12.1B`):** `040328_280` (`p0 ~ 0.36`, `f7=0.547<0.65`, `f34=1.95<4.0`) overlaps 7/10 negative villains in `[0.282, 0.371]`. No 1D `p0` threshold sweep can push `NegFP(47) < 250` without attenuating `040328_280`; cleanly separating them requires **YOLO11x-Pose features inside Stage-0** (deferred to **Stage 5 `JGT-v13`**).
- **Stage 4 Distillation Immunity:** Because Mobile AI distillation masks strictly to the 61 positive clips (`oof_rates_clean`) while keeping exact `0` GT on all hard negatives, `JGT-v12.1A`'s `NegFP(47)` has zero effect on Student training -> **UNCONDITIONAL GO FOR STAGE 4 DISTILLATION (`JVX9` / `v9.0.0`)**.
