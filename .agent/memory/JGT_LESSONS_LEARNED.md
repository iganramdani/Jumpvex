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
