# Jumpvex Global Teacher (JGT) — Engineering Lessons Learned

> Isolated knowledge base for the offline GPU **Jumpvex Global Teacher (JGT)** pipeline (`training/global_ai/`). Read before designing `JGT-v7+` experiments so resolved bugs and regressions are never replayed.

## 1. Kaggle GPU T4 x2 Infrastructure & API Invariants
- **CUDA 13 (`+cu130`) vs `onnxruntime-gpu`:** Standard `onnxruntime-gpu` wheels silently fall back to CPU on Kaggle CUDA 13. Always run heavy vision/pose/flow backbones in **Pure PyTorch CUDA FP16** (`YOLO11x-Pose`, `RAFT-Small`, `DINOv2`).
- **Zero Re-Extraction via `kernelDataSources`:** Store heavy per-video pose/flow caches permanently in a dedicated Kaggle kernel output (`iganramdani/jumpvex-global-teacher-v4`, 61/61 `YOLO11x-Pose` `.npz` extracted in 710s) and mount it via `kernelDataSources` so subsequent training waves load all features in ~43s.
- **Exact `slug == kebab(newTitle)` Parity:** Kaggle `/api/v1/kernels/push` returns `HTTP 409 Conflict` if `slug` does not match the kebab-case form of `newTitle` (e.g., `jumpvex-global-teacher-v6a-murni` <-> `Jumpvex Global Teacher v6a Murni`).
- **Machine Shape Lock:** Always set `"machineShape": "Gpu"` (`GPU T4 x2`) and use Dual-Slot A/B (`Slot A = Murni`, `Slot B = Brutal`) with 2x T4 parallel (`cuda:0` YOLO11x-Pose, `cuda:1` MediaPipe) and 15s live Termux polling.
- **Jupyter Cell Bytecode Verification:** `ast.parse()` does not catch top-level `nonlocal` errors inside notebook cells. Always validate every notebook cell with `compile(code, "<cell>", "exec")` before bundling.

## 2. Physics Prior & Loss Architecture Invariants
- **Never Replace Local 2s YIN + Sym-SSM Prior with Scalar Global `f0`:** In `JGT-v5A`, simplifying `v3`'s time-varying 2s `estimate_local_cadence_yin` + GPU `jury2_sym_ssm_v3` + `savgol_filter` derivatives + `zero-init` residual heads (`lr=8e-4`, `0.08 * delta^2`) caused a **-14.04% regression** (`89.99% -> 75.95%`). Always preserve the full `JGT-v3` physics core as the foundation.
- **Never Use `F.softplus(x)` as a Per-Frame Density Head:** `F.softplus(0) = 0.6931` adds a non-zero jump floor on every frame (`JGT-v4.2` collapsed to `0.00%`, `MAE ~496`). Always use multiplicative zero-init residual scaling: `prior * gate * torch.exp(delta)`.
- **Dual Reporting (Zero-Leakage + v3-Parity):** Always log BOTH **Zero-Leakage Final-Epoch OOF** (strictest scientific measure) and **v3-Parity Best-Epoch OOF** (apples-to-apples comparison against `JGT-v3 89.99%`).
- **Cross-Backbone Synergy Proven:** Even under `v5A`'s simplified prior, `YOLO11x-Pose` outperformed `MediaPipe` (`75.32%` vs `74.83%`, `+18.4` jumps better on fast Boxer/Shuffle `040328_280`), and the **50/50 Cross-Backbone Ensemble** beat both individual backbones (`75.95%`).

## 3. Known Hardest Video Archetypes (Target List for v6-v7)
- **Fast 3 Hz Boxer / Shuffle Footwork:** `VID_20261123_040449_013`, `VID_20261123_040328_280` (low hip amplitude, alternating ankle peaks).
- **Feet-Planted Side Swings:** `VID_20261122_052613_168` (GT=30; wrist swings without true jump lift).
- **Tutorial / Walk / Outro Segments:** `VID_20261122_055205_353`, `VID_20261122_054519_197` (requires Hard-Negative Activity Gate calibration + future `DINOv2` visual context).
