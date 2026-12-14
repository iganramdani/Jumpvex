---
name: jumpvex-global-teacher
description: Build, train, audit, and evolve the Jumpvex Global Teacher (JGT) VAR-grade offline GPU Teacher AI on Kaggle GPU T4 x2 or Google Colab T4 for Pure Freestyle jump rope counting, isolated Flight Recorder logging, auto-labeling, label denoising, 10-Trick Freestyle VAR detection, and 30 Hz Teacher-Student distillation into Mobile AI (JVX9 / v9.0.0).
---
# Jumpvex Global Teacher (JGT)

Enforce zero-leakage multi-modal engineering, locked Kaggle `GPU T4 x2` Dual-Slot execution, isolated Global AI Flight Recorder governance, and Teacher-Student distillation into Mobile AI (`JVX9` -> `v9.0.0`).

## Steps

1. **Cloud GPU Only & Permanent Caches:** Run all MP4 decoding, pose/RAFT/DINOv2 extraction, and neural training on Kaggle `GPU T4 x2` (`machineShape="Gpu"`) or Google Colab T4. Mount `iganramdani/jumpvex-global-mp4-v4`, `iganramdani/jumpvex-global-sym108-cache` (symmetric 15 FPS 4-ch `raft_sym/*.npy` + 5 FPS 384-d `dino_sym/*.npy`, 61/61 pos + 39/47 neg; zero-leakage pose+STFT fallback for 8 missing `SaveInta` clips), and `iganramdani/jumpvex-global-teacher-v4` (`YOLO11x-Pose` `.npz`). Fail-fast assert `len(yolo_index) >= 55`, `len(raft_sym_index) >= 90`, `len(dino_sym_index) >= 90`.
2. **Locked Dual-Slot A/B & Slug Parity:** Slot A = `A_MURNI` (clean control), Slot B = `B_BRUTAL` (challenger). Lock `machineShape="Gpu"` (never switch to `NvidiaTeslaT4`/P100), use 10-second ghost-queue auto-heal, validate Kaggle HTTP 200 push errors + stale `"complete"` responses, and enforce exact `slug == kebab(newTitle)` parity.
3. **Preserve Physics Core & Thread Safety:** Preserve 2s local `estimate_local_cadence_yin`, GPU Sym-SSM, `savgol_filter` kinematics, STFT audio, and zero-init multiplicative residual scaling `prior * gate * torch.exp(delta)`. Never use `F.softplus(x)` as a density head or `intervals.csv` as full-video masks. Use thread-local RNG (`np.random.RandomState`, `torch.Generator`) during 2x T4 parallel training and `GroupKFold` for nested inner-CV calibration.
4. **Isolated Flight Recorder & 5-Stage Roadmap:** Record every run in `training/global_ai/runs/` via `flight_recorder_jgt.py` (never mix with Mobile AI `training/experiments/runs/`). Audit completed raw logs with a Full-Skill Subagent before architecture edits. Progress: Stage 1-2 (done) -> Stage 3 (`JGT-v12` 6 pillars + 10-Trick VAR + 30 Hz soft-label export) -> Stage 4 (30 Hz distillation into `train_v20.py` / `JVX9` -> `v9.0.0`) -> Stage 5 (`JGT-v13` flywheel).
