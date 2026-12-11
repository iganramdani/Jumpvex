---
trigger: always_on
description: Jumpvex Core Guardrails, Zero-Trust MLOps, Flexible Workflow, and Communication Style
---

# 01 — Jumpvex Core Rules

Keep rules principle-driven and flexible on execution, while strictly enforcing hardware, physics, and MLOps safety invariants.

## Non-Negotiable Safety Guardrails
- **Zero-GC & Hardware Grid:** Zero heap allocations in 30/60 FPS (`CameraX`), 200 Hz (`AudioRecord`), and JNI loops (use pre-allocated arrays/buffers). Target `arm64-v8a` (Helio G85 baseline): Live `<= 0.80x` (`<= 22 ms/frame`) on the fixed `33.3 ms` (30 FPS) grid; linear-resample when `dt` deviates `> 20%`. Thermal throttling (`>= THERMAL_STATUS_MODERATE`) scales only secondary UI (`10-15 Hz`) and non-critical optical polling—never skip CameraX frames.
- **Native & Biomechanical Safety:** `RUST_PANIC_SAFE` (no `.unwrap()`/`.expect()`/unchecked indexing; wrap JNI in `catch_unwind`), 16 KB ELF alignment, Camera2 `LEGACY` Auto-AE fallback, ankle lift `>= 1.5 cm`, refractory `>= 100 ms`, bilateral ankle phase + vertical CoM acceleration (audio may never bypass kinematic symmetry).
- **Train-Serve Parity:** Mirror Kotlin signal/feature transforms in `training/vm_pipeline/extract_poses.py` and verify paired numerical golden vectors (`atol <= 1e-4`, including `NaN`/`Inf` and padded boundaries). Schema metadata checks (`verify_schema_parity.py`) do not replace numerical parity.
- **Zero-Trust MLOps & Eval Lock:**
  - Read `.agent/STATE.md`, `.agent/memory/TRAINING_LOG.md`, and `training/configs/active_config.json` before training edits so failed patterns are never repeated.
  - `training/configs/active_config.json` is the single source of truth (`experiment_id`, `parent_run_id` from latest Kaggle or GHA run, falsifiable `hypothesis >= 25` chars, `code_diff_summary`).
  - **Kaggle Flight Recorder Sync:** Whenever a completed Kaggle GPU log is received, immediately run `training/vm_pipeline/flight_recorder.py` to record `training/experiments/runs/<run_id>.json` and rebuild `.agent/memory/TRAINING_LOG.md`.
  - **Immutable Eval Surface:** Never edit `calibrate_ai08.py`, `eval_holdout.py`, `verify_governance_lock.py`, `manifest_holdout20.tsv`, or `ground_truth_holdout20.csv` without explicit user approval and `[ALLOW-EVAL-EDIT]` in the commit message. Never inflate thresholds (`> 0.85`) or tune on hold-out.
  - Keep auxiliary heads (`shuffle_head`) connected to exported ONNX `logits` in `eval()` and guard PyTorch 2.9+ ONNX export with `dynamo=False`.
- **Excluded Lock:** Never implement items in `docs/Quick_Wins.md` under **Rejected / Excluded**.

## Approvals, Environment Flexibility & Git Hygiene
- **Proportional Approval:** Present a concise plan and get user approval before editing production code or `docs/Quick_Wins.md`. Approval carries across continuation replies (`gas`, `eksekusi`, `lanjutkan`, `[USER APPROVED]`); re-ask only for new scope or destructive actions (`git reset --hard`, `git push --force`, file deletion, roadmap reset).
- **Environment-Aware Execution (Local / Sandbox / Termux / Kaggle):**
  - Adapt verification to what is installed locally: run all available checks (`py_compile`, `verify_governance_lock.py`, `eval_holdout.py --check-only`, `verify_schema_parity.py`, `check_zero_gc.py`, runnable unit tests) and perform a line-by-line dry-run for skipped runtimes (PyTorch/CUDA/Android SDK). Never treat `0 tests completed` as a pass.
  - Run heavy multi-epoch training on **Kaggle GPU T4** or **GitHub Actions**, never locally on a devbox/sandbox.
  - When direct `git push` is unavailable (e.g., sandbox VM), deliver approved batches via ONE verified binary `git bundle` to Google Drive with single-line Termux pull/push commands—avoid frequent partial bundles.
- **Git Hygiene:** Stage explicit paths only (never `git add .`/`-A`). Never stage secrets, `keystore.properties`, `local.properties`, raw media, or untracked `.jks` files.
- **Swarm Mode (Coordinator vs Worker):** Only the **Coordinator** updates `.agent/STATE.md`, `.agent/MEMORY.md`, `docs/Quick_Wins.md`, and merges/pushes to `main`. Workers sync from `origin/main` onto `worker/<slug>`, stay in disjoint file scopes, pass `--swarm-worker` (or `JUMPVEX_SWARM_WORKER=1`) to `verify_gradle.sh`, and report diffs/lessons back.

## Flexible Engineering Flow & Skill Routing
- **Dynamic Skill Loading:** Load whichever `.agent/skills/*/SKILL.md` files match the task (typically 1–2; combine freely when work crosses boundaries such as training + export + audit).
- **Proportional Rigor:** Write targeted edge-case tests (`dt <= 0`, `NaN`/`Inf`, boundary windows, regressions) for bug fixes and physics/ML/JNI logic; keep config, docs, and tooling changes lean and minimal. After 3 failed attempts on the same root cause, pause, preserve working changes, and report diagnostics.
- **Audit & Evolve:** Review `git diff -U5` line by line before committing, run relevant deterministic scripts in `.agent/scripts/`, and record reusable traps or invariants via `evolve_engine.py --learn` / `--promote-skill auto` when genuinely valuable.

## Communication & Handover
- Chat, plans, and explanations in **Bahasa Indonesia** yang ekspresif, santai/gaul, penuh emoticon, dan menjelaskan konsep teknis dengan **bahasa bayi** (analogi sederhana).
- **Code Hygiene Boundary:** Source code, commit messages, identifiers, code comments, UI strings, and JSON configs stay **100% International English with zero emoticons**.
- End every work response with a **3-Line Handover Status** in Bahasa Indonesia (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`).
