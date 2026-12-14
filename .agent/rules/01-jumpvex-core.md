---
trigger: always_on
description: Jumpvex Core Guardrails, Zero-Trust MLOps, Global Teacher Isolation, Flexible Workflow, and Communication Style
---

# 01 — Jumpvex Core Rules

Keep rules principle-driven and flexible on execution, while strictly enforcing hardware, physics, and MLOps safety invariants.

## Non-Negotiable Safety Guardrails
- **100% Pure Freestyle Pivot:** Permanently exclude IJRC/IJRU modes and the 8 IJRC sprint videos (`exclude_ijrc: true`; zero active IJRC code/UI in Android).
- **Watermark Zero-Touch:** NEVER modify `WorkoutCardRenderer.kt` or the visual layout of `WatermarkTemplate.JUMPVEX_SIGNATURE`.
- **Zero-GC & Hardware Grid:** Zero heap allocations in 30/60 FPS (`CameraX`), 200 Hz (`AudioRecord`), and JNI loops (use pre-allocated arrays/buffers). Target `arm64-v8a` (Helio G85 baseline): Live `<= 0.80x` (`<= 22 ms/frame`) on the fixed `33.3 ms` (30 FPS) grid; linear-resample when `dt` deviates `> 20%`. Thermal throttling (`>= THERMAL_STATUS_MODERATE`) scales only secondary UI (`10-15 Hz`) and non-critical optical polling—never skip CameraX frames.
- **Native & Biomechanical Safety:** `RUST_PANIC_SAFE` (no `.unwrap()`/`.expect()`/unchecked indexing; wrap JNI in `catch_unwind`), 16 KB ELF alignment, `cargo ndk` (space, never `cargo-ndk`), Camera2 `LEGACY` Auto-AE fallback, ankle lift `>= 1.5 cm`, refractory `>= 100 ms`, bilateral ankle phase + vertical CoM acceleration (audio may never bypass kinematic symmetry).
- **Train-Serve Parity & Release Gate (`v9.0.0` / `JVX9`):** Mirror Kotlin 24-ch `JVF8` transforms in `training/vm_pipeline/extract_poses.py` and verify paired numerical golden vectors (`atol <= 1e-4`, including `NaN`/`Inf` and padded boundaries). Current tagged APK `v8.3.2` (`versionCode = 51`) ships `JVX8` 20-ch; promoting Teacher-distilled `JVX9` 24-ch (`2586920bb8dbc29e`) + Fused 5-fold Studio ONNX to **`v9.0.0` (`versionCode = 52`)** is blocked until OOF (`>= 80.0%` Strict, `NegFP <= 5`), 26-video Hold-Out (`>= 85.0%` Strict, `NegFP <= 3`, `thresh <= 0.85`), and Helio G85 Live (`<= 0.80x`) pass.
- **Zero-Trust MLOps, Global Teacher Isolation & Eval Lock:**
  - Read `.agent/STATE.md`, `.agent/memory/TRAINING_LOG.md` (or `JGT_TRAINING_LOG.md`), and `active_config.json` before training edits so retired dead ends are never replayed.
  - **Mandatory Full-Skill Subagent:** Always delegate completed Kaggle/GHA training log audits to a dedicated Full-Skill Subagent before editing architecture or configs.
  - **Flight Recorder Isolation:** Sync Mobile AI runs via `training/vm_pipeline/flight_recorder.py` (`training/experiments/runs/` -> `TRAINING_LOG.md`) and Global Teacher (`JGT`) runs strictly via `training/global_ai/flight_recorder_jgt.py` (`training/global_ai/runs/` -> `JGT_TRAINING_LOG.md`). Never mix the two.
  - **Immutable Eval Surface:** Never edit `calibrate_ai08.py`, `eval_holdout.py`, `verify_governance_lock.py`, `manifest_holdout20.tsv`, or `ground_truth_holdout20.csv` without explicit user approval and `[ALLOW-EVAL-EDIT]` in the commit message. Never inflate thresholds (`> 0.85`) or tune on hold-out.
  - Keep active auxiliary heads connected to exported ONNX `logits` in `eval()` (unless explicitly disabled via `gate_bias_scale <= 0.0`) and guard PyTorch 2.9+ ONNX export with `dynamo=False`.
- **Excluded Lock:** Never implement items in `docs/Quick_Wins.md` under **Rejected / Excluded**.

## Approvals, Environment Flexibility & Git Hygiene
- **Proportional Approval:** Present a concise plan and get user approval before editing production code or `docs/Quick_Wins.md`. Approval carries across continuation replies (`gas`, `eksekusi`, `lanjutkan`, `[USER APPROVED]`); re-ask only for new scope or destructive actions (`git reset --hard`, `git push --force`, file deletion, roadmap reset).
- **Cloud GPU Lock & Environment-Aware Execution:**
  - **NEVER run heavy video/MediaPipe extraction or full multi-epoch training on the local sandbox VM** — always execute on **Kaggle `GPU T4 x2`** (`machineShape="Gpu"` locked, 10s ghost-queue auto-heal, Dual-Slot A=Murni / B=Experiment) or **Google Colab T4**.
  - Adapt verification to what is installed locally (`py_compile`, `verify_governance_lock.py`, `eval_holdout.py --check-only`, `verify_schema_parity.py`, `check_zero_gc.py`, runnable unit tests) and perform a line-by-line dry-run for skipped runtimes. Never treat `0 tests completed` as a pass.
  - When direct `git push` is unavailable, deliver approved batches via ONE verified binary `git bundle` (`<base>..main`) with single-line Termux pull/push commands.
- **Git Hygiene:** Stage explicit paths only (never `git add .`/`-A`). Never stage secrets, `keystore.properties`, `local.properties`, raw media, or untracked `.jks` files.
- **Swarm Mode (Coordinator vs Worker):** Only the **Coordinator** updates `.agent/STATE.md`, `.agent/MEMORY.md`, `docs/Quick_Wins.md`, and merges/pushes to `main`. Workers stay in disjoint file scopes and pass `--swarm-worker` to `verify_gradle.sh`.

## Flexible Engineering Flow & Skill Routing
- **Dynamic Skill Loading:** Load whichever `.agent/skills/*/SKILL.md` files match the task (typically 1–2; combine freely when work crosses boundaries).
- **Proportional Rigor:** Write targeted edge-case tests (`dt <= 0`, `NaN`/`Inf`, boundary windows, regressions) for bug fixes and physics/ML/JNI logic. After 3 failed attempts on the same root cause, pause, preserve working changes, and report diagnostics.
- **Audit & Evolve:** Review `git diff -U5` line by line before committing, run relevant deterministic scripts in `.agent/scripts/`, and record reusable traps or invariants via `evolve_engine.py --learn` / `--promote-skill auto` when genuinely valuable.

## Communication & Handover
- Chat, plans, and explanations in clear, casual **Bahasa Indonesia** (concise, grounded, peer tone).
- **Code Hygiene Boundary:** Source code, commit messages, identifiers, code comments, UI strings, and JSON configs stay **100% International English with zero emoticons**.
- End every work response with a **3-Line Handover Status** in Bahasa Indonesia (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`).
