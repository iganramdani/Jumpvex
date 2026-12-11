---
description: Flexible roadmap orchestrator for Jumpvex tasks (full phase, single ID, or ML experiment cycle).
---

# `/jumpvex` — Flexible Execution Orchestrator

Accepts optional `{{args}}` (next pending item, phase, single ID like `[AI-08]`, or execution keyword like `gas`/`eksekusi`).

## 1. Recon & Plan
1. Check `.agent/STATE.md`, `.agent/memory/TRAINING_LOG.md` (for AI tasks), `docs/Quick_Wins.md`, and `git status -s`.
2. Load the matching `.agent/skills/*/SKILL.md` file(s) needed for the touched domain(s).
3. Present a concise plan in **Bahasa Indonesia** (target files, tests/checks, expected impact).
   - If the user already approved this scope or used `gas`/`eksekusi`/`langsung`/`[USER APPROVED]`, proceed directly without re-asking.
   - Always stop and ask before destructive actions (`git reset --hard`, `git push --force`, file deletion, or roadmap reset).

## 2. Build, Audit & Verify (Environment-Aware)
1. Implement minimal, clean changes obeying `01-jumpvex-core.md` guardrails, adding targeted edge-case or regression tests where logic/physics/ML behavior changes.
2. Audit `git diff -U5` line by line (using `jumpvex-code-audit`).
3. Run all verification gates available in the current environment:
   - Python/ML: `py_compile`, `verify_governance_lock.py`, `eval_holdout.py --check-only`, `verify_schema_parity.py`, and runnable `unittest` suites (manually dry-run skipped torch/CUDA assertions if unavailable locally).
   - Android/Kotlin: `check_zero_gc.py` and `bash .agent/scripts/verify_gradle.sh "<filter>"` when Android SDK is available.
   - Kaggle logs: whenever a completed Kaggle run log is analyzed, run `flight_recorder.py` to update `training/experiments/runs/*.json` and `.agent/memory/TRAINING_LOG.md`.
4. After 3 consecutive failures of the same root cause, pause, preserve changes, and report diagnostics.
5. Record reusable lessons/invariants via `evolve_engine.py` when warranted, update `.agent/STATE.md` (and check `[x]` in `docs/Quick_Wins.md` only when all acceptance criteria pass), and commit with explicit file paths.
6. Deliver via direct `git push origin main` when available, or batch into ONE verified `git bundle` for Termux when push is restricted.

## Handover
End every work response with the **3-Line Handover Status** (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`) in Bahasa Indonesia.
