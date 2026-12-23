---
description: Delegate disjoint tasks or read-only audits to external AI workers (Antigravity Gemini 4 Neon Extra High, Carbon Extra, Codex, Claude Code) via isolated branches or mobile-friendly zip deliveries, then verify and merge cleanly into main.
---

# `/jumpvex-worker` — Universal External AI Worker Delegation

Works with Antigravity workers (**Gemini 4 Neon Extra High**, **Carbon Extra**) as well as Codex, Claude Code, Cursor, or Gemini CLI.

Accepts `{{args}}`:
- `brief <task>` — Generate a downloadable **Technical English `.txt` prompt** (mobile-friendly, no phone copy-paste walls) for a major cross-layer audit or breakthrough ML/physics task.
- `audit <scope>` — Generate a downloadable **READ-ONLY** audit prompt (zero edits/commits).
- `cek [branch|zip]` — Inspect disjoint scope or delivered `.zip` (`.patch` + `.txt` report), perform line-by-line audit, verify gates, merge into `main`, and deliver via Termux `git bundle`.

## Rules (Coordinator vs External Worker)
1. **Budget Discipline:** Reserve high-tier Antigravity shots (~8-9/week) strictly for major cross-layer audits or breakthrough ML/physics architecture (e.g., `JGT-v12`, Stage 4 Distillation -> `v9.0.0`), never routine tasks.
2. **Coordinator owns:** `.agent/*` (`STATE.md`, `MEMORY.md`, `skills/*/SKILL.md`), `docs/Quick_Wins.md`, branch merging, publishing to `main`, and `evolve_engine.py` promotions.
3. **External AI Worker owns:** Only the assigned disjoint file scope. Workers never edit `.agent/*`, `docs/Quick_Wins.md`, `WorkoutCardRenderer.kt`, or locked eval files.
4. **Isolated Worker Branch, Frequent Checkpoints & GitHub MCP First:**
   - Every worker or scoped wave MUST work on an isolated branch (`worker/<wave>`) created from `main` and push frequent checkpoints to that branch (NEVER push or merge directly to `main` without explicit user approval).
   - Use GitHub MCP directly for pure-text pushes, Draft PR creation, and CI status/log checks; reserve verified Termux `git bundle` deliveries strictly for binary payloads (`.onnx`, `.jvxmodel`) or when GitHub MCP is unavailable.
5. **Mobile-Friendly Bootstrap & Delivery Protocol:**
   - Include auto `git clone https://github.com/iganramdani/Jumpvex.git` in the prompt (worker may lack local repo or push auth).
   - If the worker cannot push directly, require a clean `.patch` + concise `.txt` verification report packed into **ONE single `.zip` file**, and cap worker chat replies to **max 5 lines**.

## Steps
- **`brief <task>`:** Read `.agent/STATE.md` and `git rev-parse --short HEAD`, define disjoint scope + verification gates, and output a downloadable `.txt` prompt file.
- **`audit <scope>`:** Output a downloadable `READ-ONLY` audit `.txt` prompt synced to `origin/main`.
- **`cek [branch|zip]`:** Extract/fetch worker output, audit every hunk line by line (`jumpvex-code-audit`), run all available verification gates (`compile`, `py_compile`, `verify_governance_lock.py`, `eval_holdout.py --check-only`, `verify_schema_parity.py`, `check_zero_gc.py`), harden any subtle flaws, and deliver ONE verified Termux `git bundle`.

## Handover
End every work response with the **3-Line Handover Status** (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`) in Bahasa Indonesia.
