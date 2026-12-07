---
description: Delegate disjoint tasks or read-only audits to an external AI worker (e.g., Codex) via isolated GitHub branches, then verify and merge cleanly into main.
---

# `/jumpvex-codex` — External AI Worker Delegation (Coordinator <-> Worker)

Accepts `{{args}}`:
- `brief <task>` — Generate a 1-click copyable **Technical English** execution prompt box for an external AI worker on an isolated branch `codex/<slug>`.
- `audit <scope>` — Generate a 1-click copyable **READ-ONLY** adversarial audit prompt box (zero file edits/commits).
- `cek [branch]` — Fetch, inspect disjoint scope, verify gates, merge `origin/codex/<slug>` into `main`, and push to `origin/main`.

## Rules (Coordinator vs External Worker)
1. **Coordinator (Antigravity) owns:** `.agent/*` (`STATE.md`, `MEMORY.md`, `skills/*/SKILL.md`), `docs/Quick_Wins.md`, branch merging, `git push origin main`, and `evolve_engine.py --promote-skill`.
2. **External Worker (Codex) owns:** Only the explicitly assigned disjoint file scope (e.g., `app/src/*`, `training/dataset/*`, or `training/vm_pipeline/*`) on its own branch `codex/<slug>`. Worker MUST NEVER edit `.agent/*` or `docs/Quick_Wins.md`, and MUST pass `--swarm-worker` to `verify_gradle.sh`.
3. **Single-Branch Clone Guard:** Always ensure `git remote set-branches origin '*'` before fetching worker branches.

## Steps

### A. `brief <task>` (Generate Worker Box)
1. Read `.agent/STATE.md` and `git rev-parse --short HEAD` to include accurate, up-to-date context and experiment history.
2. Pick a clean branch name `codex/<slug>` and strict disjoint scope.
3. Output a **1-click copyable `text` code block in Technical English** containing:
   - `[USER APPROVED] Role: Swarm Worker (Branch: codex/<slug>, Disjoint Scope: <paths>; NEVER edit .agent/* or docs/Quick_Wins.md).`
   - `git fetch origin && git checkout -B codex/<slug> origin/main`
   - Clear acceptance criteria, Zero-GC / `RUST_PANIC_SAFE` / `Quick_Wins.md` Rejected-Excluded guardrails, and required verification gates.
   - `git push -u origin codex/<slug>`

### B. `audit <scope>` (Generate Read-Only Audit Box)
1. Output a **1-click copyable `text` code block in Technical English** with `READ-ONLY — do NOT modify, commit, or push any files` and exact file/pillar targets.

### C. `cek [branch]` (Verify & Merge Worker Branch)
1. Run `git remote set-branches origin '*' && git fetch origin <branch>`.
2. Inspect `git log --oneline main..origin/<branch>` and `git diff --stat main..origin/<branch>` to confirm 100% disjoint scope (zero unauthorized edits to `.agent/*` or `docs/Quick_Wins.md`).
3. Merge (`git merge --ff-only origin/<branch>`, or `git merge --no-edit origin/<branch>` if `main` advanced in parallel on disjoint files).
4. Run deterministic checks (`check_zero_gc.py`, `verify_schema_parity.py`, and applicable unit tests).
5. Push to `origin/main` (`git push origin main`). If the worker introduced reusable invariants, promote them via `evolve_engine.py --promote-skill auto` and sync `.agent/STATE.md`.

## Handover
End every response with the **3-Line Handover Status** in Bahasa Indonesia.
