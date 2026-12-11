---
description: Delegate disjoint tasks or read-only audits to any external AI worker (Codex, Claude Code, Cursor, Gemini CLI, etc.) via isolated Git branches, then verify and merge cleanly into main.
---

# `/jumpvex-worker` — Universal External AI Worker Delegation

Works with any external AI coding agent (Codex, Claude Code, Cursor, Windsurf, Copilot, Gemini CLI, etc.).

Accepts `{{args}}`:
- `brief <task>` — Generate a 1-click copyable **Technical English** prompt box for an external AI worker on an isolated branch `worker/<slug>`.
- `audit <scope>` — Generate a 1-click copyable **READ-ONLY** audit prompt box (zero edits/commits).
- `cek [branch]` — Fetch, inspect disjoint scope, verify gates, merge `origin/worker/<slug>` (or `origin/codex/<slug>`) into `main`, and deliver to `origin/main`.

## Rules (Coordinator vs External Worker)
1. **Coordinator owns:** `.agent/*` (`STATE.md`, `MEMORY.md`, `skills/*/SKILL.md`), `docs/Quick_Wins.md`, branch merging, publishing to `main`, and `evolve_engine.py` promotions.
2. **External AI Worker owns:** Only the assigned disjoint file scope on `worker/<slug>`. Workers never edit `.agent/*` or `docs/Quick_Wins.md`, and pass `--swarm-worker` to `verify_gradle.sh`.
3. **Sync First:** Before inspecting or editing, workers sync from `origin/main` (`git remote set-branches origin '*' && git fetch origin --prune && git checkout -B worker/<slug> origin/main`).

## Steps
- **`brief <task>`:** Read `.agent/STATE.md` and `git rev-parse --short HEAD`, pick a clean `worker/<slug>` branch and disjoint scope, and output a copyable Technical English prompt box with acceptance criteria, guardrails (`Zero-GC`, `RUST_PANIC_SAFE`, `Quick_Wins.md` Rejected/Excluded), and `git push -u origin worker/<slug>`.
- **`audit <scope>`:** Output a copyable Technical English `READ-ONLY` prompt box synced to `origin/main` with exact files/pillars to inspect.
- **`cek [branch]`:** Fetch the worker branch, verify disjoint scope (`git diff --stat main..origin/<branch>`), merge cleanly, run applicable verification checks (`check_zero_gc.py`, `verify_schema_parity.py`, unit tests), and deliver via direct `git push origin main` (or Termux `git bundle` if push is restricted). Promote reusable invariants via `evolve_engine.py` when warranted.

## Handover
End every work response with the **3-Line Handover Status** (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`) in Bahasa Indonesia.
