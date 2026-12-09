---
description: Audit recent Git changes against Jumpvex core/edge invariants using deterministic scripts and targeted diff review.
---

# `/jumpvex-audit` — Physics, GC & Hardware Audit

## Steps
1. Run `git diff --stat`, then inspect modified hunks via `git diff -U3 <file>`.
2. Run deterministic workers first (fix any reported lines):
   - `python3 .agent/scripts/check_zero_gc.py`
   - `python3 .agent/scripts/verify_schema_parity.py`
   - `python3 .agent/scripts/evolve_engine.py --status`
3. Verify full compliance of modified hunks against:
   - `01-jumpvex-core.md` (Zero-GC, `33.3 ms` grid, Helio G85 `<= 0.80x`, Train-Serve Parity, `RUST_PANIC_SAFE`, 16 KB ELF).
   - Auto-load `<= 1` matching skill via the **Dynamic Auto Skill Router** in `.agent/rules/01-jumpvex-core.md`.
   - Camera2 `LEGACY` Auto-AE fallback & `.agent/MEMORY.md` (lines 1–50) regression traps.
   - Promote any new invariant via `python3 .agent/scripts/evolve_engine.py --promote-skill auto "<ID>: <rule>"` before commit.
4. Report concisely in **Bahasa Indonesia** (`PASS` or exact `file:line` violations + minimal fix diff).
