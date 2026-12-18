---
description: Audit recent Git changes against Jumpvex core/edge/MLOps invariants using deterministic scripts and line-by-line diff review.
---

# `/jumpvex-audit` — Flexible Code, Physics & MLOps Audit

## Steps
1. Run `git diff --stat` and inspect modified hunks with `git diff -U5`.
2. Run applicable deterministic checks for the touched area:
   - `python3 .agent/skills/jumpvex-quality-control/scripts/qc_static_gate.py` (static QC gate on modified Kotlin/Java/Rust)
   - `python3 .agent/scripts/check_zero_gc.py` (Android/Kotlin hot paths)
   - `python3 .agent/scripts/verify_schema_parity.py` (24-channel feature schema)
   - `python3 training/vm_pipeline/verify_governance_lock.py --base origin/main` & `eval_holdout.py --check-only` (ML/training edits)
   - `python3 .agent/scripts/evolve_engine.py --status` (when `.agent` skills/memory changed)
3. Review modified hunks against `01-jumpvex-core.md` and the relevant `.agent/skills/*/SKILL.md` file(s) (including `jumpvex-quality-control`, `coding-engineering`, and `jumpvex-code-audit`; check `.agent/memory/GELOMBANG_BUG.md` for active wave scope), manually dry-running any skipped runtime tests (PyTorch/CUDA/Android SDK).
4. Report concisely in **Bahasa Indonesia** (`PASS` or exact `file:line` issues + minimal fix), ending with the **3-Line Handover Status**.
