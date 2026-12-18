# VoltAgent Curated Audit, Security, and Debugging Patterns

Selected engineering patterns distilled from `VoltAgent/claude-code-skills` (security-vetted, adapted for Jumpvex QC Gates and read-only forensic audits).

## 1. Trail of Bits Audit Suite

- **`trailofbits/sharp-edges`:** Hunt APIs, flags, and config combinations that invite silent misuse (e.g., clamping order, float-first tuple tie traps, `w^2` double-weighting, legacy 20-ch `ch[19]` bleed). Prefer making invalid states unrepresentable or asserting early.
- **`trailofbits/variant-analysis`:** Never stop at fixing one instance of a real bug. Immediately grep and trace the entire codebase for every structural clone or sibling exit path of that bug pattern.
- **`trailofbits/differential-review`:** Read git history (`git log -p -n 3 <file>`) around modified hunks so a fix never accidentally reverts an earlier security, parity, or thermal guardrail.
- **`trailofbits/audit-context-building` & `static-analysis`:** Build a complete mental map of dataflows and invariants before judging a line; pair manual review with deterministic static checks (`qc_static_gate.py`, `verify_schema_parity.py`, `check_zero_gc.py`).
- **`trailofbits/ask-questions-if-underspecified`:** When a requirement or target file is genuinely ambiguous and costly to guess wrong, ask concise clarifying questions before editing.

## 2. Production Reality Review and Multi-Phase Verification

- **`gstack/review` & `gstack/cso` (`garrytan`) + `coderabbitai/code-review`:** Review diffs as a Staff Engineer asking: *"What bug passes unit tests and CI but breaks on a real Helio G85 4 GB RAM phone or mid-training on Colab?"* Check OWASP/STRIDE boundaries on untrusted media and binary parsers.
- **`cloudflare/security-audit-skill`:** Separate discovery from verification; every reported Critical/High finding must be independently reproducible from exact file and line proof.

## 3. Structured Debugging and Parallel Execution

- **`obra/superpowers` (`systematic-debugging`, `test-driven-development`, `subagent-driven-development`, `dispatching-parallel-agents`):** Isolate variables methodically when debugging, write/preserve strict regression tests before or alongside fixes, and enforce strictly disjoint file ownership across parallel subagents.
