---
name: coding-engineering
description: Write, design, debug, and refactor clean, production-grade code across Kotlin, Python, Rust, TypeScript/JS, shell, and general software projects using evidence-backed senior-engineer workflows (minimality bias, impact-mapped localization, blast-radius-gated specs, anti-reward-hacking, security/dependency hygiene, tiered local verification, and pre-handoff diff audits). Use whenever implementing new features, fixing bugs, simplifying complex code, refactoring modules, writing unit tests, or designing software architecture.
---
# Coding Engineering

General-purpose software engineering workflow across Kotlin, Python, Rust, TypeScript/JS, and shell. Grounded in empirical coding-agent research to maximize correctness and maintainability while avoiding prompt bloat, over-engineering, and test gaming.

## Non-Negotiable Invariants (Apply First)

1. **Minimality Bias:** Produce the smallest surgical diff that solves the root cause. Touch only task-scoped files; never reformat or rewrite unrelated modules.
2. **Impact-Mapped Localization Before Editing:** Narrow hierarchically (`repo structure -> symbol definitions -> exact edit targets`) using targeted `rg`/`grep` and bounded reads (`<= 120` lines for large logs/data). Before editing, `grep` all callers and impacted existing tests so changes do not cause blind regressions.
3. **Blast-Radius-Gated Spec:** For ambiguous tasks, public API/schema/concurrency changes, or edits spanning `>= 3` files, pin down inputs, outputs, error paths, and non-goals before coding. Skip formal spec ceremony on localized `<= 2`-file fixes.
4. **Anti-Reward-Hacking & Test Integrity:** Never pass tests by hardcoding fixture inputs, mocking out the system under test (SUT), writing tautological assertions, or weakening/editing golden expectations without proving an intentional contract change.
5. **Zero Unverified APIs or Dependencies:** Verify every library method and flag against local code or docs before calling it. Verify every newly introduced third-party package against the project lockfile or official registry to prevent package hallucination (slopsquatting).
6. **Tiered Local Verification (No Lazy "Pending CI"):** Iterate with fast targeted checks (`pytest -k`, `cargo check`, single-class tests), then run the broader suite once before handoff. If a lightweight local dev/test dependency is missing and installable in the sandbox/venv, install and verify locally. Mark `"pending CI"` ONLY for genuinely unavailable hardware or SDKs (GPU/CUDA, Android SDK/NDK, private external services), stating the exact unverified gap.
7. **Pre-Handoff Diff Self-Audit:** Before finishing, inspect `git status -s` and `git diff -U5` hunk-by-hunk for unintended files, indentation/control-flow shifts, unapproved test modifications, and stray debug artifacts.

## Bundled References (Load On Demand)

- `references/clean-code-and-refactoring.md`: Anti-AI-slop guardrails, cohesion/code-smell/Atoms-of-Confusion triggers, boundary security & resource hygiene, and surgical refactoring flip conditions.
- `references/incremental-build-and-debug.md`: Cross-boundary contract checklist, impact-mapped 5-step debugging + stale-fixture checks, regime-aware testing (TDD vs Spike-then-Characterize), and the anti-rationalization table.

## Core Execution Loop

1. **Inspect & Scope:** Search existing helpers, callers, conventions (**project conventions win**), and impacted tests. Gate upfront spec depth by blast radius (`>= 3` files or contract changes vs `<= 2` files).
2. **Implement in Thin Vertical Slices:** Make coherent block-level edits one verifiable slice at a time. Delegate formatting to deterministic project linters/formatters (`ktlint`, `ruff`, `rustfmt`, `prettier`) instead of hand-formatting unrelated lines.
3. **Debug or Refactor by Regime:**
   - **Bugs:** Load `references/incremental-build-and-debug.md` (`Reproduce -> Localize & Map Impact -> Reduce -> Fix -> Guard`). Verify whether a failing test indicates a production bug or a stale fixture/threshold before changing either.
   - **Cleanup:** Load `references/clean-code-and-refactoring.md`. Separate structural refactoring from behavioral changes; respect flip conditions and skip speculative refactoring.
4. **Verify & Audit Diff:** Run the tiered verification ladder, check compositional/error paths (not only happy-path unit mocks), audit `git diff -U5`, and report exact command results honestly.

## Scope Boundary

This skill governs general multi-language software craft. Project-specific hardware budgets, ML/ONNX numerical gates, or repo-specific forensic audit workflows belong in dedicated project skills and should not be duplicated here.
