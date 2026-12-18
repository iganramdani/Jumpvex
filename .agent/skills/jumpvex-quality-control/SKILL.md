---
name: jumpvex-quality-control
description: Enforce Big-Tech Continuous Quality Control, zero-regression engineering, pre-commit line-by-line code audits, read-only "Audit To The Bone" 5-layer forensic sweeps, industrial bug hunting (mutation-guided catching tests, metamorphic/differential ML/DSP testing, cross-language contract checks, path-feasibility anti-FP triage, variant seeding, boundary fuzzing), Trail of Bits sharp-edges/variant-analysis/differential-review, and end-to-end CI release gating across Jumpvex (Kotlin/Compose, Rust/JNI, Python/PyTorch/ONNX, shell/YAML). Use whenever editing, fixing, refactoring, reviewing, or shipping code, orchestrating parallel subagents, preparing git bundles, or when the user asks for "Quality Control", "QC Advance", "Audit To The Bone", "audit brutal", "audit forensik", "bedah sampai ke tulang", "bug hunting", "hunting bug", "cari bug", or "zero regression".
---
# Jumpvex Quality Control and Forensic Audit Hub

Unified Big-Tech Continuous Quality Control (QC), industrial bug hunting, and forensic audit hub combining the Six-Gate Zero-Regression Lifecycle, Pre-Commit Line-by-Line Code Audit, Read-Only "Audit To The Bone" 5-Layer Sweeps, Mode D Industrial Bug Hunting, and Trail of Bits / Staff-Engineer review patterns (`sharp-edges`, `variant-analysis`, `differential-review`).

## Bundled References and Scripts (Load On Demand)

- `scripts/qc_static_gate.py`: Deterministic static QC gate for modified Kotlin/Java/Rust files (duplicate annotations, balanced delimiters, non-ASCII/emoji guard, legacy 20-ch hardcodes, debug leftovers, forbidden prefixes).
- `references/line-by-line-audit.md`: Pre-commit line-by-line diff audit checklist for Python, PyTorch/CUDA/ONNX numerical safety, Zero-GC/concurrency, atomic binary/file I/O, shell/CI, and CLI/key parity.
- `references/audit-to-the-bone.md`: Strictly read-only, line-level-proof 5-layer forensic audit protocol ("Audit To The Bone" / "audit brutal") with wave decomposition, paired lifecycle symmetry, and severity triage.
- `references/industrial-bug-hunting.md`: Evidence-backed Mode D industrial bug-hunting playbook (Tricorder/LLM4PFA `< 10%` FP path-feasibility gate, Meta ACH concern-targeted mutation & catching tests, ISSTA 2026 metamorphic/differential ML/DSP relations, Phoenix cross-language tensor/JNI/sidecar seam audits, and Big Sleep/OSS-Fuzz variant seeding & boundary fuzzing).

## Choose Your Mode

- **Mode A - Shipping / Editing / Pre-Commit (Default):** Run Gates 1 through 6 below plus `references/line-by-line-audit.md` on `git diff -U5` before every commit or git bundle.
- **Mode B - "Audit To The Bone" / Read-Only Forensic Audit:** Strictly read-only (zero source edits). Load and follow `references/audit-to-the-bone.md` verbatim across the target system layers.
- **Mode C - Post-CI Production Reality Check (Staff-Engineer Lens):** Ask what bugs can pass automated unit tests/CI yet fail on a real Redmi Note 9 (Helio G85, 4 GB RAM, thermal throttling, background/resume, missing assets, or noisy live data).
- **Mode D - Industrial Bug Hunting (Proactive Defect Discovery):** Load `references/industrial-bug-hunting.md` to hunt deep, silent, or cross-language bugs using concern-targeted mutation/catching tests, metamorphic ML/DSP invariance, cross-language boundary audits, variant seeding, and boundary fuzzing, gated by strict path-feasibility & concrete-witness proof (`< 10%` effective FP discipline).

## Six-Gate Quality Control Lifecycle

### Gate 1: Contract-First Pre-Edit Verification & Sharp-Edges Check

- Search all callers and unit tests referencing every target symbol before editing (`grep -rn "<Symbol>" app/src/test/ app/src/main/`).
- Read exact unit-test assertions before altering math, signs, thresholds, or state transitions.
- **Sharp-Edges Check (Trail of Bits):** Inspect error-prone APIs, parameter combinations, clamping orders, or default flags where a caller or config can silently misuse a feature (e.g., `coerceIn` order, float-first tuple traps, `w^2` double-weighting, or legacy 20-ch `ch[19]` bleed).
- Verify blast-radius isolation so locked evaluation files and parallel training configs remain untouched.

### Gate 2: Cross-Layer Ripple-Effect & Variant Analysis

- **5-Layer Sweep:** Whenever a shared invariant changes, sweep Sensors -> Front Bridge -> Core AI/Rust -> Back Bridge -> UI/Export plus unit tests and Python parity scripts (`FeatureFrame.NUM_CHANNELS`, signal scales, mirroring/rotation, lifecycle teardown symmetry).
- **Variant Analysis (Trail of Bits):** Whenever you uncover a real bug (race condition, missing guard, wrong key name, leaked resource), immediately search the entire codebase for every sibling clone or variant of that same bug pattern and fix or log all of them together.

### Gate 3: Multi-Subagent Zero-Overlap Orchestration

- Partition files into strictly disjoint ownership sets (3 to 5 subagents max; zero overlapping write paths).
- Keep shared governance files, trackers, and `git add`/`git commit` exclusively in the lead coordinator.
- Forward `skills: ["user:jumpvex-quality-control", ...]` plus exact test contracts; inspect the combined `git diff` centrally rather than trusting subagent summaries alone.

### Gate 4: Deterministic Static Gates & Differential Review

Run all applicable local gates before committing:

```bash
python3 .agent/skills/jumpvex-quality-control/scripts/qc_static_gate.py
python3 .agent/scripts/verify_schema_parity.py
python3 .agent/scripts/check_zero_gc.py
python3 training/vm_pipeline/verify_governance_lock.py
python3 training/vm_pipeline/eval_holdout.py --check-only
```

- **Differential Review (Trail of Bits):** Run `git diff -U5` and load `references/line-by-line-audit.md` to audit every `+`/`-` hunk in context (indentation, CUDA device/NaN safety, Zero-GC hot loops, atomic I/O, CLI/JSON key parity, and git-history regressions).
- Confirm `git status -s` contains only intended files and zero unintended edits to locked evaluation files.

### Gate 5: Anti-Cheat Test Integrity Policy

- Never delete, `@Ignore`, or loosen assertions just to turn CI green.
- Only update a test when the production contract was intentionally upgraded and the new assertion strictly verifies the upgraded contract.

### Gate 6: End-to-End CI & Real-Device Verification

- Deliver one verified git bundle (`git bundle verify` reports `is okay`) with explicit staged paths and a single-line sync command.
- Treat changes as pending verification until GitHub Actions (`Jumpvex Agent & Parity Gates` and `Jumpvex Android CI & Release`) reports `success`; on failure, inspect `gh run view <run_id> --log-failed | tail -n 80`.
- For hardware/UI changes, provide a 3-to-4-point real-device smoke test checklist for Redmi Note 9 (Helio G85, 4 GB RAM).

## Gotchas

- **Silent Clamping Order Bugs:** Clamping an intermediate Z-score before a wider downstream range silently halves scale; clamp only at final output.
- **Kotlin Smart-Cast Failure in Lambdas:** Nullable class properties do not smart-cast inside `runCatching { ... }`; bind a local `val` or use `?.`.
- **Operator Precedence with `.coerceIn(...)`:** Wrap `(a / b).coerceIn(min, max)` in parentheses so `.coerceIn` applies to the quotient, not `b`.
- **Pre-Existing Stale Tests:** Read the exact failing test line before blaming or reverting valid production hardening.
