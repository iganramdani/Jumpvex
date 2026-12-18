# Incremental Build, Debugging, Testing & Verification

## 1. Blast-Radius-Gated Spec & Cross-Boundary Contracts

- **Gate spec depth by blast radius:**
  - `<= 2` files, localized bug/refactor, no API/schema/concurrency change -> skip formal spec and apply the minimal surgical fix directly.
  - `>= 3` files, ambiguous requirements, or public API/schema/concurrency change -> confirm (a) acceptance criteria, (b) boundary inputs/outputs/invariants, (c) error paths, and (d) explicit non-goals before coding.
- **Thin vertical slices:** Implement the smallest working end-to-end slice -> verify -> proceed. Prefer backward-compatible additions and rollback-friendly steps.
- **Cross-Boundary Contract Checklist:** Before and after editing any shared interface, `grep` all producers, consumers, and tests to verify exact alignment on:
  - Function signatures, parameter defaults, and return tuple/object arity.
  - CLI flags, environment variables, and JSON/wire/schema keys.
  - Serialization and type semantics (e.g., Python `isinstance(True, int) == True`, integer vs float precision, nullable fields).

## 2. Impact-Mapped 5-Step Debugging & Stale-Fixture Check

1. **Reproduce:** Capture the exact failing command, input, stack trace, or log line.
2. **Localize & Map Impact:** Trace data flow to the exact file, symbol, and state transition, and `grep` existing tests covering that symbol so fixes do not break sibling behavior.
3. **Reduce:** Isolate the minimal triggering input or condition.
4. **Fix:** Apply the smallest root-cause fix (never paper over symptoms).
5. **Guard:** Add or tighten a regression test, assertion, or static check.

- **Stale-Test / Fixture Check:** When an existing test fails unexpectedly, inspect the assertion, mock setup, and fixture data before changing code to prove whether the defect is in production code or an outdated test contract.

## 3. Regime-Aware Testing & Anti-Reward-Hacking

- **TDD (Red-Green-Refactor) — Use When:** Fixing bugs or building pure logic, parsers, math/DSP kernels, or API contracts with fast local test runners. Always map impacted existing tests first; blind procedural TDD without impact mapping increases regressions.
- **Flip Condition (Spike-then-Characterize) — Use When:** Prototyping exploratory UI layouts (e.g., Compose/React), running stochastic ML experiments, designing greenfield architecture with emerging interfaces, or working behind slow cross-compile toolchains. Build a thin vertical slice first, then lock invariants with contract/smoke tests.
- **Compositional & Error-Path Coverage:** Do not stop at isolated happy-path unit mocks; verify at least one end-to-end composed path and one error/invalid-input path to prevent feature-isolation gaps.
- **Structural Anti-Reward-Hacking:** Keep verifier scripts and golden fixtures immutable unless an explicit spec change is proven. Never hardcode test inputs, mock out the SUT's core logic, or inspect/copy hidden expected outputs into implementation branches.

## 4. Tiered Verification Ladder & Anti-Rationalization Table

1. **Fast Loop (During Iteration):** Run targeted syntax/type/unit checks (`pytest -k`, `cargo check`, single-class Gradle test, `tsc --noEmit`).
2. **Local Dependency Resolution:** If a lightweight CPU test/lint package is missing and installable cleanly in the sandbox/venv, install and run real tests locally instead of skipping.
3. **Final Gate (Once Before Handoff):** Run the broader relevant test/lint suite plus `git status -s` and `git diff -U5`.
4. **Honest Gaps Only:** Flag `"pending CI"` strictly for unavailable hardware/SDK runtimes (GPU/CUDA, Android SDK/NDK, private external services), naming the exact unverified check.

| Common Shortcut Excuse | Required Engineering Standard |
| --- | --- |
| "This change is trivial, no need to run tests." | Run the targeted check anyway; trivial edits cause the most avoidable regressions. |
| "I will write TDD tests blindly without checking existing tests." | Map impacted existing tests via `grep` first to prevent blind regressions. |
| "A lightweight local test package is missing, so I will mark it pending CI." | Install lightweight CPU dev/test deps locally when possible; reserve `"pending CI"` for unavailable hardware/SDKs. |
| "The whole file is messy, let me rewrite it." | Enforce minimality bias; fix only the scoped slice and separate optional cleanup. |
| "Let me loosen or mock this failing test so the build turns green." | Never silence or game tests; prove whether production code or a stale fixture is wrong first. |
