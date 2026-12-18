# Clean Code, Boundary Safety, and Surgical Refactoring

## 1. Anti-AI-Slop & Edit Discipline

- **No helper reinvention:** Search the repo for existing utilities before writing a new helper.
- **Coherent block-level edits:** Replace clean, self-contained logical blocks rather than fragile interleaved micro-edits; never leave lazy placeholder comments (`// ... existing code`).
- **No swallowed errors:** Handle failures explicitly at boundaries; never insert bare `except: pass`, empty `catch {}`, or silent fallbacks that mask real faults.
- **Deterministic style enforcement:** Match existing project conventions and rely on the repo's formatter/linter (`ruff`, `ktlint`, `rustfmt`, `eslint`/`prettier`) rather than spending effort reformatting untouched lines.

## 2. Cohesion, Code Smells & Atoms of Confusion

Replace arbitrary line-count ceilings (such as rigid `< 50` LOC rules) with structural clarity triggers:

- **When to split a function:** Split only when a function mixes abstraction levels, exceeds `2-3` nesting levels (flatten with early returns first), or owns multiple independent failure domains/reasons to change.
- **Concrete code smells to fix when touched:**
  - **Long parameter lists (`>= 6` args):** Group related inputs into a typed struct, data class, or config object.
  - **Boolean flag soup:** Replace multiple interacting booleans with an explicit enum or state machine.
  - **Deep nesting:** Use guard clauses and early returns.
  - **Primitive obsession:** Wrap domain-critical units/IDs when raw primitives risk silent mix-ups.
  - **Feature envy:** Move logic closer to the data structure it manipulates most.
- **Eliminate Atoms of Confusion:** Avoid constructs empirically shown to cause both human and LLM bugs—implicit truthiness/predicates, ambiguous operator precedence without parentheses, variable shadowing, and hidden side effects inside expressions.
- **Readable layout & comments:** Place public entrypoints before private helpers. Delete comments that restate *what* code does; keep comments strictly for non-obvious *why* (invariants, hardware quirks, ordering constraints).

## 3. Boundary Safety, Security & Resource Hygiene

Do not assume generated code is secure by default; check boundaries explicitly whenever handling untrusted input, external processes, files, or network I/O:

- **Injection & secrets:** Use parameterized SQL queries, avoid `subprocess(..., shell=True)`, quote shell variables (`"$VAR"`) with `set -euo pipefail`, sanitize/allowlist filesystem paths against traversal (`..`), and never hardcode tokens, keys, or credentials.
- **Explained static-analysis repair:** When fixing a linter/security alert, state the concrete root cause and exploit/failure mechanism before patching instead of silencing the warning blindly.
- **Resource & I/O safety:** Use context managers / `finally` / RAII for file, socket, and lock cleanup; write critical state atomically (`.tmp -> fsync -> atomic replace`); set explicit timeouts and bounded retries on network/subprocess calls.
- **Degenerate inputs:** Guard `None`/`null`, empty collections, zero divisors, `NaN`/`Inf`, and extreme lengths at public boundaries.

## 4. Surgical Refactoring & Flip Conditions

- **Baseline proof first:** Without a passing test or proportionate behavioral check, you are editing, not refactoring.
- **Separate structure from behavior:** Keep refactoring in its own reviewable step/commit, never mixed with new features or bug fixes.
- **When NOT to refactor (Flip Conditions):**
  - Do NOT split linear state machines, DSP/math inner loops, or declarative UI trees solely to hit a line-count target if splitting creates shallow wrapper indirection.
  - Do NOT refactor code that does not impede the current task, introduce speculative abstractions for hypothetical requirements, or micro-optimize without profiling evidence.
