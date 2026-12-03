# 03 — Token Efficiency Rules

## Surgical File & Diff Reading
- **Single Source of Truth (Compact State Boot):** On every new chat thread, read `.agent/STATE.md` first for fast context, then cross-check the first pending `- [ ]` item in `docs/Quick_Wins.md` (`docs/Quick_Wins.md` always overrides `STATE.md` if manually edited).
- Use text search (`grep`/`rg`) to locate target functions, then read lines `1–60` (class properties) + `±50 lines` around the target function only.
- For Git inspections, run `git diff --stat` first and inspect specific files with `git diff -U3 <file>`.
- Never re-read files already in active context unless modified.

## Targeted Search Only
- Restrict searches strictly to:
  - `app/src/main/java/com/jumpropeai/`
  - `app/src/test/`
  - `training/vm_pipeline/`
  - `docs/Quick_Wins.md`
- NEVER scan `build/`, `.gradle/`, or binary datasets in `training/dataset/`.

## Filtered Terminal Output (v3.0 Deterministic Scripts)
Always use the v3.0 deterministic scripts instead of raw verbose commands:
- **Zero-GC Hot-Path Linter:** `python3 .agent/scripts/check_zero_gc.py`
- **Kotlin ↔ Python Schema Parity:** `python3 .agent/scripts/verify_schema_parity.py`
- **Gradle Unit Tests (<=15-line summary, fails on 0 tests):**
  ```bash
  bash .agent/scripts/verify_gradle.sh "com.jumpropeai.ai.*"
  ```
- **Python Export Verification:**
  ```bash
  python3 training/vm_pipeline/export_and_verify.py --check 2>&1 | grep -E "(Error|Exception|PASS|FAIL|Accuracy|Parity)" -A 5 -B 2 | tail -n 35
  ```

## Terse Engineering Style
- Zero conversational filler.
- Show only function diffs when discussing code.
- Suggest opening a fresh chat thread after completing each full Phase.
