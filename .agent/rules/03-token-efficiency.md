# 03 — Token Efficiency Rules

## Surgical File & Diff Reading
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

## Filtered Terminal Output
Always filter terminal logs to preserve context tokens:
- **Gradle:**
  ```bash
  ./gradlew testDebugUnitTest --tests "com.jumpropeai.ai.*" --info | grep -E "(PASSED|FAILED|SKIPPED|tests completed|BUILD)" | tail -n 30
  ```
- **Python:**
  ```bash
  python3 training/vm_pipeline/export_and_verify.py --check 2>&1 | grep -E "(Error|Exception|PASS|FAIL|Accuracy|Parity)" -A 5 -B 2 | tail -n 35
  ```

## Terse Engineering Style
- Zero conversational filler.
- Show only function diffs when discussing code.
- Suggest opening a fresh chat thread after completing each full Phase.
