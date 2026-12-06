# 03 — Token Efficiency Rules

## [WORKFLOW] Lazy-Loading & Surgical Reads
- **Session Boot:** Read `.agent/STATE.md` & `.agent/MEMORY.md` lines `1–50` only; cross-check first `- [ ]` in `docs/Quick_Wins.md`.
- **Code Reads:** Locate symbols via `rg`/`grep`; read lines `1–60` + `±50` around target only. Never re-read unchanged files in context.
- **Git Diffs:** Run `git diff --stat` first, then `git diff -U3 <file>`.
- **Search Scope:** Restrict to `app/src/main/java/com/jumpropeai/`, `app/src/test/`, `training/vm_pipeline/`, `docs/Quick_Wins.md`. NEVER scan `build/`, `.gradle/`, or `training/dataset/`.

## [WORKFLOW] Deterministic Scripts (0-Token Workers)
Run scripts instead of manual inspection or verbose commands; fix reported lines on failure:
- `python3 .agent/scripts/check_zero_gc.py`
- `python3 .agent/scripts/verify_schema_parity.py`
- `bash .agent/scripts/verify_gradle.sh "<filter>"`
- `python3 training/vm_pipeline/export_and_verify.py --check 2>&1 | grep -E "(Error|Exception|PASS|FAIL|Accuracy|Parity)" -A 5 -B 2 | tail -n 35`

## [STYLE] Terse Output
- Zero filler; show function diffs only; suggest a fresh chat after each completed Phase.
