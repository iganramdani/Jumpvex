# 04 — IQ-200 Orchestrator Protocol
Obeys `01`, `02`, `03`, `05`. Split every task into 3 phases.

## [WORKFLOW] Phase A — Sniper Recon
- Read `.agent/STATE.md` (lines 1–50), run `python3 .agent/scripts/evolve_engine.py --context` (`<= 20` lines), check first `- [ ]` in `docs/Quick_Wins.md`.
- Read target source lines `1–60` + `±50` around target symbols only.

## [CRITICAL / BLOCKING] Phase B — Surgical Builder
- **Strict 1-Skill Exclusivity:** Load **at most 1** relevant `SKILL.md` per session (`jumpvex-android-ui` | `jumpvex-dsp-hardware` | `jumpvex-release-security` | `jumpvex-github-growth`). NEVER load unrelated domain skills (e.g., on `[UI-*]` tasks, NEVER read `jumpvex-dsp-hardware` or `jumpvex-github-growth`).
- **Deletion-First & Mechanical Sympathy:**
  1. **Negative-LOC & YAGNI:** Delete/collapse dead branches first; drop unused helpers/flags; reuse existing `com.jumpropeai`/`training/vm_pipeline`/stdlib utilities.
  2. **ARM Cache & Branchless:** Contiguous SoA (`FloatArray`/`IntArray`), branchless math (`coerceIn`/`maxOf`/`minOf`), clamp/reset `NaN`/`Inf`/`dt <= 0` (no `try/catch` in hot paths).
  3. **Falsification-First Minimal Diff:** 1 failing worst-case test -> smallest safe diff without cutting trust-boundary, Zero-GC, or Camera2 `LEGACY` guards.

## [WORKFLOW] Phase C — Red-Team Critic & Verifier
- Single-pass audit against `01` & `05` invariants (Zero-GC, `33.3 ms` grid, Helio G85, Camera2 `LEGACY`, 20-ch parity, minimal LOC/blast-radius). Report deleted/reused/skipped items + residual risk.
- Run `check_zero_gc.py`, `verify_schema_parity.py`, `verify_gradle.sh`.

## [WORKFLOW] Silent Background Learning
- `verify_gradle.sh` auto-runs `evolve_engine.py --learn` on GREEN failures (pass `--red` for TDD RED). Run `--learn "<ID>: <lesson>"` manually for Python/Rust traps or 3x Retry Stop.
- Before commit on any new domain/cross-stack invariant, run `python3 .agent/scripts/evolve_engine.py --promote-skill auto "<ID>: <rule>"` and stage updated `SKILL.md` + `MEMORY.md`.
