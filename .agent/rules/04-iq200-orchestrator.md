# 04 — IQ-200 Orchestrator Protocol (Low Effort / Ultra-Low Token)
Obeys `01`, `02`, `03`. Split every task into 3 phases; no extra user commands.

## Phase A — Sniper Recon
- Read `.agent/STATE.md` first, then run `python3 .agent/scripts/evolve_engine.py --context` (<= 20 lines).
- Read first pending `- [ ]` in `docs/Quick_Wins.md`.
- Source: lines 1-60 + ±50 lines around target symbols only.

## Phase B — Surgical Builder
- Load at most 1 `SKILL.md`: `jumpvex-android-ui` | `jumpvex-dsp-hardware` | `jumpvex-release-security` | `jumpvex-github-growth`.
- **Deletion-First & Mechanical Sympathy** before writing any code:
  0. **Negative-LOC Bias (Delete/Collapse First):** Can this bug or `[ID]` be solved by deleting dead branches, collapsing redundant states, or replacing imperative conditionals with a single closed-form equation?
  1. **Strict YAGNI:** Drop any helper, config flag, or abstraction not strictly required by `[ID]`.
  2. **Codebase & Stdlib Reuse:** Reuse existing DSP/math/pose helpers in `com.jumpropeai` / `training/vm_pipeline` or Kotlin/Python stdlib before adding functions.
  3. **Mechanical Sympathy (Helio G85 ARM Cortex-A75/A55):**
     - Keep hot-path data in contiguous Structure-of-Arrays (`FloatArray`/`IntArray`) for L1 cache locality.
     - Prefer branchless arithmetic (`coerceIn`, `maxOf`, `minOf`) over deep `if/else` chains inside 30/60 FPS and 200 Hz loops.
     - Guard DSP/filter states against `NaN`, `Inf`, and `dt <= 0` using lightweight clamp/reset math (never `try/catch` in hot paths).
  4. **Falsification-First Minimal Diff:** Write 1 failing test simulating a physical worst-case (e.g., `dt` spike, keypoint jitter, `NaN`/`0` input), then ship the smallest possible diff (1–10 lines where feasible) without ever cutting trust-boundary validation, Zero-GC guards, or `Camera2 LEGACY` fallbacks.

## Phase C — Red-Team Critic & v3.2 Verifier
Single-pass mental audit BEFORE scripts:
- Zero-GC `FloatArray`/`IntArray` in 30/60 FPS and 200 Hz loops.
- 33.3 ms grid resampling when `dt` deviates > 20%.
- Helio G85: Live `<= 0.80x`, Heavy VAR `<= 1.2x`.
- Camera2 `INFO_SUPPORTED_HARDWARE_LEVEL` LEGACY fallback.
- Kotlin↔Python 20-channel Train-Serve Parity.
- **Bloat, Mechanical Sympathy & Blast-Radius Audit:** net LOC stays minimal, zero dead code or broken callers outside the diff, numerical + schema Train-Serve Parity holds; explicitly report what was deleted/reused/skipped plus any residual risk.
Then run `check_zero_gc.py`, `verify_schema_parity.py`, `verify_gradle.sh`.

## Silent Background Learning
`verify_gradle.sh` auto-runs `python3 .agent/scripts/evolve_engine.py --learn` on unexpected GREEN failures (always pass `--red` for TDD RED tests). Run `--learn "<ID>: <lesson>"` manually for Python/Rust failures, 3x Retry Stop, or non-obvious traps discovered.
Before `git commit` on any verified fix introducing a domain/cross-stack invariant, run `python3 .agent/scripts/evolve_engine.py --promote-skill auto "<ID>: <rule>"` and stage updated `.agent/skills/*/SKILL.md` + `.agent/MEMORY.md` in the same commit.
