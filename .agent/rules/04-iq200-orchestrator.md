# 04 — IQ-200 Orchestrator Protocol (Low Effort / Ultra-Low Token)
Obeys `01`, `02`, `03`. Split every task into 3 phases; no extra user commands.

## Phase A — Sniper Recon
- Read `.agent/STATE.md` first, then run `python3 .agent/scripts/evolve_engine.py --context` (<= 20 lines).
- Read first pending `- [ ]` in `docs/Quick_Wins.md`.
- Source: lines 1-60 + ±50 lines around target symbols only.

## Phase B — Surgical Builder
- Load at most 1 `SKILL.md`: `jumpvex-android-ui` | `jumpvex-dsp-hardware` | `jumpvex-release-security`.
- TDD with physical failure edge-cases; minimal diffs.

## Phase C — Red-Team Critic & v3.2 Verifier
Single-pass mental audit BEFORE scripts:
- Zero-GC `FloatArray`/`IntArray` in 30/60 FPS and 200 Hz loops.
- 33.3 ms grid resampling when `dt` deviates > 20%.
- Helio G85: Live `<= 0.80x`, Heavy VAR `<= 1.2x`.
- Camera2 `INFO_SUPPORTED_HARDWARE_LEVEL` LEGACY fallback.
- Kotlin↔Python 20-channel Train-Serve Parity.
Then run `check_zero_gc.py`, `verify_schema_parity.py`, `verify_gradle.sh`.

## Silent Background Learning
Auto-run `python3 .agent/scripts/evolve_engine.py --learn` on: `verify_gradle.sh` failure, 3x Retry Stop, or completed ID.
Verified cross-stack fix passing all tests: `--promote-skill <domain>`.
