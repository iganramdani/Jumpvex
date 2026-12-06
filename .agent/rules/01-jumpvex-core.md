# 01 — Jumpvex Core Rules

## [CRITICAL / BLOCKING] Physics, Zero-GC & Safety Laws
- **Zero-GC Hot-Paths:** Zero allocations in 30/60 FPS (`CameraX`) & 200 Hz (`AudioRecord`) loops; use pre-allocated `FloatArray`/`IntArray`. Validate via `python3 .agent/scripts/check_zero_gc.py`.
- **Hardware Baseline:** Universal `arm64-v8a` (baseline Redmi Note 9 Helio G85 + Tri-Cluster SoCs): Live `RealtimeFactor <= 0.80x`.
- **33.3 ms Grid Continuity:** Lock `JVX8`/`ONNX` to `33.3 ms` (30 FPS); linear-resample if `dt` deviates `> 20%`. Thermal (`>= THERMAL_STATUS_MODERATE`) throttles ONLY secondary UI (`10–15 Hz`) & non-critical `OpticalRopeTracker` polling — NEVER skip CameraX frames or break the `33.3 ms` grid.
- **Biomechanical & Native Guardrails:** Calibrated ankle lift `>= 1.5 cm` (`[SIG-04]`), refractory `>= 100 ms` (`<= 600 SPM`), `0` false jumps on standing twirl (`<= 1` non-workout), 50/60 Hz AC flicker (`[CAM-01]`), `OneEuroFilter` parity (`[SIG-01]`), 16 KB ELF alignment, `RUST_PANIC_SAFE` (see `05`).
- **Train-Serve Parity:** Mirror every Kotlin signal/feature transform in `training/vm_pipeline/extract_poses.py` or mark `Retrain Needed` in `.agent/STATE.md`. Validate via `python3 .agent/scripts/verify_schema_parity.py`.
- **Excluded Lock:** NEVER implement items in `docs/Quick_Wins.md` **Rejected / Excluded**.

## [CRITICAL / BLOCKING] Approvals & Git Security
- **HITL:** NEVER edit `docs/Quick_Wins.md` (except `[x]` on approved IDs) or production code without brief file/test plan + user approval.
- **Fast-Track:** `/jumpvex` without execution keyword -> keep Gate 1 approval. With `eksekusi`/`gas`/`langsung`/`[USER APPROVED]` -> execute active Phase (`TDD RED -> GREEN -> Audit -> Commit -> push`) directly.
- **Destructive Gate:** ALWAYS require approval for `git reset --hard`, `git push --force`, file deletion, or resetting `docs/Quick_Wins.md`.
- **Git Hygiene:** Run `git status -s` first. NEVER `git add .`/`-A` — stage explicit paths only. NEVER stage `.jks` (except tracked `app/jumpvex-oss.jks`), `keystore.properties`, `local.properties`, or raw media.

## [WORKFLOW] Session, Commit & Handover
- **Boot:** Read `.agent/STATE.md` (lines 1–50), then verify first `- [ ]` in `docs/Quick_Wins.md` (`Quick_Wins.md` overrides `STATE.md`).
- **Verify per ID:** Run `check_zero_gc.py`, `verify_schema_parity.py`, `verify_gradle.sh "<filter>"`.
- **Commit & Push:** On `Tests > 0` pass: check `[x]` in `docs/Quick_Wins.md`, update `.agent/STATE.md`, commit `feat(v19): [ID] concise summary`. Run `git pull --rebase origin main && git push origin main` once per Fast-Track phase (or on stop/error); on rebase conflict run `git rebase --abort` and ask user.
- **Language:** Chat/plans/handover in **Bahasa Indonesia**; code/commits/identifiers/UI strings in **International English**.
- **Handover (3 lines, Bahasa Indonesia):** (1) Last committed & pushed ID, (2) Next pending ID, (3) `origin/main` sync status.
