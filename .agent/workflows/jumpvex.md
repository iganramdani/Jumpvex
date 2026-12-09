---
description: Unified smart orchestrator for Jumpvex Engine v20 roadmap execution (supports full run, specific Phase like "Fase 1", or single ID like "[SIG-02]").
---

# `/jumpvex` — Unified TDD Orchestrator

Accepts `{{args}}` (optional: empty = next pending Phase, `Fase 1..3`, or single ID like `[SIG-02]`).

## Gate 1 — Plan & Approval (Mandatory, with Explicit Fast-Track)
0. **Boot:** read `.agent/STATE.md` and run `python3 .agent/scripts/evolve_engine.py --context` (<= 20 lines).
1. Run `git status -s` to verify clean working tree.
2. Read `docs/Quick_Wins.md` and map target `[ ]` items from `{{args}}` in strict dependency order (never touch items in **Rejected / Excluded**).
3. Present a concise **File & Test Plan** in **Bahasa Indonesia** (target files, edge-case unit tests to write, expected impact).
4. **Approval vs. Fast-Track:**
   - **Continuation:** Reuse prior explicit approval for the same ID/scope on `lanjutkan` or `/jumpvex`; resume from recorded state without restarting approval. New scope and destructive actions require their own authorization.
   - **Default (no execution keyword and no existing approval, e.g., `/jumpvex` or `/jumpvex Fase 2`):** **STOP and ask explicit user approval** before writing or modifying any code.
   - **Fast-Track (explicit execution keyword: `/jumpvex eksekusi`, `/jumpvex gas`, `/jumpvex langsung`, or `[USER APPROVED]`):** Treat as pre-approved — skip the Gate 1 confirmation prompt and immediately start the Execution Loop (`TDD RED -> GREEN -> Audit -> Commit -> git push origin main`).
   - **Critical Destructive Actions:** ALWAYS stop and ask explicit approval before `git reset --hard`, `git push --force`, deleting files, or resetting `docs/Quick_Wins.md` during `/jumpvex-release`.

## Execution Loop (Per Target ID — Only After Approval)
For each approved ID:
1. **RED (Failing Test):** Write a targeted unit test asserting a real physical failure edge-case (no trivial assertions) and verify the intended assertion fails (not compilation/setup); use unittest/pytest/Cargo for Python/Rust, or JVM tests using `bash .agent/scripts/verify_gradle.sh --red "<test-filter>"` (never pollutes `MEMORY.md` on expected RED failures).
2. **GREEN (Minimal Implementation):** Implement the minimal production code fix obeying Zero-GC hot-path rules and `33.3 ms` temporal grid continuity.
3. **AUDIT:** Run the `/jumpvex-audit` checklist on `git diff -U3`.
4. **VERIFY:** Run filtered Gradle/Python verification commands (`bash .agent/scripts/verify_gradle.sh "<test-filter>"`). Confirm executed tests (`tests - skipped`) > 0 and `PASS`. Use Python unittest/pytest or Cargo directly for Python/Rust changes; the Gradle wrapper runs JVM tests only. Note: `verify_gradle.sh` automatically invokes `evolve_engine.py --learn` on unexpected failures; for Python/Rust failures, run `python3 .agent/scripts/evolve_engine.py --learn "<ID>: <lesson>"`. (After 3 failures of the same unresolved cause, stop that attempt and report diagnostics while preserving changes. Never perform blanket checkout/reset/restore. A rollback requires exact task-owned hunks, preservation of pre-existing edits, and destructive-action approval.)
5. **EVOLVE (Mandatory Before Commit):** If the ID introduces or hardens any reusable hardware, DSP, schema, privacy/security, UI/Media3, or R8/CI invariant, run `python3 .agent/scripts/evolve_engine.py --promote-skill auto "<ID>: <concise rule>"` (and `--learn "<ID>: <trap>"` if a non-obvious trap was solved).
6. **COMMIT:** Keep partial IDs unchecked; record progress in STATE.md. Check `[x]` only after every acceptance criterion passes for the completed ID in `docs/Quick_Wins.md`, explicitly stage all modified files INCLUDING updated `.agent/skills/<skill>/SKILL.md` and `.agent/MEMORY.md` in the same atomic commit, and commit:
   `feat(v20): [ID] concise summary`

## Gate 2 — Auto-Trigger Release
- When all `[ ]` items in `docs/Quick_Wins.md` are marked `[x]`, automatically invoke `/jumpvex-release`.

## Handover
End every response with the **3-Line Handover Status** in Bahasa Indonesia.
