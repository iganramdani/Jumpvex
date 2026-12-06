---
description: Unified smart orchestrator for Jumpvex Engine v19 roadmap execution (supports full run, specific Phase like "Fase 1", or single ID like "[SIG-02]").
---

# `/jumpvex` — Unified TDD Orchestrator

Accepts `{{args}}` (optional: empty = next pending Phase, `Fase 1..3`, or single ID like `[SIG-02]`).

## Gate 1 — Plan & Approval (Mandatory, with Explicit Fast-Track)
0. **Boot:** read `.agent/STATE.md` and run `python3 .agent/scripts/evolve_engine.py --context` (<= 20 lines).
1. Run `git status -s` to verify clean working tree.
2. Read `docs/Quick_Wins.md` and map target `[ ]` items from `{{args}}` in strict dependency order (never touch items in **Rejected / Excluded**).
3. Present a concise **File & Test Plan** in **Bahasa Indonesia** (target files, edge-case unit tests to write, expected impact).
4. **Approval vs. Fast-Track:**
   - **Default (no execution keyword, e.g., `/jumpvex` or `/jumpvex Fase 2`):** **STOP and ask explicit user approval** before writing or modifying any code.
   - **Fast-Track (explicit execution keyword: `/jumpvex eksekusi`, `/jumpvex gas`, `/jumpvex langsung`, or `[USER APPROVED]`):** Treat as pre-approved — skip the Gate 1 confirmation prompt and immediately start the Execution Loop (`TDD RED -> GREEN -> Audit -> Commit -> git push origin main`).
   - **Critical Destructive Actions:** ALWAYS stop and ask explicit approval before `git reset --hard`, `git push --force`, deleting files, or resetting `docs/Quick_Wins.md` during `/jumpvex-release`.

## Execution Loop (Per Target ID — Only After Approval)
For each approved ID:
1. **RED (Failing Test):** Write a targeted unit test asserting a real physical failure edge-case (no trivial assertions) and verify it fails using `bash .agent/scripts/verify_gradle.sh --red "<test-filter>"` (never pollutes `MEMORY.md` on expected RED failures).
2. **GREEN (Minimal Implementation):** Implement the minimal production code fix obeying Zero-GC hot-path rules and `33.3 ms` temporal grid continuity.
3. **AUDIT:** Run the `/jumpvex-audit` checklist on `git diff -U3`.
4. **VERIFY:** Run filtered Gradle/Python verification commands (`bash .agent/scripts/verify_gradle.sh "<test-filter>"`). Confirm `Tests > 0` and `PASS`. Note: `verify_gradle.sh` automatically invokes `evolve_engine.py --learn` on unexpected failures; for Python/Rust failures, run `python3 .agent/scripts/evolve_engine.py --learn "<ID>: <lesson>"`. (Abort after 3 consecutive failed attempts, run `git checkout -- .` on unstable files, and report to user.)
5. **EVOLVE (Mandatory Before Commit):** If the ID introduces or hardens any reusable hardware, DSP, schema, privacy/security, UI/Media3, or R8/CI invariant, run `python3 .agent/scripts/evolve_engine.py --promote-skill auto "<ID>: <concise rule>"` (and `--learn "<ID>: <trap>"` if a non-obvious trap was solved).
6. **COMMIT:** Check `[x]` for the completed ID in `docs/Quick_Wins.md`, explicitly stage all modified files INCLUDING updated `.agent/skills/<skill>/SKILL.md` and `.agent/MEMORY.md` in the same atomic commit, and commit:
   `feat(v19): [ID] concise summary`

## Gate 2 — Auto-Trigger Release
- When all `[ ]` items in `docs/Quick_Wins.md` are marked `[x]`, automatically invoke `/jumpvex-release`.

## Handover
End every response with the **3-Line Handover Status** in Bahasa Indonesia.
