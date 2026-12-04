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
1. **RED (Failing Test):** Write a targeted unit test asserting a real physical failure edge-case (no trivial assertions) and verify it fails.
2. **GREEN (Minimal Implementation):** Implement the minimal production code fix obeying Zero-GC hot-path rules and `33.3 ms` temporal grid continuity.
3. **AUDIT:** Run the `/jumpvex-audit` checklist on `git diff -U3`.
4. **VERIFY:** Run filtered Gradle/Python verification commands. Confirm `Tests > 0` and `PASS`. On failure, run `python3 .agent/scripts/evolve_engine.py --learn "<ID>: <lesson>"`. (Abort after 3 consecutive failed attempts, run `git checkout -- .` on unstable files, and report to user.)
5. **COMMIT:** Check `[x]` for the completed ID in `docs/Quick_Wins.md`, stage explicit file paths only, and commit:
   `feat(v19): [ID] concise summary`
   Only if a non-obvious trap was solved, run `python3 .agent/scripts/evolve_engine.py --learn "<ID>: <trap>"`; and, if the fix introduces a reusable hardware, DSP, schema, UI, or R8 invariant, run python3 .agent/scripts/evolve_engine.py --promote-skill <domain> "<ID>: <concise rule>".

## Gate 2 — Auto-Trigger Release
- When all `[ ]` items in `docs/Quick_Wins.md` are marked `[x]`, automatically invoke `/jumpvex-release`.

## Handover
End every response with the **3-Line Handover Status** in Bahasa Indonesia.
