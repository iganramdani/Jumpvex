---
description: Analyze new critique, suggestion, or bug report against Jumpvex rules & DSP skill, draft Quick_Wins.md entry, and ask approval before editing.
---

# `/jumpvex-plan` — Roadmap Intake & Triage

Accepts `{{args}}` (new user critique, feature request, or bug report).

## Steps
1. Read `.agent/rules/01-jumpvex-core.md`, auto-load `<= 1` matching skill via the **Dynamic Auto Skill Router** in `.agent/rules/01-jumpvex-core.md`, and read `docs/Quick_Wins.md`.
2. Evaluate `{{args}}` against:
   - Zero-GC hot-path & Redmi Note 9 (`RealtimeFactor <= 0.80x`) constraints.
   - `33.3 ms` fixed temporal grid & `Camera2 LEGACY` safety.
   - Existing items and the **Rejected / Excluded** section in `docs/Quick_Wins.md`.
   - Check `.agent/MEMORY.md` for prior regressions/lessons before proposing new IDs.
3. Draft the proposed unique ID (`[AI-*]`, `[SIG-*]`, `[CAM-*]`, `[UI-*]`, or `[REPO-*]`), target Phase (`Fase 1..3`), dependency notes, and exact diff for `docs/Quick_Wins.md`.
4. **STOP and ask explicit user approval in Bahasa Indonesia** before modifying `docs/Quick_Wins.md`.
