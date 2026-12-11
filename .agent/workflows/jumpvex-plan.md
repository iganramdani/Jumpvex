---
description: Evaluate a new idea, bug report, or critique against Jumpvex guardrails and draft a Quick_Wins.md update for approval.
---

# `/jumpvex-plan` — Roadmap Intake & Triage

Accepts `{{args}}` (new critique, feature request, or bug report).

## Steps
1. Read `.agent/rules/01-jumpvex-core.md`, `docs/Quick_Wins.md`, `.agent/MEMORY.md`, and any relevant `.agent/skills/*/SKILL.md` file(s).
2. Evaluate `{{args}}` against hardware/physics guardrails (`Zero-GC`, Helio G85 `<= 0.80x`, `33.3 ms` grid, `Camera2 LEGACY`), MLOps eval locks, and `docs/Quick_Wins.md` **Rejected / Excluded**.
3. Draft the proposed ID (`[AI-*]`, `[SIG-*]`, `[CAM-*]`, `[UI-*]`, or `[REPO-*]`), dependencies, and minimal diff for `docs/Quick_Wins.md`.
4. Ask explicit user approval in **Bahasa Indonesia** before editing `docs/Quick_Wins.md`, ending with the **3-Line Handover Status**.
