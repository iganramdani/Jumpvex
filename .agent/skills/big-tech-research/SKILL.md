---
name: big-tech-research
description: 'Evidence-backed technical research, ML polishing/tuning, dataset scouting, architecture/API comparisons, and GitHub/paper audits using 3-tier adaptive routing (Quick Verify -> Targeted Research -> 2-3 Subagent Parallel Research Swarm). Enforces No-Snippet-Only full-page audits, multi-venue scanning, live/local empirical probes, regime parity, negative-results registries, and blindspot/flip-condition audits. Skip for trivial single-fact lookups.'
---
# Big-Tech Deep Research

Default evidence-backed research protocol for technical analysis, ML polishing/tuning, dataset scouting, architecture/API comparisons, and repository or paper audits. Separates verified primary evidence from inference, matches compute to task complexity, and prevents snippet illusions, citation hallucination, and domain mismatch.

## Non-Negotiable Invariants

1. **3-Tier Adaptive Routing (Match Effort to Complexity):**
   - **Tier 1 — Quick Verify** (single fact, version, API, or status check): Run 1 targeted search + 1 primary-source read or live probe in the main loop. Do NOT spawn subagents or load bundled references.
   - **Tier 2 — Targeted Research** (2–3 option comparison, single dataset/library/API viability check, focused systems/code audit): Run main-loop 2-venue full-page browse + 1 cheap live/local probe (or spawn 1 focused subagent for Red-Team/local audit). Load `references/verification-and-antipatterns.md` on demand.
   - **Tier 3 — Full Deep Research Swarm** (high-stakes architecture, ML/dataset strategy, multi-axis conflicting evidence, or explicit user request for deep research): Load both bundled references and execute all 5 Hard Gates with 2–3 disjoint parallel subagents.
2. **No-Snippet-Only & Citation Restraint:** Never recommend a method, equation, dataset, or API from search snippets or abstracts alone. Audit `>= 2` top primary sources in full (`browsing:browse`) and tag every claim: `Verified Local Empirical`, `Verified Live Empirical`, `Full-Page Verified`, `Snippet-Only`, or `Reasoned Inference`. Prefer **3–6 high-signal verified primary sources** over dozens of shallow links.
3. **Multi-Venue & Structural Counter-Query Mandate:** Scan **at least 2 distinct authoritative venues** (never arXiv or blogs alone) and run at least 1 explicit counter-query (`"limitations"`, `"failure"`, `"outperformed by"`, `"regression"`) before synthesizing.
4. **Regime Parity Check:** Always compare published/external conditions against the user's real constraints (scale, hardware/RAM/latency, modality/audio, schema, license, tooling) before adapting any technique or dataset.
5. **Cheap Local & Live Empirical Proof First:** Before recommending external assets, APIs, or expensive GPU/production runs, run read-only local audits (code/logs/dedup/CPU counterfactuals) and cheap live probes (HTTP `HEAD`/range check, archive header peek, CSV/schema inspect, CLI `--help`).
6. **Calibrated Confidence & Blindspot Audit:** Browsing inflates stated confidence; strip unwarranted absolutes, ban arbitrary `1–10` composite scores in tables, and close every Tier 2/3 synthesis with **Blindspots, Fragile Assumptions & Flip Conditions** plus the cheapest fast-fail test.

## Bundled References (Load On Demand)

- `references/swarm-playbooks.md`: 2–3 subagent adaptive staffing, disjoint mandates (`Primary Literature Scout`, `Adversarial Scale & Red-Team Auditor`, `Codebase & Empirical Prober`), `<= 500`-word handoff contracts, Evidence Precedence Hierarchy, and main-loop fallback.
- `references/verification-and-antipatterns.md`: 4-track multi-venue search & fetchable URL recipes (ML/Paper, Datasets, Android/Rust/Systems, Product/API/Policy), Universal Regime Parity Matrix, Research Anti-Patterns, and Gate 4–5 synthesis templates.

## 5-Gate Deep Research Router (Tier 3)

1. **Gate 1 — MECE Framing:** Decompose the problem into Mutually Exclusive, Collectively Exhaustive axes and state all hard constraints upfront (latency, RAM, schema, scale, imbalance, license, tooling).
2. **Gate 2 — Breadth-Then-Depth 3-Wave Investigation:** Execute Wave 1 (broad multi-venue scan), Wave 2 (full-page primary audit), and Wave 3 (adversarial red-team + regime counter-wave) via the parallel swarm (`references/swarm-playbooks.md`); stop deepening once marginal evidence gain saturates.
3. **Gate 3 — Local Codebase, Live Probe & Counterfactual Check:** Verify local contracts, existing dataset/repo overlap, live endpoint/asset viability, and cheap CPU counterfactuals on local logs/artifacts when present.
4. **Gate 4 — Measured Trade-Off Matrix & Negative-Results Registry:** Compare survivors using measured quantities (never synthetic 1–10 scores) and log disqualified candidates with exact failure reasons so dead ends are never re-tested.
5. **Gate 5 — Pyramid Synthesis, Traceability & Blindspots:** Lead with the concrete recommendation, back it with 3–5 evidence pillars (with explicit verification tags and a 1-to-1 Claim/Code-to-Source table when leading into code or pipeline decisions), and close with Blindspots & Flip Conditions.
