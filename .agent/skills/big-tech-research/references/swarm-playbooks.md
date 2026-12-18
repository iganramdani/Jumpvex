# Adaptive Parallel Research Swarm Playbooks

Use this playbook in **Tier 3 (Full Deep Research)** when a task decomposes into genuinely independent breadth-first facets (e.g., literature vs. red-team vs. local/live probing). Skip for Tier 1 (`Quick Verify`) and tightly coupled sequential debugging where a single focused agent outperforms multi-agent handoffs.

## Orchestration & Handoff Contracts

- **Adaptive Staffing (2–3 Subagents):** Spawn **3 disjoint read-only subagents** when external literature, adversarial red-teaming, and local/live empirical verification are all needed; spawn **2 subagents** when no local repo/probe is needed (or repurpose Subagent 3 purely into a Live Empirical Prober).
- **Runtime Fallback:** If `invoke_subagent` is unavailable, execute Waves 1–3 sequentially in the main loop preserving the same disjoint separation.
- **4-Field Delegation Contract:** Every subagent brief MUST specify: (1) exact objective & domain archetype (`ML`, `Dataset`, `Systems/Code`, or `Product/API`), (2) hard project constraints + today's date, (3) required compact return schema, and (4) strict non-overlapping scope (zero file writes, zero duplicate queries).
- **Anti-Context-Rot Return Cap (`<= 500` words):** Subagents MUST return compressed evidence tables/bullets (`claim | exact metric | canonical URL or file:line | verification tag`) — never raw multi-page prose dumps.
- **Preserve Raw Conflicts:** Subagents MUST pass conflicting figures, dates, or verdicts verbatim rather than smoothing them over in summary prose.
- **Evidence Precedence Hierarchy (Conflict Resolution):** When subagents disagree (e.g., Scout recommends a source that Red-Team or Prober falsifies), resolve strictly in this order:
  `Verified Local/Live Empirical` > `Full-Page Primary Source` > `Snippet-Only` > `Reasoned Inference`.
  Any candidate falsified by empirical/local evidence is auto-demoted to the Gate 4 Negative-Results Registry (or resolved via 1 targeted tie-breaker probe).

## Subagent 1: `Primary Literature Scout` (Wave 1 + Wave 2)

- **Mandate:** Discover and verify the strongest primary solutions across all MECE axes.
- **Required Actions:**
  1. Run Wave 1 broad breadth-first queries across **>= 2 distinct authoritative venues** matching the domain archetype (`references/verification-and-antipatterns.md`), then narrow depth-first on top leads.
  2. Run Wave 2 **Full-Page Primary Audit** via `browsing:browse` on `>= 2–3` top candidates using fetchable primary URLs.
  3. Extract exact mechanisms, equations/specs, ablation deltas, scale/format/licensing constraints, and canonical URLs.
- **Return:** Venues scanned, Full-Page audited URLs, and per-axis findings table (`<= 500` words) with explicit verification tags.

## Subagent 2: `Adversarial Scale & Red-Team Auditor` (Wave 3)

- **Mandate:** Dedicated devil's advocate hunting for failure modes, regressions, traps, hidden costs, and regime mismatches.
- **Required Actions:**
  1. Run structural counter-queries (`"<method/asset>" limitations OR failure OR regression OR "outperformed by" OR synthetic OR duplicate OR deprecated`), issue trackers, and negative-result studies.
  2. Audit `>= 2` primary counter-evidence sources in full text via `browsing:browse`.
  3. Execute the **Universal Regime Parity Check** comparing external claims against target reality; run a dedicated small-scale/edge-case counter-wave when sources only benchmark at large scale.
- **Return:** (a) **Negative-Results Registry** (disqualified candidates + exact failure data), (b) **Fragile Assumptions & Flip Conditions**, and (c) Source Verification Table (`<= 500` words).

## Subagent 3: `Codebase & Empirical Prober` (Gate 3)

- **Mandate:** Ground external findings against local codebase reality AND live empirical probes (strictly read-only on target repos).
- **Required Actions:**
  1. **Local Audit (when a repo/workspace exists):** Inspect source files, schemas, configs, gradient/API contracts, and existing local datasets/registries to guarantee 0% duplicate overlap and contract parity.
  2. **Cheap Counterfactuals (when logs/artifacts exist):** Run cheap CPU re-scoring or numerical checks on `.npz`/`.jsonl`/CSV artifacts before recommending expensive runs.
  3. **Live Empirical Probes (when external assets/APIs are proposed):** Run lightweight checks (HTTP `HEAD`/range status, archive header peek, CSV row/class count, CLI `--help`/version) to expose auth gates, missing streams, or CDN drops.
- **Return:** Exact `Verified Local Empirical` / `Verified Live Empirical` probe outputs + `File:Line or Endpoint | Current Behavior | Concrete Gap/Risk | Surgical Upgrade` table (`<= 500` words).
