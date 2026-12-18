# Verification Recipes, Regime Parity & Research Anti-Patterns

## 1. Domain-Routed Multi-Venue Search & Fetchable URL Recipes

Combine exact `"phrases"`, year bounds (`2024..2026`), and venue operators across **>= 2 venues**, excluding low-signal blogs (`-medium -towardsdatascience -"top 10"`):

- **ML / Academic Papers:** `site:openreview.net`, `site:proceedings.mlr.press`, `site:openaccess.thecvf.com`, `site:pmc.ncbi.nlm.nih.gov`, `site:arxiv.org`, `site:github.com`. Prefer direct PDF/article endpoints (`arxiv.org/pdf/*`, `openreview.net/pdf?id=...`, `pmc.ncbi.nlm.nih.gov/articles/...`) over fragile HTML mirrors.
- **Dataset Scouting:** `site:huggingface.co/datasets`, `site:kaggle.com/datasets`, `site:zenodo.org`, `site:github.com`, official dataset papers/datasheets. Always live-probe HTTP status, archive member paths, modality/audio streams, duration, and local overlap.
- **Android / Rust / Systems Engineering:** `site:developer.android.com`, `site:docs.rs`, `site:crates.io`, `site:github.com` (releases/issues), `site:datatracker.ietf.org`, official SDK/NDK/compiler changelogs.
- **Product / API / Policy:** Official vendor docs, pricing/rate-limit/changelog pages, open benchmarks, and primary statutory/regulatory texts.
- **Anti-Plateau Multi-Hop Querying (QREF / GEPA):** Keep every query batch constraint-preserving, anchored on concrete entities/aliases, and mutually orthogonal (never duplicate paraphrases); on Hop 2+, pivot to newly discovered entities/citations from Hop 1 and inspect unextracted sections of already-fetched primary pages before firing extra search rounds (diminishing returns after ~3 hops).
- **Honest Verification Tagging:** Never upgrade an unbrowsed or fetch-failed URL; tag explicitly as `Snippet-Only (Unverified Full Text)`. Reserve `Verified Live Empirical` strictly for directly executed probe outputs.

## 2. Universal Regime Parity Matrix

Before adapting any published method, dataset, library, or architecture, verify parity across all 5 dimensions:

1. **Scale & Volume:** Large benchmark ($N > 10^4$, enterprise traffic) vs. target regime ($N < 10^3$, solo-dev/mobile budget)?
2. **Distribution & Edge Cases:** Does it assume large balanced batches (`batch_size >= 256`), clean labels, or single-language repos that fail under small batches (`32–64`), severe class imbalance, noisy labels, or short/wild clips?
3. **Compatibility, Space & Modality:** Logit vs. probability space, `detach`/mask boundaries, required audio/pose streams, exact schema/ABI/16 KB page-size alignment?
4. **Licensing, Access & Local Overlap:** Commercial/NC license traps, auth-gated endpoints, synthetic/avatar contamination, or silent duplication against already-harvested/rejected local assets?
5. **Runtime, Memory & Tooling Reality:** Does it assume H100 clusters, unbounded RAM, Docker suites, or extra latency incompatible with target hardware (e.g., 4 GB RAM mobile, single Colab T4, 4-core Kaggle CPU, Termux)?

## 3. Research Anti-Patterns (Gotchas)

- **Snippet Illusion:** Abstracts omit stabilization tricks (warmup, temperature, EMA) and small-data failures; always audit Methods + Ablations + Limitations.
- **Docs-vs-Reality Mirage:** READMEs and data cards routinely claim open downloads, audio tracks, or real footage that are actually 403-gated, muted, or synthetic; run a cheap live probe before recommending.
- **Local-Overlap Blindness:** Recommending "new" datasets, libraries, or experiments already duplicated or previously rejected in local repos/logs/memory; always check local registries first.
- **Large-Dataset & Swarm Overkill:** Techniques dominating COCO/SWE-bench often regress in small/imbalanced regimes, and spawning 3 subagents on simple 1-hop tasks wastes ~15× tokens and introduces handoff loss.
- **Citation Volume & False-Precision Trap:** Dumping 30+ unverified URLs increases hallucination rate; ban arbitrary `1–10` composite rubric scores in tables.
- **Zero-Shortcut Verification:** Never defer runnable unit/numerical/probe checks (Python/shell/HTTP/cargo/gradle/pytest) when a lightweight local check can verify the claim in under a minute.

## 4. Required Synthesis Templates (Gates 4 & 5)

- **Measured Trade-Off Matrix (Gate 4):** Compare survivors using **measured primary quantities only** (latency ms, RAM MB, AUROC, clip count, token/CPU cost, or `Not Reported`) across Impact, Cost, Footprint, and Regression Risk.
- **Negative-Results Registry (Gate 4):** Table of `Rejected Candidate | Empirical Failure / Trap | Verification Tag` so dead ends are never re-tested.
- **1-to-1 Claim/Code-to-Source Traceability (Gate 5, for code or pipeline decisions):** Table of `Proposed Change / Asset | Mechanism or Probe Proof | Canonical URL / file:line + Verification Tag`.
- **Blindspots, Fragile Assumptions & Flip Conditions (Gate 5, mandatory):** Explicitly list (a) what remains `Snippet-Only`/unprobed, (b) fragile assumptions in production, (c) exact threshold where the recommendation flips, and (d) the cheapest fast-fail test.
