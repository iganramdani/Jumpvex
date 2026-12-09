---
description: Analyze user-provided .CSV or .ZIP Jumpvex telemetry to compute P95 pose_ms, RealtimeFactor, and top 5 worst anomaly timestamps in a <=10-line summary.
---

# `/jumpvex-doctor` — Compact Telemetry Diagnostics

## Steps
1. Locate the user-provided `.csv` or `.zip` session telemetry file.
2. Run a single inline `python3 -c` script (never dump raw CSV lines into chat) that:
   - Reads the CSV (or extracts the telemetry CSV from the ZIP in memory).
   - Computes `P95 pose_ms`, mean/P95 `RealtimeFactor` (`pose_ms / 33.333`), frame count, and drop rate (`dt > 40 ms`).
   - Extracts only the **top 5 worst anomaly timestamps** (highest `pose_ms`, largest `dt` drop, or false-positive/trip spikes).
3. Present a **<= 10-line diagnostic summary** in **Bahasa Indonesia**.
4. If root cause reveals a reusable hardware/build/pipeline trap, run `python3 .agent/scripts/evolve_engine.py --learn "Doctor: <concise finding>"`.
5. Propose targeted remediation items via `/jumpvex-plan` (do not edit production code until approved).
