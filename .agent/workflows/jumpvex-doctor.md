---
description: Analyze user-provided .CSV or .ZIP Jumpvex telemetry to compute P95 pose_ms, RealtimeFactor, and top 5 worst anomaly timestamps in a compact summary.
---

# `/jumpvex-doctor` — Compact Telemetry Diagnostics

## Steps
1. Locate the user-provided `.csv` or `.zip` session telemetry file.
2. Run a concise Python script (heredoc or helper script; never dump raw CSV lines into chat) that:
   - Reads the CSV (or extracts the telemetry CSV from the ZIP in memory).
   - Computes `P95 pose_ms`, mean/P95 `RealtimeFactor` (`pose_ms / 33.333`), frame count, and drop rate (`dt > 40 ms`).
   - Extracts the **top 5 worst anomaly timestamps** (highest `pose_ms`, largest `dt` drop, or false-positive/trip spikes).
3. Present a concise diagnostic summary in **Bahasa Indonesia**.
4. If root cause reveals a reusable hardware/build/pipeline trap, record it via `python3 .agent/scripts/evolve_engine.py --learn "Doctor: <concise finding>"`.
5. Propose targeted remediation items via `/jumpvex-plan` before editing production code.

## Handover
End every work response with the **3-Line Handover Status** (`Selesai`, `Tertahan / Menunggu`, `Langkah Berikutnya`) in Bahasa Indonesia.
