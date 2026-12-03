# 01 — Jumpvex Core Rules (Non-Negotiable)

## Communication Language
- Always converse, explain plans, ask for approvals, and write handover summaries to the user in **Bahasa Indonesia**.
- Keep all source code, Git commit messages, technical identifiers, and Android app UI strings in **International English**.

## Human-in-the-Loop (Mandatory Approvals)
- NEVER modify `docs/Quick_Wins.md` without presenting the proposed diff/additions and receiving explicit user approval first.
- NEVER write or modify production code without presenting a brief file & test plan and receiving user confirmation first.

## Jumpvex Physics & Performance Laws
- **Zero-GC Hot-Paths:** Enforce zero object allocation inside 30/60 FPS (`CameraX`) and 200 Hz (`AudioRecord`) hot-paths. Use pre-allocated primitive arrays (`FloatArray`, `IntArray`).
- **Hardware Baseline Target:** **Xiaomi Redmi Note 9 (Helio G85, `arm64-v8a`)** with Live `RealtimeFactor <= 0.80x`.
- **33.3 ms Temporal Grid Continuity:** Temporal models (`JVX8` / `ONNX`) MUST stay locked to a **33.3 ms (30 FPS) grid**. Apply lightweight linear resampling if actual camera FPS drops >20% (`dt` deviation >20%).
- **Excluded Items Lock:** NEVER implement any item listed under the **Rejected / Excluded** section of `docs/Quick_Wins.md`.

## Git Hygiene, Security & Cross-Account Relay
- Run `git status -s` before starting any workflow.
- NEVER use `git add .` or `git add -A`. Always stage explicit modified file paths (`git add <file>`) to avoid staging untracked files or triggering unnecessary GitHub Actions.
- NEVER stage `.jks` (except tracked `app/jumpvex-oss.jks`), `keystore.properties`, `local.properties`, or raw media/video datasets.
- Upon passing tests (`Tests > 0`) for each individual ID / sub-phase, check `[x]` in `docs/Quick_Wins.md`, create an atomic commit `feat(v19): [ID] concise summary`, and **automatically run `git push origin main` immediately** (do not wait until the entire Phase ends).
- End every work response with a **3-Line Handover Status** in Bahasa Indonesia:
  1. ID terakhir yang di-commit & di-push
  2. ID berikutnya yang menunggu persetujuan
  3. Status sinkronisasi `origin/main`
