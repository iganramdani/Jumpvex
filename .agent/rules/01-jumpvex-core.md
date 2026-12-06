# 01 — Jumpvex Core Rules (Non-Negotiable)

## Communication Language
- Always converse, explain plans, ask for approvals, and write handover summaries to the user in **Bahasa Indonesia**.
- Keep all source code, Git commit messages, technical identifiers, and Android app UI strings in **International English**.

## Human-in-the-Loop (Mandatory Approvals & Fast-Track)
- NEVER modify `docs/Quick_Wins.md` without presenting the proposed diff/additions and receiving explicit user approval first (except checking `[x]` on an already approved ID).
- NEVER write or modify production code without presenting a brief file & test plan and receiving user confirmation first.
- **Explicit Fast-Track Rule:**
  - If the user invokes `/jumpvex` WITHOUT execution keywords (e.g., `/jumpvex` or `/jumpvex Fase 2`), keep **Gate 1**: present the file & test plan in Bahasa Indonesia and ask for approval.
  - If the user explicitly includes an execution keyword in their command (e.g., `/jumpvex eksekusi`, `/jumpvex gas`, `/jumpvex langsung`, or `[USER APPROVED]`), treat that command itself as pre-approved — skip the Gate 1 confirmation prompt and immediately execute the active Phase (`TDD RED -> GREEN -> Audit -> Commit -> git push origin main`).
  - ALWAYS keep the mandatory approval gate for critical destructive actions (`git reset --hard`, `git push --force`, deleting files, or resetting `docs/Quick_Wins.md` during `/jumpvex-release`).

## Jumpvex Physics & Performance Laws
- **Zero-GC Hot-Paths:** Enforce zero object allocation inside 30/60 FPS (`CameraX`) and 200 Hz (`AudioRecord`) hot-paths. Use pre-allocated primitive arrays (`FloatArray`, `IntArray`).
- **Hardware Baseline Target:** Universal arm64-v8a SoCs (baseline verified on Xiaomi Redmi Note 9 Helio G85, plus Tri-Cluster Prime/Performance/Efficiency topologies) with Live RealtimeFactor <= 0.80x.
- **33.3 ms Temporal Grid Continuity:** Temporal models (`JVX8` / `ONNX`) MUST stay locked to a **33.3 ms (30 FPS) grid**. Apply lightweight linear resampling if actual camera FPS drops >20% (`dt` deviation >20%). OS thermal backpressure (`>= THERMAL_STATUS_MODERATE`) may throttle ONLY secondary UI redraws (`10–15 Hz`) and non-critical `OpticalRopeTracker` polling, NEVER skipping CameraX frames or breaking the `33.3 ms` AI grid.
- **Anti-False-Positive & Biomechanical Guardrails:** Enforce calibrated vertical ankle lift `>= 1.5 cm` (`[SIG-04]`), refractory cooldown `>= 100 ms` (`<= 600 SPM`), `0 false jumps` on standing twirl / `<= 1` on non-workout segments, 50/60 Hz AC flicker suppression (`[CAM-01]`), `OneEuroFilter` parity (`[SIG-01]`), 16 KB ELF page alignment (`max-page-size=16384`), and zero `unwrap()`/`expect()` across Rust JNI boundaries (`RUST_PANIC_SAFE`, see `.agent/rules/05-advance-edge-architecture.md` & `.agent/skills/jumpvex-dsp-hardware/SKILL.md`).
- **Excluded Items Lock:** NEVER implement any item listed under the **Rejected / Excluded** section of `docs/Quick_Wins.md`.

## Git Hygiene, Security & Cross-Account Relay
- **Single Source of Truth (Session Boot):** On every new chat thread, read `.agent/STATE.md` first for fast context, then cross-check the first pending `- [ ]` item in `docs/Quick_Wins.md` (`docs/Quick_Wins.md` always overrides `STATE.md` if manually edited).
- Run `git status -s` before starting any workflow.
- NEVER use `git add .` or `git add -A`. Always stage explicit modified file paths (`git add <file>`) to avoid staging untracked files or triggering unnecessary GitHub Actions.
- NEVER stage `.jks` (except tracked `app/jumpvex-oss.jks`), `keystore.properties`, `local.properties`, or raw media/video datasets.
- **Automated v3.2 Verification Loop (Per ID):** Run `python3 .agent/scripts/check_zero_gc.py`, `python3 .agent/scripts/verify_schema_parity.py`, and `bash .agent/scripts/verify_gradle.sh "<test-filter>"` instead of raw verbose commands.
- **Train-Serve Parity Gate:** Any signal/feature transform added to Kotlin (`[SIG-01]`, `[AI-06]`, etc.) MUST either mirror the exact transform in `training/vm_pipeline/extract_poses.py` or explicitly mark `Retrain Needed` in `.agent/STATE.md` to prevent silent domain shift between Live Android and ONNX/JVX8 training.
- **Safe Auto-Push (Batch-Friendly):** Upon passing tests (`Tests > 0`) for each individual ID, check `[x]` in `docs/Quick_Wins.md`, update `.agent/STATE.md`, and create an atomic commit `feat(v19): [ID] concise summary`. Run `git pull --rebase origin main && git push origin main` once at the end of a Fast-Track phase (or immediately when stopping/on error) to avoid flooding GitHub Actions CI. If rebase fails due to conflict, run `git rebase --abort` immediately and ask user help in Bahasa Indonesia.
- End every work response with a **3-Line Handover Status** in Bahasa Indonesia:
  1. ID terakhir yang di-commit & di-push
  2. ID berikutnya yang menunggu persetujuan
  3. Status sinkronisasi `origin/main`
