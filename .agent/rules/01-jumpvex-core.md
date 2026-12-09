# 01 — Jumpvex Core Rules & Orchestrator

## [CRITICAL / BLOCKING] Physics, Native & Verification Laws
- **Zero-GC Hot-Paths:** Zero allocations in 30/60 FPS (`CameraX`), 200 Hz (`AudioRecord`), & JNI loops; use pre-allocated `FloatArray`/`IntArray` & persistent direct `ByteBuffer`/`FloatBuffer`.
- **Hardware & Grid:** Universal `arm64-v8a` (baseline Helio G85): Live `<= 0.80x` (`<= 22 ms/frame`). Lock `JVX8`/`JVX9`/`ONNX` to `33.3 ms` (30 FPS); linear-resample if `dt` deviates `> 20%`. Thermal (`>= THERMAL_STATUS_MODERATE`) throttles ONLY secondary UI (`10–15 Hz`) & non-critical `OpticalRopeTracker` polling — NEVER skip CameraX frames or break the `33.3 ms` grid.
- **Native & Biomechanical Safety:** `RUST_PANIC_SAFE` (zero `.unwrap()`/`.expect()`/unchecked indexing; wrap JNI in `catch_unwind`), 16 KB ELF (`max-page-size=16384`), Camera2 `LEGACY` Auto-AE fallback, ankle lift `>= 1.5 cm`, refractory `>= 100 ms` (`<= 600 SPM`), `0` twirl false jumps (`<= 1` non-workout). For Rust/DSP/biomechanics details, load `skills/jumpvex-dsp-hardware/SKILL.md`.
- **Industrial Training & CV Guardrail (v20):** Balance positive vs hard-negative sampling so added negative clips never collapse positive recall; calibrate decoder thresholds/gates strictly via source-disjoint grouped 5-fold CV on training data (NEVER tune on hold-out); verify ML Kit Pose Fast 3D/2D parity before adding any new input channel.
- **Train-Serve Parity:** Mirror every Kotlin signal/feature transform in `training/vm_pipeline/extract_poses.py` and verify paired numerical golden vectors, including boundary inputs. Schema metadata checks alone do not establish transform parity. If parity cannot be verified, record it as blocked in `.agent/STATE.md`; retraining alone is not a parity check.
- **Verification Gates:** NEVER treat Gradle `BUILD SUCCESSFUL` as pass if `0 tests completed`. Write 1 failing worst-case unit test (`dt <= 0`, `NaN`/`Inf`, drift `> 40 ms`, Camera2 `LEGACY`) BEFORE patching; forbid trivial `assertNotNull`/`assertTrue(x >= 0)`. Guard concurrency (no torn reads/dangling JNI) & divisions/`acos`/`sqrt` against `/0` & `NaN`. Check Live/Studio Fast/Heavy VAR blast radius.
- **Excluded Lock:** NEVER implement items in `docs/Quick_Wins.md` **Rejected / Excluded**.

## [CRITICAL / BLOCKING] Approvals & Git Security
- **HITL & Fast-Track:** NEVER edit `docs/Quick_Wins.md` (except `[x]` on approved IDs) or production code without brief file/test plan + user approval. Approval persists for the approved ID/scope across continuation messages (`lanjutkan`, `/jumpvex`); ask again only for new scope or destructive actions. `/jumpvex` without prior scope approval -> keep Gate 1. With `eksekusi`/`gas`/`langsung`/`[USER APPROVED]` -> execute active Phase (`TDD RED -> GREEN -> Audit -> Commit -> push`) directly.
- **Destructive Gate:** ALWAYS require approval for `git reset --hard`, `git push --force`, file deletion, or resetting `docs/Quick_Wins.md`.
- **Git Hygiene:** Run `git status -s` first. NEVER `git add .`/`-A` — stage explicit paths only. NEVER stage `.jks` (except tracked `app/jumpvex-oss.jks`), `keystore.properties`, `local.properties`, or raw media.
- **Swarm Mode (Coordinator vs Worker):** Only the **Coordinator** updates `.agent/STATE.md`, `.agent/MEMORY.md`, `docs/Quick_Wins.md`, and runs `git commit`/`push`. **Workers** MUST first sync all files to the latest GitHub `origin/main` (`git remote set-branches origin '*' && git fetch origin --prune && git checkout -B worker/<slug> origin/main`) before inspecting or editing, own disjoint file/ID scopes, skip Gate 1 when briefed with `[USER APPROVED]`, run `verify_gradle.sh --swarm-worker` (or `JUMPVEX_SWARM_WORKER=1`), and report diffs/lessons back to the Coordinator.

## [WORKFLOW] 3-Phase Orchestrator & Token Efficiency
- **Phase A (Sniper Recon):** Read `.agent/STATE.md` & `.agent/MEMORY.md` lines `1–50`, run `python3 .agent/scripts/evolve_engine.py --context` (`<= 20` lines), cross-check first `- [ ]` in `docs/Quick_Wins.md` (`Quick_Wins.md` overrides `STATE.md`). Search strictly in `app/src/main/java/com/jumpropeai/`, `app/src/test/`, `training/vm_pipeline/`, `docs/Quick_Wins.md`, plus read-only metadata manifests/CSVs in `training/dataset/` (NEVER `build/`, `.gradle/`, or raw media/binary blobs). Read source lines `1–60` + `±50` around target only; inspect git via `git diff --stat` then `git diff -U3 <file>`.
- **Phase B (Surgical Builder):**
  - **Auto Skill Router (No Slash Required):** Core MUST auto-select and load **at most 1** domain skill (`SKILL.md`) based on the active task. User does NOT need to call `/jumpvex` or name the skill.
    | Signal in task / file path / ID | Load this skill |
    |---|---|
    | `training/vm_pipeline/**`, `train_v20.py`, `train_v18.py`, `features_*.jvxbin`, `AI-0*`, epochs, OOF, hard-neg, `pos_weight`, Optuna | `jumpvex-training-pipeline` |
    | `export_and_verify.py`, `.jvxmodel`, `.onnx`, golden-vector, `atol`, schema hash, `JVX8`/`JVX9` | `jumpvex-model-export-parity` |
    | `calibrate_ai08.py`, `eval_holdout.py`, grouped CV, hold-out, `StrictAcc`, `VolAcc`, neg FP, source-disjoint | `jumpvex-cv-evaluation` |
    | `extract_poses.py`, `KinematicSignalExtractor`, 20-channel, denormal, `FeatureFrame`, schema parity | `feature-schema-parity` |
    | Camera2, AudioRecord, Rust/JNI, HPSS, thermal, Zero-GC hot-path, `libjumpvex_core` | `jumpvex-dsp-hardware` |
    | Compose UI, Media3, HUD, Live/Studio screen | `jumpvex-android-ui` |
    | signing, R8, release APK, keystore, privacy | `jumpvex-release-security` |
    | stars, README, growth, community | `jumpvex-github-growth` |
    - **Routing Rules:** (1) Match the **narrowest** skill that covers the change. (2) Never load `> 1` domain skill in the same Phase B. (3) If task spans training + export, prefer `jumpvex-training-pipeline` then run export verification in Phase C (scripts only). (4) Always-on core invariants still apply even when a domain skill is loaded. (5) `/jumpvex` remains the TDD orchestrator for multi-ID roadmap; it also uses this same router.
  - **Deletion-First & Minimal Diff:** State root cause in `<= 2` sentences; delete/collapse dead branches first; strict YAGNI; reuse existing helpers; contiguous SoA + branchless math (`coerceIn`/`maxOf`/`minOf`, no `try/catch` in hot paths); ship minimal diff without cutting safety guards. *(ML Training Exception: in `training/vm_pipeline/`, never strip padding masks, biomechanical augmentation, `pos_weight` + `1.0x` negative balancing, LR scheduling, `overfit-1-batch` tests, or fail-fast telemetry for smaller diffs.)*
  - **3x Retry Stop:** After 3 consecutive failures of the same unresolved cause, stop that attempt and report diagnostics. Preserve all working changes. Never run blanket checkout/reset/restore. Any requested rollback must show the exact task-owned hunks, preserve pre-existing edits, and obtain destructive-action approval before applying it.
- **Phase C (Audit, 0-Token Scripts & Learning):**
  - Single-pass audit against Core Laws + blast-radius; report deleted/reused/skipped + residual risk.
  - Run deterministic scripts (fix reported lines on failure):
    - `python3 .agent/scripts/check_zero_gc.py`
    - `python3 .agent/scripts/verify_schema_parity.py`
    - `bash .agent/scripts/verify_gradle.sh "<filter>"` (pass `--red` for TDD RED; auto-runs `evolve_engine.py --learn` on unexpected GREEN failures)
    - `python3 training/vm_pipeline/export_and_verify.py --check` (preserve its exit code; filter a saved log only after capturing the result)
  - Run `evolve_engine.py --learn "<ID>: <lesson>"` for Python/Rust traps or 3x Retry Stop; promote new invariants via `evolve_engine.py --promote-skill auto "<ID>: <rule>"` before commit (stage `SKILL.md` + `MEMORY.md`).
- **Commit & Push:** On executed tests > 0 pass, and only when all acceptance criteria for the ID are met: check `[x]` in `docs/Quick_Wins.md`, update `.agent/STATE.md`, commit `feat(v20): [ID] concise summary`. Run `git pull --rebase origin main && git push origin main` once per Fast-Track phase (or on stop/error); on conflict run `git rebase --abort` and ask user.

## [STYLE] Communication & Handover
- Chat/plans/handover in **Bahasa Indonesia**; code/commits/identifiers/UI strings in **International English**.
- Zero filler; show function diffs only; suggest a fresh chat after each completed Phase.
- End every work response with a **3-Line Handover Status** (Bahasa Indonesia): (1) Last committed & pushed ID, (2) Next pending ID, (3) `origin/main` sync status.
