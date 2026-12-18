# Industrial Bug Hunting Playbook (Evidence-Backed Mode D)

Proactive, hypothesis-driven bug-hunting protocol adapted for Jumpvex (Kotlin/Compose, Rust/JNI, Python/PyTorch/ONNX, Shell/YAML, Redmi Note 9 / Helio G85 4 GB RAM). Grounded in industrial research from Meta ACH (FSE 2025), Google Tricorder (SWE Book Ch. 20), Google OSS-Fuzz & Big Sleep, ACM ISSTA 2026 Metamorphic Coverage, LLM4PFA, and Phoenix cross-language DL static analysis.

Core maxim: **AI proposes hypotheses; deterministic checks, concrete witnesses, and path feasibility dispose.**

## 1. Anti-Hallucination & Proof-Before-Report Gate (Tricorder + LLM4PFA)

Unfiltered LLM bug scanners suffer high false-positive rates and hallucinated vulnerabilities. Every finding reported in Mode D MUST clear all four gates before surfacing to the user (targeting Google Tricorder's `< 10%` per-check and `< 5%` overall effective false-positive bar):

1. **Concrete Path Feasibility (No Unreachable Speculation):** Trace an unbroken call chain from a real entry point (UI event, JNI call, CLI flag, file/media input) to the faulty sink. Explicitly verify that upstream guards, clamps, or type checks do not make the fault unreachable.
2. **Concrete Witness or Catching Test:** Provide either (a) an exact input/state tuple that triggers the defect, or (b) a runnable catching test that passes on clean/fixed logic and fails on the buggy path.
3. **Actionable Minimal Fix:** Pair every verified finding with a concrete, minimal remediation and note any paired files that must change together.
4. **Focus on High-Impact & Newly Introduced Risks:** Prioritize crashes, data corruption, silent accuracy/parity drift, memory/resource leaks, and newly modified hunks over speculative style nits in stable legacy code.

## 2. Pillar 1: Concern-Targeted Mutation & Catching Tests (Mini-ACH)

Line and branch coverage miss weak assertions (in Meta's ACH deployment on 10,795 Android Kotlin classes, 277 of 571 generated tests caught faults without increasing line coverage). Use targeted fault seeding on high-risk Jumpvex concerns instead of blind full-repo mutation:

1. **Pick a Concrete Jumpvex Concern:** e.g., legacy 20-ch `ch[19]` bleed, `NaN * 0.0` loss poisoning, `StudioSidecar` corrupt offset, dual-veto `clip_gate_prob` threshold inversion, or 60 FPS -> 20 FPS thermal buffer wrap.
2. **Seed 2 to 5 Realistic, Non-Equivalent Mutants (Mentally or in a Temporary Scratch Check):** Invert a boundary (`<` vs `<=`), drop a `nan_to_num` / `coerceIn`, swap channel indices, omit a `reset()` on mode switch, or break a `finally` cleanup. Discard any mutant that is semantically equivalent to original code.
3. **Check Existing Test Kill Power:** Ask whether existing unit tests fail when each mutant is active. Any surviving non-equivalent mutant exposes a real assertion blindspot.
4. **Write a Hardening / Catching Test with Three Boolean Guarantees:**
   - **Buildable:** Compiles cleanly with zero missing dependencies.
   - **Non-Flaky:** Deterministic seeds and inputs; passes consistently on fixed code.
   - **Hardening / Catching:** Fails on the buggy/mutated code and passes on the fixed/clean code.

## 3. Pillar 2: Metamorphic & Differential Hunting for Oracle-Less ML/DSP (ISSTA 2026)

ML and DSP pipelines suffer from the *Test Oracle Problem*: exact expected float outputs are rarely known analytically for arbitrary inputs. Hunt silent numerical bugs using **Metamorphic Relations (MRs)** that exercise **differential code paths** between paired inputs $(t_1, t_2)$:

- **MR-1 Horizontal Mirror Symmetry:** Flip pose landmarks horizontally (`x -> 1.0 - x`, swap left/right anatomical joints). Jump count MUST stay identical and `logits` / `clip_gate_prob` drift MUST stay within tolerance.
- **MR-2 Trailing Silence / Zero-Motion Padding:** Append stationary/zero-velocity frames to a clip. `jump_count` MUST NOT increase, and a negative clip MUST NOT flip positive.
- **MR-3 Cross-Runtime Differential Parity:** Run the exact same 24-ch JVF8 tensor through PyTorch eager -> ONNX Runtime -> Android/Rust JNI path. Outputs MUST match within strict tolerance (`max_abs_diff < 1e-4` for logits, `< 1e-5` for probabilities).
- **MR-4 Thermal FPS Jitter & Resampling Invariance:** Feed a 60 FPS sequence vs a downsampled/jittered 20 FPS sequence with identical timestamps. Peak timing and state resets MUST remain bounded with zero OOB indexing or ring-buffer corruption.
- **MR-5 Batch vs Single-Sample Consistency:** Inference with `batch_size = 1` vs `batch_size = N` (with `eval()` and padding masks) MUST yield identical per-sample predictions.

## 4. Pillar 3: Cross-Language Tensor & Boundary Contract Hunting (Phoenix + IfThisThenThat)

Single-language linters miss bugs across language seams. Systematically audit Jumpvex's four cross-language boundaries and enforce **IfThisThenThat** paired-file checks whenever one side changes:

1. **Python (`train_v20.py`, ONNX export, `model_meta.json`) <-> Kotlin (`OnnxJumpDetector`, `FeatureExtractor`):** Verify tensor shapes (`[1, T, 24]` vs `[1, 24, T]`), output tensor names (`["logits", "clip_gate_prob"]`), channel ordering, normalization constants, and exact JSON key names (`threshold`, `studio_global_gate_threshold`).
2. **Kotlin <-> Rust JNI (`libjumpvex_core`):** Verify slice lengths before unsafe/FFI dereference, null/empty array handling, float NaN/Inf sanitization, little-endian `<f4`/`<i8` layout, and 16 KB ELF LOAD alignment.
3. **Binary Sidecars & Caches (`.jvxsidecar` / `SidecarPoseCache`):** Verify magic header/version checks, truncated-file guards, integer overflow in `count * stride`, and atomic write-then-replace durability.
4. **CI/Shell <-> Repo Scripts (`.github/workflows/*.yml`, `training/vm_pipeline/*.py`):** Verify CLI flags, artifact names (NTFS-safe: no `/`, `:`, `*`, `?`), exit-code propagation (`set -euo pipefail`), and locked evaluation boundaries.

## 5. Pillar 4: Variant-Seeded Hunting & Lightweight Boundary Fuzzing (Big Sleep + OSS-Fuzz)

Effective AI bug hunting separates **aiming** (human/history-seeded targets) from **firing** (automated candidate exploration + deterministic crash/assertion verification):

1. **Commit-History Variant Seeding:** Inspect recent bug fixes (`git log -n 15 --grep="fix" --oneline`), extract the structural root cause (e.g., missing `finally` release, unguarded divide-by-zero, stale cache key, non-atomic write), and sweep all sibling files for unpatched variants.
2. **Adversarial Boundary & Chaos Fuzzing:** Before shipping parsers, DSP kernels, or state machines, write a fast local property/fuzz test (`pytest` or `cargo test`) throwing adversarial inputs:
   - Lengths: `0`, `1`, `2`, `window_size - 1`, `window_size + 1`, `100_000`.
   - Numerics: `0.0`, `-0.0`, `NaN`, `+Inf`, `-Inf`, subnormals, `Float.MAX_VALUE`, `Long.MIN_VALUE`.
   - Temporal: duplicate timestamps, backward/out-of-order PTS, huge timestamp gaps (app backgrounded 30 minutes).
   - Corrupt payloads: truncated bytes, flipped magic header, all-zero buffers, invalid UTF-8 paths.

## 6. Mode D Output Format

Report only findings that pass Section 1 (Proof-Before-Report Gate), sorted by severity (`Critical` -> `High` -> `Medium`):

- **Finding ID & Title** (with hunting pillar tag: `[Mutation]`, `[Metamorphic]`, `[Cross-Lang]`, `[Boundary-Fuzz]`, or `[Variant]`)
- **Location:** exact `file:line`
- **Feasible Path & Concrete Witness:** entry point -> branch conditions -> triggering input/state
- **Real-World Impact:** crash, silent FP/FN drift, OOM, leak, or parity break on Helio G85 / Colab
- **Minimal Fix + Catching Test:** exact patch direction and the test assertion that kills the bug permanently
