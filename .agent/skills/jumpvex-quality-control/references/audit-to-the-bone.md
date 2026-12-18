# Audit To The Bone (Read-Only 5-Layer Forensic Protocol)

Ruthless, zero-trust, strictly read-only forensic audit that uncovers silent logic bugs, data races, lifecycle leaks, schema drift, OOM risks, and UX/ergonomic failures down to exact file paths and line numbers.

## Core Principles

1. **Strictly Read-Only:** Never edit production source files during an audit. Inspect files, run read-only static scans, and report verified findings only.
2. **Line-Level Proof Only:** Every reported defect must cite the exact filename, line range, and failure mechanism directly observed in source. Drop unverified suspicions.
3. **Concrete Impact:** State both the technical root cause (symbol, state transition, race) and real-world impact (crash, black screen, OOM, silent FP, hardware leak).
4. **Exhaustive Waves:** List all files in scope with line counts first, then inspect critical files in parallel batches until 100% of the target layer is covered.

## Step 1: Map the 5-Layer Blast Radius

- **Layer 1 (Input / Sensors / Ingestion):** Hardware capture, clocks, permissions, calibration, IO boundaries.
- **Layer 2 (Front Bridge / Preprocessing):** Feature extraction, resampling, buffering, train-serve parity, serialization.
- **Layer 3 (Core Engine / Model / Business Logic):** Inference, algorithms, state machines, mathematical invariants.
- **Layer 4 (Back Bridge / Post-Processing / Decoders):** Peak/event decoding, fusion, gating, aggregation, resets.
- **Layer 5 (UI/UX & Control Feedback Loop):** Screen lifecycle, background pause, foreground services, navigation/back guards, renderer/exporter concurrency, bitmap RAM ceilings, accessibility, touch ergonomics.

## Step 2: Inspect Line-by-Line in Waves

- Read full sources of core orchestrators and hotspots (never rely on grep snippets alone).
- Verify paired operation symmetry across **all** sibling exit paths (`pause`, `stop`, `reset`, `finish`, `cancel`, `switchMode`, `onStop`, `onCleared`).
- Audit shared singletons and scratch buffers for cross-thread data races (UI vs IO vs GL/worker pools).
- Stress-test time buffers and thresholds against boundary rates (20 FPS thermal drop vs 60 FPS sprint, 0 items, negative/out-of-order timestamps, long sessions).
- Check Compose UI for recomposition storms, missing `key(...)` on platform views, missing `BackHandler`, missing `imePadding`, and sub-48dp touch targets.

## Step 3: Classify by Severity and Hand Off

- **Critical:** Crashes (`SIGSEGV`, unhandled exceptions), data races on shared mutable state, permanent black screens/deadlocks, OOM / unbounded bitmaps, background hardware/sensor leaks, or severe accuracy/data corruption.
- **High:** Incomplete state resets on mode/device switch, missing navigation/back guards, native teardown leaks, unstructured coroutine leaks, or edge-case gating failures.
- **Medium (UX, Performance & Zero-GC):** Hot-path heap allocations, full-tree recompositions, missing keyboard padding, sub-48dp targets, or accessibility gaps.
- Skip cosmetic style nitpicks. After reporting with exact `File:line` citations, ask whether to log verified findings into the backlog before writing fix code, and clearly state audited vs remaining waves.
