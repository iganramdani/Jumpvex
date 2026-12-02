# Jumpvex UI/UX Overhaul (v8.2) — RFC

* **Author:** iganramdani
* **Date:** 2026-12-01

## Overview

Jumpvex v8.2 overhauls the user interface and interaction model across all three primary surfaces — **Live Play / Workout Cockpit**, **Video Studio**, and **History** — for the target hardware profile (Xiaomi Redmi Note 9, Android 12, Helio G85, Mali-G52 GPU, 4 GB RAM).

The overhaul eliminates visual clutter during active workouts, fixes the stretched (`gepeng`) Video Studio playback aspect ratio, removes unused Ghost Rival complexity, adds a custom `0–300` SPM Audio Pacemaker (`500` SPM for IJRC preset), restricts AI Skill Tree progression strictly to Live Camera workouts, introduces 3 Video Studio pose modes with 5 zero-GC Canvas 2D skeleton styles (shared between live preview and MP4 HUD export with HUD ON/OFF, Corner Skeleton PiP beside watermark, Black / Chroma-Green backdrop, and Audio ON/Mute), upgrades the Speed, VAR Rope, and Leg Drive telemetry graphs, and fixes History badge wrapping.

## Analysis

Synthesizing findings across 7 independent Goldfish review lenses (Design Critic, Codebase Details, Zoom-Out, Comprehension, Implementation Readiness, Structural, and Inventive Catalyst) surfaced 7 critical engineering constraints and inventive resolutions:

### 1. Single Native-Canvas `SkeletonRenderer` (Eliminating Dual-Renderer Drift & GC Churn)
* **Contradiction / Blocker:** Supporting 5 stylized skeletons (**Pro Wireframe**, **Cyber Robot**, **Bunny / Kelinci**, **Ninja**, **Neon Aura**) across both Jetpack Compose (`PoseOverlay.kt`) and `android.graphics.Canvas` (`VideoWatermarkExporter.kt`) risks 2× duplicated drawing code, visual drift between preview and exported MP4, and per-frame `Paint`/`Path` GC churn on Mali-G52.
* **Inventive Resolution (Extraction + Preliminary Action):** Extract all 5 styles into one pure `android.graphics.Canvas` class (`SkeletonStyleRenderer.kt`) with pre-allocated `Paint`, `Path`, and `FloatArray` buffers. `PoseOverlay.kt` delegates directly via `drawIntoCanvas { renderer.draw(it.nativeCanvas, ...) }`; `VideoWatermarkExporter.kt` uses a separate thread-local instance on its background export thread. Head geometry for stylized modes (Bunny ears, Robot visor, Ninja headband) derives scale and position deterministically from `NOSE` + `LEFT_SHOULDER`/`RIGHT_SHOULDER` span.
* **Preview-to-Export Consistency Matrix (Finalized):**
  * When **Video Only** is active in Video Studio preview, the 5 Skeleton Style chips are disabled/hidden to prevent dead controls.
  * Export supports independent toggles built on `VideoWatermarkExporter.kt`'s Media3 `DynamicTelemetryBitmapOverlay` + `EditedMediaItem.setRemoveAudio(mute)`:
    * **Visual Layer:** **Video** (with optional Full-Frame Pose or **Corner Skeleton PiP ON/OFF** anchored cleanly beside/above the bottom-right Jumpvex watermark without overlapping it), OR **Skeleton Only**.
    * **Skeleton-Only Backdrop:** **Pure Black (`#000000`)** for direct sharing / Screen blend mode, OR **Chroma Key Green (`#00FF00`)** for 1-tap transparent background removal in mobile/desktop editors (CapCut, VN, Premiere), since standard Android H.264/MP4 (`YUV420`) does not support an alpha channel.
    * **Telemetry HUD:** **ON / OFF** toggle.
    * **Audio:** **Audio ON / Mute** toggle (with `audio/mp4a-latm` MIME validation and automatic fallback to Mute if source audio is absent or non-MP4-muxable).

### 2. Aspect-Correct Pillarbox Player & Coordinate Lock (`VideoTelemetryCharts.kt`)
* **Root Cause Verified:** `SyncedSlowMoVideoPlayer` mounts `TextureView` with `Modifier.fillMaxSize()` inside a fixed-height `Box(164.dp)` without an aspect-ratio container or fit-center `Matrix`, stretching portrait `9:16` videos ~4× horizontally while `PoseOverlay(fitCenter = true)` letterboxes.
* **Invariant:** Wrap both `TextureView` and `PoseOverlay` inside one centered `Box(Modifier.aspectRatio(uprightW / uprightH))` using rotation-corrected display dimensions, surrounded by a pillarbox container tall enough (~`240–280 dp`, collapsible on scroll) for clear footwork inspection. Always release `Surface` in `onSurfaceTextureDestroyed`.

### 3. Live Play State Machine: Minimized Translucent HUD + Post-Play AMOLED Eco
* **Ambiguity / Risk:** Pressing Play simultaneously minimizes the HUD, applies semi-transparency across panels, and optionally enables AMOLED Eco Mode. Without explicit state precedence, AMOLED blackout conflicts with translucent HUD legibility and risks accidental workout stops on wake.
* **Resolution:** Enforce an explicit state machine: `IDLE` (full translucent cockpit + Quick Dock + compact 1-tap Rope Type & Daily Goal pickers + single-line `Thermal` badge) → `RUNNING_MINIMAL` (only Jump Counter, Timer, RPM, Pause/Stop, and Thermal warning if `WARM/HOT`; Quick Dock & Settings hidden) ↔ `RUNNING_ECO` (activates **only after Play** when AMOLED Eco is enabled; pure black background with dim counter, Thermal warning preserved, and a non-destructive tap-to-wake gesture before Stop is reachable).

### 4. Pacemaker `0–300` Custom Manual & `500` SPM IJRC Preset
* **Codebase Risk Verified:** `PacemakerSynthesizer.kt` divides `SAMPLE_RATE * 60.0 / effectiveRpm` (crashes on `0`), and `1–29` SPM creates multi-second blocking audio write loops that delay Pause/Stop.
* **Finalized Resolution:**
  * **Custom Manual Input (`0–300` SPM):** `0` strictly triggers `PacemakerMode.OFF` (auto-stop before entering audio loop); active manual inputs clamp `1..29` → `30` SPM (helper label `"0 = Off, 30–300 SPM"`).
  * **IJRC Sprint Preset:** Allowed up to **`500` SPM** (preserving `ProV6EngineTest.kt` `420` SPM assertion and supporting 460+ SPM elite sprints).
  * Audio starts strictly when `isRunning == true` and flushes `AudioTrack` immediately on Pause/Stop.

### 5. Live-Camera-Only AI Skill Tree & Retroactive Migration
* **Finalized Resolution:** Add an explicit `sessionSource` (`LIVE_CAMERA`, `VIDEO_STUDIO`, `NON_CAMERA`) field to `WorkoutSession`, migrate `WorkoutSqliteStore` to `DB_VERSION = 2` (`ALTER TABLE` + backfill `mode_label LIKE 'Video •%' -> VIDEO_STUDIO`), update `WorkoutHistoryRepository` JSON serialization, filter `SkillAcademyEngine.evaluateSkillTree()` strictly to `LIVE_CAMERA` (with legacy `modeLabel` fallback), keep Video Studio sessions visible in History with a `"Studio"` badge, and show `"Live Camera sessions only"` in Skill Tree.

### 6. Bounded Full Live Log Dialog & Zero-GC Telemetry Charts
* **Memory / GC Risk Verified:** `SessionDiagnosticLogger.kt` currently flushes rows to disk without an in-memory ring buffer. Rendering a multi-MB raw log string in one Compose `Text` risks OOM/ANR on 4 GB RAM. Similarly, rebuilding 3 Canvas charts (Speed vs Rope, VAR Rope, Leg Drive) during 30 Hz slow-mo playback risks GC churn if `Path` objects are re-allocated every frame.
* **Resolution:** Add a thread-safe bounded ring buffer (last `2,000` formatted rows) in `SessionDiagnosticLogger` + async disk reader for full session history, rendered in a `LazyColumn` dialog with stable keys. Upgrade the 3 Video Studio charts using decimated series (`<= 180` points) and cached `Path` / gradient brushes driven by immutable data + playhead timestamp.

### 7. Structural Modularization
* Existing monoliths (`JumpRopeScreen.kt` 1,932 LOC, `VideoTelemetryCharts.kt` 1,007 LOC, `VideoAnalyzerScreen.kt` 937 LOC) will not be stuffed further. New v8.2 components will be extracted into dedicated files: `SkeletonStyleRenderer.kt`, `StudioVideoPlayer.kt`, `StudioTelemetryGraphs.kt`, and `LiveLogDialog.kt`.

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * Live Play: Semi-transparent panels, minimized HUD on Play, fixed single-line `Thermal` badge, single dropdown/picker each for Rope Type and Daily Jump Goal, delete Ghost Rival completely, custom `0–300` SPM Pacemaker + `500` SPM IJRC preset (active only while running), Live-Camera-only Skill Tree (retroactive SQLite v2 filter), post-Play AMOLED Eco Mode, and full virtualized Live Log dialog.
  * Video Studio: Aspect-correct pillarbox player with taller portrait footwork detail, single speed picker (`0.25x / 0.5x / 0.75x / 1.0x`, removing `0.2x`), 3 pose modes (`Video Only`, `Skeleton Only`, `Video + Pose`), 5 Canvas 2D skeleton styles (`Pro Wireframe`, `Cyber Robot`, `Bunny`, `Ninja`, `Neon Aura`), Export with **HUD ON/OFF**, **Corner Skeleton PiP ON/OFF** (non-overlapping beside bottom-right watermark), **Skeleton-Only (Black `#000000` or Chroma Green `#00FF00` for editing)**, and **Audio ON/Mute**, minimal Overview, upgraded high-precision Speed (Step vs Rope), VAR Rope, and Leg Drive charts, and compact AI Form/Trick/Rhythm card in Logs.
  * History: Single-line `"Form **%"` pill (`maxLines = 1, softWrap = false`, title column weighted) + `"Studio"` badge on Video Studio sessions.
* **Out-of-Scope Non-Goals:**
  * No changes to AI Engine v18.1/v18.2 jump detection weights, `IjrcSpeedSprintEngine`, or `PoseProvider` inference pipeline.
  * No 3D OpenGL/Filament avatar engine or external sprite/Lottie asset packs (strictly zero-bloat native Canvas 2D).
  * No true alpha-channel WebM/ProRes video export (Android H.264/MP4 is opaque YUV420; Chroma Green `#00FF00` provides 1-tap transparent keying in editors).
  * No cloud sync, smartwatch/WearOS companion, or Video Clipper re-introduction.

## Alternatives Weighed

1. **Dual Compose + Android Canvas Skeleton Renderers:** Rejected — duplicates geometry for 5 styles across `PoseOverlay.kt` and `VideoWatermarkExporter.kt`, guaranteeing visual drift and double maintenance. Replaced by a single shared `SkeletonStyleRenderer` drawing to `android.graphics.Canvas` via `drawIntoCanvas`.
2. **Standalone MediaCodec/MediaMuxer Skeleton-Only Exporter:** Rejected — duplicates Media3 `Transformer` encoding logic and introduces Helio G85 H.264 alignment/muxer crash risks. Replaced by extending `VideoWatermarkExporter.kt`'s `DynamicTelemetryBitmapOverlay` with Black / Chroma-Green backdrop + `SkeletonStyleRenderer` + Corner PiP + `setRemoveAudio(mute)`.
3. **True Alpha-Channel MP4 Export:** Rejected — standard H.264/MP4 (`YUV420`) has no alpha plane and software VP9/PNG-sequence export is slow and oversized on Redmi Note 9. Replaced by `#00FF00` Chroma Key Green backdrop for 1-tap editor transparency.
4. **`TextureView.setTransform(Matrix)` for Aspect Fix:** Rejected — prone to rotation-metadata mismatch and stale transforms on resize. Replaced by wrapping `TextureView` + `PoseOverlay` in a single centered `Box(Modifier.aspectRatio(uprightW / uprightH))`.

## Key Decisions & Staging for Next Steps

* **All Decisions Locked:**
  1. **Ghost Rival Removal:** Delete `GhostPacerEngine.kt` and strip all UI/ViewModel/test references (retaining `SplitBattleArenaEngine` tests).
  2. **Pacemaker:** Custom manual `0–300` SPM (`0 = OFF`, active floor `30–300`), `IJRC_SPRINT` preset up to `500` SPM; plays only when `isRunning == true`.
  3. **Export Matrix:** `HUD ON/OFF` × `Video` (optional Full Pose or non-overlapping bottom-right `Corner Skeleton PiP ON/OFF` beside watermark) / `Skeleton Only` (`#000000` Black or `#00FF00` Chroma Green for editing) × `Audio ON/Mute`.
  4. **Skill Tree Migration:** `WorkoutSqliteStore` `DB_VERSION 1 → 2` (`session_source`), retroactive backfill, `"Live Camera sessions only"` notice in Skill Tree, `"Studio"` badge in History.
