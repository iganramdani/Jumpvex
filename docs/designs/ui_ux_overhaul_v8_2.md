# Jumpvex UI/UX Overhaul (v8.2)

*   **Author:** iganramdani
*   **Status:** Approved (5-Stage Goldfish Reviewed)
*   **Date:** 2026-12-02

--------------------------------------------------------------------------------

## Overview

Jumpvex v8.2 updates the user interface, telemetry graphs, and video export controls across all three Android tabs — **Live Play / Workout Cockpit**, **Video Studio**, and **History** — without modifying the AI Engine v18.1/v18.2 jump-counting or International Jump Rope Competition (IJRC) speed-sprint detection logic. All changes target mid-tier Android hardware (reference device: Xiaomi Redmi Note 9, Android 12, Helio G85, Mali-G52 GPU, 4 GB RAM).

The overhaul reduces HUD clutter while a workout is active, fixes aspect-ratio distortion during Video Studio slow-motion playback, removes Ghost Rival, restricts AI Skill Tree progression to Live Camera sessions, introduces 5 zero-allocation Canvas 2D skeleton styles shared between preview and MP4 export (with HUD, Backdrop, Corner Skeleton Picture-in-Picture, and Audio/Mute controls), upgrades the telemetry charts, and fixes History badge wrapping.

## The Problem

Real-device testing on Xiaomi Redmi Note 9 (`v8.1.1`) identified concrete usability and layout defects across all three tabs:

*   **Live Play & Cockpit:**
    *   Opaque HUD cards and secondary controls obstruct the camera preview while a workout is active.
    *   AMOLED Eco Mode dims or blacks out the screen before Play is pressed rather than after the session starts.
    *   The `Thermal: Hot (Thermal Guard)` label wraps onto two lines in the settings header.
    *   Rope Type and Daily Jump Goal use wide horizontal chip rows instead of compact single-button selectors.
    *   Ghost Rival compares against one global Personal Best rate regardless of workout duration or mode.
    *   Audio Pacemaker lacks custom numeric entry in Steps Per Minute (SPM, used interchangeably with rope Revolutions Per Minute / RPM for single-unders) and starts playing before Play is pressed.
    *   AI Skill Tree includes offline Video Studio analyses in Live progression totals.
    *   The Live diagnostic dialog does not display the full session log.
*   **Video Studio:**
    *   After Video Assistant Referee (VAR) analysis, `TextureView` stretches portrait `9:16` videos to fill a fixed-height `164 dp` container, distorting the athlete horizontally and desynchronizing the video from `PoseOverlay(fitCenter = true)`.
    *   Playback speed uses 4 separate chips including an unused `0.2x` step while omitting `0.75x`.
    *   Users cannot toggle between `Video Only`, `Skeleton Only`, and `Video + Pose`, cannot choose stylized skeletons, and cannot configure HUD visibility, Corner Skeleton Picture-in-Picture (PiP), editing backdrops, or Audio/Mute on MP4 export.
    *   The Overview tab is dense, the Speed / VAR Rope / Leg Drive charts lack visual readability, and the `AI Form, Trick & Rhythm` card in Logs occupies excessive vertical space.
*   **History:**
    *   Long mode labels push the `"Form **%"` pill into a two-line wrap (`Form` / `94%`) in `HistoryTabScreen`.

## Goals

*   **Live Play Minimalism:** Render Live Workout panels with semi-transparent surfaces and collapse non-essential controls (Quick Dock, Settings, secondary banners) into a minimal active-play HUD (jump counter, timer, RPM, Pause/Stop, and Thermal warning if `WARM`/`HOT`) once Play starts.
*   **Compact Cockpit Settings:** Enforce single-line `Thermal` badge formatting; replace multi-chip Rope Type and Daily Jump Goal rows with 1 compact selector button each; activate AMOLED Eco Mode strictly after Play starts (with non-destructive tap-to-wake); provide a virtualized scrollable full Live Log dialog without UI-thread jank or OOM.
*   **Focused Pro Suite & Live-Only Skill Tree:** Remove Ghost Rival completely; upgrade Audio Pacemaker to accept custom numeric input (`0` = OFF, `30–300` SPM active manual range) plus `IJRC_SPRINT` up to `500` SPM (playing strictly while a session is running); restrict AI Skill Tree progression to Live Camera sessions (including retroactive exclusion of prior Video Studio and non-camera sessions via SQLite `DB_VERSION 2` migration) while keeping Video Studio entries visible in History with a `"Studio"` badge.
*   **Aspect-Correct Video Studio & 5 Skeleton Styles:** Lock `TextureView` and `PoseOverlay` to the video's upright aspect ratio inside a fit-inside pillarbox container taller enough for footwork inspection; replace 4 speed chips with 1 selector (`0.25x / 0.5x / 0.75x / 1.0x`, removing `0.2x`); support 3 pose modes (`Video Only`, `Skeleton Only`, `Video + Pose`) and 5 shared zero-allocation Canvas 2D skeleton styles (`Pro Wireframe`, `Cyber Robot`, `Bunny`, `Ninja`, `Neon Aura`).
*   **Configurable Video Export:** Provide a 4-way visual mode selector (`Video Clean`, `Video + Full Pose`, `Video + Corner Skeleton PiP`, `Skeleton Only`), skeleton style picker, Skeleton-Only backdrop selector (`Black #000000` or `Chroma Green #00FF00` for editing), independent `HUD ON/OFF` toggle, and independent `Audio ON/Mute` toggle.
*   **Readable Telemetry & Single-Line History Badges:** Simplify Overview; upgrade Speed (`Step Speed vs Rope Rotation`), VAR Rope, and Leg Drive to peak-preserving decimated Canvas charts with cached paths; compact the `AI Form, Trick & Rhythm` card in Logs; enforce single-line `"Form **%"` badges in History.

## Non-Goals

*   No modifications to AI Engine v18.1/v18.2 neural weights, `IjrcSpeedSprintEngine` counting logic, or `PoseProvider` inference backends.
*   No 3D rendering engine (OpenGL/Filament) or bundled image/Lottie sprite packs; all 5 skeleton styles use native Canvas 2D vector drawing.
*   No true alpha-channel WebM/ProRes MP4 export (Android H.264/MP4 is opaque `YUV420`; Chroma Green `#00FF00` provides 1-tap transparent keying in video editors).
*   No cloud sync, WearOS/smartwatch companion, or Video Clipper re-introduction.

## Open Questions

*   None remaining — all ambiguities were resolved during EGM Brainstorm and the 5-stage Goldfish Review.

## Critical User Journeys (CUJs)

### CUJ 1: Distraction-Free Live Play & Post-Play AMOLED Eco

*   **Given:** The athlete opens the Live Workout tab with AMOLED Eco enabled in Settings and semi-transparent HUD panels visible in `IDLE` state.
*   **When:** The athlete taps Play.
*   **Then:** Quick Dock and Settings controls collapse into the minimized translucent play HUD (jump count, timer, RPM, Pause/Stop), Audio Pacemaker starts if configured (`> 0` SPM), and AMOLED Eco engages only after Play begins (preserving Thermal warning and requiring a non-destructive wake tap before Stop). Pausing stops Pacemaker audio immediately and restores cockpit controls.

### CUJ 2: Custom Pacemaker & Live-Only Skill Tree Integrity

*   **Given:** The athlete configures Pacemaker to `185` SPM via custom numeric input (or `0` to turn OFF, or `460` SPM in `IJRC_SPRINT` mode) and has both prior Video Studio analyses and Live Camera workouts in History.
*   **When:** The athlete opens AI Skill Tree and History.
*   **Then:** Skill Tree calculates XP and unlocked nodes exclusively from `LIVE_CAMERA` sessions (displaying `"Live Camera sessions only"`), while History still lists Video Studio sessions tagged with a `"Studio"` badge and single-line `"Form **%"` pills.

### CUJ 3: Aspect-Correct Video Studio Inspection & Editing-Ready Export

*   **Given:** The athlete completes a Heavy VAR analysis on a portrait `9:16` or landscape `16:9` jump rope video.
*   **When:** The athlete scrubs at `0.75x` speed, switches between `Video + Pose` (`Bunny` or `Cyber Robot` style) and `Skeleton Only`, inspects the upgraded Speed / VAR Rope / Leg Drive charts, and exports an MP4 with `HUD OFF`, `Skeleton Only (Chroma Green)`, and `Mute` (or `Video + Corner Skeleton PiP`, `HUD ON`, and `Audio ON`).
*   **Then:** The video plays in true upright aspect ratio aligned to the skeleton without overflowing screen width, and the exported MP4 renders the selected layers at full video frame rate without overlapping the bottom-right watermark.

## Technical Plan (Architecture)

The v8.2 overhaul extracts four modular components (`SkeletonStyleRenderer.kt`, `StudioVideoPlayer.kt`, `StudioTelemetryGraphs.kt`, `LiveLogDialog.kt`) so existing large files shrink rather than grow.

```mermaid
flowchart TD
    subgraph LiveSurface ["Live Play & Workout Cockpit"]
        VM["JumpRopeViewModel (isSessionRunning, isEcoMode)"]
        SM["Play State Machine (IDLE / RUNNING_MINIMAL / RUNNING_ECO / PAUSED)"]
        PM["PacemakerSynthesizer (0=OFF, 30-300 Custom, <=500 IJRC)"]
        LOG["SessionDiagnosticLogger (Zero-GC Disk Flush + On-Demand Tail Reader)"]
        VM --> SM
        VM --> PM
        LOG --> LD["LiveLogDialog (LazyColumn, Capped Tail)"]
    end

    subgraph SharedRender ["Shared Zero-Allocation Rendering Layer"]
        SR["SkeletonStyleRenderer (android.graphics.Canvas, 5 Styles, Proportional Scaling)"]
        NP["PoseFrameLookup (Shared findNearestPoseFrame Binary Search)"]
    end

    subgraph StudioSurface ["Video Studio & Export"]
        VP["StudioVideoPlayer (BoxWithConstraints Fit-Inside Pillarbox + TextureView)"]
        PO["PoseOverlay (drawIntoCanvas -> nativeCanvas)"]
        TG["StudioTelemetryGraphs (Peak-Preserving <=180 pts, Cached Paths)"]
        WR["WorkoutCardRenderer (clearCanvas Flag, Proportional HUD)"]
        EX["VideoWatermarkExporter (Media3 Overlay + MediaExtractor Audio Check)"]
        VP --> PO
        VP --> NP
        PO --> SR
        EX --> SR
        EX --> NP
        EX --> WR
    end

    subgraph DataLayer ["Persistence & Skill Tree"]
        SS["SessionSource.inferFromModeLabel()"]
        DB["WorkoutSqliteStore (DB_VERSION 1 -> 2, upsertSession / loadAllSessions)"]
        REPO["WorkoutHistoryRepository (readFromFileOrNull / writeSessionsAtomically)"]
        ST["SkillAcademyEngine (Filter: LIVE_CAMERA only)"]
        HIST["HistoryTabScreen (All Sessions + Studio Badge + Single-Line Form %)"]
        SS --> DB
        SS --> REPO
        DB --> REPO
        REPO --> ST
        REPO --> HIST
    end
```

### 1. Live Play State Machine, Translucent HUD & On-Demand Live Log

*   **State Machine (`JumpRopeScreen.kt` + `JumpRopeViewModel.kt`):**
    *   `IDLE`: Semi-transparent cockpit panels, Quick Dock (without Ghost Rival), Sensor Mode pill, Settings gear, and Start button.
    *   `RUNNING_MINIMAL` (`isSessionRunning && !isEcoMode`): Hides Quick Dock, Settings gear, and secondary banners; retains translucent Jump Counter, Timer, RPM, Pause/Stop controls, and Thermal warning badge when `thermalTier != COOL`.
    *   `RUNNING_ECO` (`isSessionRunning && isEcoMode`): Activates strictly after Play starts. Renders pure black blackout with dim counter, timer, and Thermal warning if `WARM/HOT`. Tapping performs a non-destructive wake (`isEcoAwake = true` for 4 seconds, revealing Pause/Stop) so stray touches cannot end a set.
    *   `PAUSED`: Exits `RUNNING_ECO`, stops and flushes `PacemakerSynthesizer`, and restores cockpit controls.
*   **Cockpit Settings (`WorkoutSettingsSheet.kt`):**
    *   Single-line `Thermal` pill (`Cool` / `Warm` / `Hot`) and single compact dropdown/picker buttons for Rope Type and Daily Jump Goal.
*   **Zero-GC On-Demand Live Log (`SessionDiagnosticLogger.kt` + `LiveLogDialog.kt`):**
    *   Preserves `SessionDiagnosticLogger`'s zero-allocation hot path (no per-frame `String` ring buffer).
    *   When `LiveLogDialog` is opened, flushes `chunkBuffer` and reads a capped tail (last `5,000` lines / `<= 1 MB`) of `activeCacheFile` on `Dispatchers.IO`, rendered in a `LazyColumn` with stable keys. Copy/Share actions stream directly from `activeCacheFile`.

### 2. Pro Suite Cleanup: Ghost Rival Removal & Pacemaker Bounds

*   **Ghost Rival Deletion:** Delete `GhostPacerEngine.kt` and strip all references from `JumpRopeViewModel.kt`, `JumpRopeScreen.kt`, `WorkoutSettingsSheet.kt`, and `ProV6EngineTest.kt` (retaining `SplitBattleArenaEngine` tests).
*   **Pacemaker (`PacemakerSynthesizer.kt`, `JumpRopeViewModel.kt`, `WorkoutSettingsSheet.kt`):**
    *   Track `@Volatile private var activeTrack: AudioTrack?` so `stop()` immediately pauses, flushes, and stops audio playback.
    *   `configure(mode, newRpm)`: `mode == OFF` or `newRpm <= 0` sets `targetRpm = 0` and stops immediately (preventing divide-by-zero). Active `IJRC_SPRINT` clamps to `30..500` SPM; all custom/other modes (`STEADY`, `SPEED_LADDER`, `HIIT_INTERVAL`) clamp to `30..300` SPM.
    *   Audio starts strictly when `isSessionRunning == true` and stops immediately on Pause/Stop.

### 3. Live-Camera-Only AI Skill Tree & SQLite v2 Migration

*   **Canonical Classification (`WorkoutSession.kt`):** Add `enum class SessionSource { LIVE_CAMERA, VIDEO_STUDIO, NON_CAMERA }` with a single companion helper `inferFromModeLabel(modeLabel: String): SessionSource` (`"Video •"` → `VIDEO_STUDIO`; `"Pocket"` or `"Audio"` → `NON_CAMERA`; else `LIVE_CAMERA`).
*   **Persistence (`WorkoutSqliteStore.kt`, `WorkoutHistoryRepository.kt`):**
    *   Upgrade `WorkoutSqliteStore` to `DB_VERSION = 2` with non-destructive `ALTER TABLE workout_sessions ADD COLUMN session_source TEXT NOT NULL DEFAULT 'LIVE_CAMERA'` plus SQL backfill mirroring `inferFromModeLabel()` verbatim. Update `upsertSession` and `loadAllSessions`.
    *   Update `WorkoutHistoryRepository.readFromFileOrNull` and `writeSessionsAtomically` to persist `sessionSource` with `runCatching { SessionSource.valueOf(...) }` and fallback to `SessionSource.inferFromModeLabel(modeLabel)`.
*   **Filtering & UI (`SkillAcademyEngine.kt`, `ProV6Dialogs.kt`, `HistoryTabScreen.kt`):**
    *   `SkillAcademyEngine.evaluateSkillTree(sessions)` filters strictly to `sessionSource == SessionSource.LIVE_CAMERA && !modeLabel.startsWith("Video •")`.
    *   `SkillAcademyDialog` displays `"Calculated from Live Camera sessions only"`.
    *   `HistoryTabScreen` keeps all sessions visible, adds a `"Studio"` badge on `VIDEO_STUDIO` rows, constrains the `modeLabel` `Surface` with `Modifier.weight(1f, fill = false)`, and locks `"Form ${session.formScore}%"` to a single line.

### 4. Shared Native-Canvas `SkeletonStyleRenderer` (5 Styles)

*   Create `app/src/main/java/com/jumpropeai/ui/shared/SkeletonStyleRenderer.kt`:
    *   `enum class SkeletonStyle { PRO_WIREFRAME, CYBER_ROBOT, BUNNY, NINJA, NEON_AURA }`
    *   `enum class StudioPoseRenderMode { VIDEO_ONLY, SKELETON_ONLY, VIDEO_AND_POSE }`
    *   Pre-allocates `android.graphics.Paint`, `Path`, and `FloatArray` buffers once per instance (zero per-frame allocations). All stroke widths, joint radii, and head/ear/visor dimensions scale proportionally to `destRect.width()` so rendering remains consistent across phone preview, `720p`, `1080p`, and capped `4K` export overlays.
    *   Backdrop-agnostic chroma-safe palette: uses a cyan-shifted `IceMint` (`#20E0C8`) outside `#00FF00` chroma-key tolerance globally across `PRO_WIREFRAME` and `NEON_AURA` to preserve 1:1 preview/export parity without backdrop-coupled branching.
    *   `NEON_AURA` uses layered translucent strokes instead of `BlurMaskFilter` to maintain 60 fps on Mali-G52.
    *   `PoseOverlay.kt` delegates via `drawIntoCanvas { canvas -> renderer.draw(canvas.nativeCanvas, ...) }`.

### 5. Video Studio: Fit-Inside Pillarbox Player, Charts & Export Matrix

*   **Fit-Inside Pillarbox Player (`StudioVideoPlayer.kt`):**
    *   Uses `BoxWithConstraints` to compute `fitW = min(maxW, maxH * aspect)` and `fitH = fitW / aspect` (defaulting `aspect = 9f / 16f` clamped to `0.4f..2.5f` from upright `VideoAnalysisResult` dimensions, handling both `9:16` portrait and `16:9` landscape without horizontal overflow).
    *   Wraps `TextureView` (hidden in `SKELETON_ONLY`) and `PoseOverlay` (hidden in `VIDEO_ONLY`) inside that single fitted `Box`, releasing `Surface` in `onSurfaceTextureDestroyed`.
    *   Consolidates playback speed into 1 dropdown (`0.25x`, `0.5x`, `0.75x`, `1.0x`; `0.2x` removed) and pairs the 3-mode pose toggle with the 5-style selector bar (disabled/hidden when `VIDEO_ONLY`).
*   **Zero-Allocation Telemetry Charts (`StudioTelemetryGraphs.kt`):**
    *   Performs synchronous peak-preserving min/max bucket decimation (`<= 180` points) and `Path` / gradient caching inside `remember(result)` for **Step Speed vs Rope Rotation**, **VAR Rope**, and **Leg Drive**, drawing only a lightweight playhead cursor on `scrubTimeMs` changes.
    *   Extracts existing `findNearestPoseFrame()` (`VideoTelemetryCharts.kt:978`) into a shared utility reused by `StudioVideoPlayer` and `VideoWatermarkExporter`.
*   **Unified Export Pipeline (`WorkoutCardRenderer.kt`, `VideoWatermarkExporter.kt`, `ShareCardDialog.kt`):**
    *   `VideoExportConfig`: `visualMode: ExportVisualMode` (`VIDEO_CLEAN`, `VIDEO_FULL_POSE`, `VIDEO_CORNER_SKELETON`, `SKELETON_ONLY`), `skeletonStyle: SkeletonStyle`, `skeletonBackdrop: SkeletonBackdrop` (`BLACK_000000`, `CHROMA_GREEN_00FF00`), `showHud: Boolean`, `muteAudio: Boolean`.
    *   `WorkoutCardRenderer.renderDynamicTelemetryFrame()` accepts a reusable `Canvas` and `clearCanvas: Boolean = true` so backdrop and skeleton layers drawn beforehand are preserved when `clearCanvas = false`.
    *   `DynamicTelemetryBitmapOverlay` caps overlay bitmap dimensions to `<= 1080p`, bypasses the `80 ms` frame throttle when pose rendering is active (`VIDEO_FULL_POSE`, `VIDEO_CORNER_SKELETON`, `SKELETON_ONLY`), draws `VIDEO_CORNER_SKELETON` proportionally above the bottom-right Jumpvex watermark safe-zone without overlap, and uses a `MediaExtractor` pre-scan to force `EditedMediaItem.setRemoveAudio(true)` when `muteAudio == true` or no MP4-muxable `audio/mp4a-latm` track is present.

## Alternatives Considered

### Alternative A: Dual Compose `DrawScope` + Android `Canvas` Skeleton Renderers

*   **Pros:** Uses Compose drawing APIs in `PoseOverlay.kt` while keeping `VideoWatermarkExporter.kt` on `android.graphics.Canvas`.
*   **Cons:** Duplicates geometry for 5 stylized skeleton modes across two renderers, risking preview/export drift and doubling maintenance.
*   **Reason for Rejection:** A single zero-allocation `android.graphics.Canvas` `SkeletonStyleRenderer` invoked via `drawIntoCanvas { it.nativeCanvas }` in Compose and directly on `VideoWatermarkExporter`'s backing bitmap maintains 1:1 preview/export parity with half the code.

### Alternative B: Standalone `MediaCodec` + `MediaMuxer` Exporter for Skeleton-Only Video

*   **Pros:** Avoids decoding source video frames during Skeleton-Only exports.
*   **Cons:** Duplicates Media3 `Transformer` encoding setup, requires manual Helio G85 16-pixel alignment handling, and introduces `MediaMuxer` start-barrier crash risks when audio tracks are absent or non-AAC.
*   **Reason for Rejection:** Extending the existing Media3 `DynamicTelemetryBitmapOverlay` with an opaque Black (`#000000`) or Chroma Green (`#00FF00`) backdrop and `EditedMediaItem.setRemoveAudio(mute)` reuses the existing hardware-encoded Media3 pipeline without adding a second exporter stack.

### Alternative C: True Alpha-Channel Video Export (WebM VP9 / ProRes 4444 / PNG Sequence)

*   **Pros:** Provides native alpha transparency without chroma keying in desktop video editors.
*   **Cons:** Standard Android H.264/MP4 (`YUV420`) has no alpha plane; software VP9 alpha encoding on Helio G85 is slow and memory-intensive, and PNG sequences break standard mobile sharing.
*   **Reason for Rejection:** `#00FF00` Chroma Key Green backdrop in hardware-encoded H.264 MP4 enables 1-tap transparent keying in CapCut, VN, and Premiere at standard Media3 export speeds.

### Alternative D: `TextureView.setTransform(Matrix)` for Aspect-Ratio Correction

*   **Pros:** Keeps the existing `fillMaxSize()` `TextureView` hierarchy unchanged.
*   **Cons:** Prone to MP4 rotation-metadata mismatch, stale transforms on resize, and coordinate drift relative to `PoseOverlay(fitCenter = true)`.
*   **Reason for Rejection:** Wrapping `TextureView` and `PoseOverlay` in one `BoxWithConstraints` fit-inside container enforces identical coordinate bounds structurally without matrix drift.

## Non-Functional Requirements

*   **Performance & Memory (Redmi Note 9 — Helio G85, Mali-G52, 4 GB RAM):**
    *   `SkeletonStyleRenderer.draw()` executes in `< 0.5 ms/frame` with zero per-frame `Paint`/`Path`/`FloatArray` allocations.
    *   `StudioTelemetryGraphs` decimates to `<= 180` points and caches `Path` objects inside `remember(result)` with zero per-frame allocations during 30 Hz scrubbing.
    *   `LiveLogDialog` loads at most the last `5,000` lines / `<= 1 MB` from `activeCacheFile` on `Dispatchers.IO` and renders via `LazyColumn`.
    *   `DynamicTelemetryBitmapOverlay` caps overlay bitmap resolution to `<= 1080p` and reuses one backing `Bitmap` + `Canvas`.
*   **Backward Compatibility:**
    *   `WorkoutSqliteStore` upgrades non-destructively from `DB_VERSION = 1` to `DB_VERSION = 2`; `WorkoutHistoryRepository.readFromFileOrNull` handles missing `sessionSource` fields via `SessionSource.inferFromModeLabel()`.
*   **Audio Safety:**
    *   `PacemakerSynthesizer` guards against `rpm <= 0` before entering synthesis and immediately pauses/flushes/stops `activeTrack` on Pause/Stop.

## Risks & Mitigations

| Risk / Failure Mode | Impact | Mitigation |
| :--- | :--- | :--- |
| **Media3 Overlay OOM on 4K Source Videos** | Exporting a `2160p` video with a full-res `ARGB_8888` overlay bitmap allocates ~33 MB per buffer and can OOM on 4 GB RAM. | Cap `DynamicTelemetryBitmapOverlay` backing bitmap to `<= 1080p` (`maxDim <= 1920`) and scale all skeleton strokes and HUD padding proportionally from `destRect.width()`. |
| **Chroma-Green (`#00FF00`) Keying Bleed on Mint Strokes** | Standard green-tinted mint strokes (`#2EE59D`) partially key out in CapCut/Premiere against `#00FF00`. | Use a cyan-shifted `IceMint` (`#20E0C8`) globally in `SkeletonStyleRenderer` so strokes stay outside `#00FF00` key tolerance while preserving 1:1 preview/export parity. |
| **SQLite v1→v2 Migration Failure or History Regression** | Corrupt or partial upgrade could lose saved workout history or misclassify non-camera sessions in Skill Tree. | Run `ALTER TABLE` + `UPDATE` inside `db.beginTransaction()` / `setTransactionSuccessful()`; lock both SQL backfill and `SessionSource.inferFromModeLabel()` in unit tests; retain all Video Studio rows in History with `"Studio"` badge. |
| **Un-muxable or Missing Audio Track on Export** | Media3 `Transformer` fails if `muteAudio == false` on a muted video or non-AAC audio codec. | Run a `MediaExtractor` pre-scan for `audio/mp4a-latm`; automatically force `setRemoveAudio(true)` when absent or unsupported. |
| **Raw Diagnostic Log Privacy** | Full Live Log contains timestamps and device model headers if shared externally. | Keep logs 100% local on-device; Copy/Share requires explicit user action inside `LiveLogDialog` via Android Share Sheet. |

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Implementation is partitioned into **4 incremental, buildable, and testable phases** so each phase compiles and passes unit tests before proceeding.

### Phase 1: Data Layer, SQLite v2 Migration, Pacemaker & Ghost Rival Removal

#### 1. `app/src/main/java/com/jumpropeai/workout/GhostPacerEngine.kt` (**Delete**)
*   **Type / Scope:** Workout Engine Cleanup
*   **Proposed Changes:** Delete `GhostProfile`, `GhostPacerSnapshot`, and `GhostPacerEngine`.

#### 2. `app/src/main/java/com/jumpropeai/audio/PacemakerSynthesizer.kt` (**Modify**)
*   **Type / Scope:** Audio Engine
*   **Proposed Changes:** Add `@Volatile private var activeTrack: AudioTrack?` and call `pause()`/`flush()`/`stop()` in `stop()`. In `configure(mode, newRpm)`, treat `mode == OFF` or `newRpm <= 0` as `targetRpm = 0` + immediate `stop()`. Align `start()`'s `effectiveRpm` bounds to `30..500` for `IJRC_SPRINT` and `30..300` for all other modes.

#### 3. `app/src/main/java/com/jumpropeai/data/WorkoutSession.kt` (**Modify**)
*   **Type / Scope:** Data Model
*   **Proposed Changes:** Add `enum class SessionSource { LIVE_CAMERA, VIDEO_STUDIO, NON_CAMERA }` with companion `inferFromModeLabel(modeLabel: String): SessionSource`, and add `val sessionSource: SessionSource = SessionSource.LIVE_CAMERA`.

#### 4. `app/src/main/java/com/jumpropeai/data/WorkoutSqliteStore.kt` (**Modify**)
*   **Type / Scope:** SQLite Persistence (`DB_VERSION 1 → 2`)
*   **Proposed Changes:** Bump `DB_VERSION = 2`. Add `session_source` column in `onCreate` and transactional `ALTER TABLE` + backfill (`Video •%` → `VIDEO_STUDIO`, `%Pocket%`/`%Audio%` → `NON_CAMERA`) in `onUpgrade`. Update `upsertSession` and `loadAllSessions`.

#### 5. `app/src/main/java/com/jumpropeai/data/WorkoutHistoryRepository.kt` (**Modify**)
*   **Type / Scope:** JSON Persistence
*   **Proposed Changes:** Persist `sessionSource` in `writeSessionsAtomically` and restore in `readFromFileOrNull` using `runCatching { SessionSource.valueOf(...) }.getOrElse { SessionSource.inferFromModeLabel(modeLabel) }`.

#### 6. `app/src/main/java/com/jumpropeai/workout/SkillAcademyEngine.kt` (**Modify**)
*   **Type / Scope:** Progression Engine
*   **Proposed Changes:** Filter `evaluateSkillTree(sessions)` strictly to `sessionSource == SessionSource.LIVE_CAMERA && !modeLabel.startsWith("Video •")`.

#### 7. `app/src/test/java/com/jumpropeai/ProV6EngineTest.kt` (**Modify**) & `app/src/test/java/com/jumpropeai/ai/UiV82ContractsTest.kt` (**Create**)
*   **Type / Scope:** Phase 1 Unit Tests
*   **Proposed Changes:** Remove `GhostPacerEngine` assertions in `ProV6EngineTest.kt` (retaining `SplitBattleArenaEngine` and `420` SPM IJRC Pacemaker tests). Add `UiV82ContractsTest.kt` testing Pacemaker (`0 = OFF`, `1..29 → 30`, custom `300`, IJRC `500`), `SessionSource.inferFromModeLabel()`, SQLite v1→v2 backfill + legacy JSON fallback, and Live-Camera-only `SkillAcademyEngine` filtering.
*   **Phase 1 Gate:** `./gradlew :app:testDebugUnitTest --tests "com.jumpropeai.ProV6EngineTest" --tests "com.jumpropeai.ai.UiV82ContractsTest"` passes.

---

### Phase 2: Shared Skeleton Renderer, Live Play Cockpit, Settings & Live Log

#### 8. `app/src/main/java/com/jumpropeai/ui/shared/SkeletonStyleRenderer.kt` (**Create**)
*   **Type / Scope:** Shared Native-Canvas Vector Renderer & Pose Lookup Utility
*   **Proposed Changes:** Implement `SkeletonStyle` (`PRO_WIREFRAME`, `CYBER_ROBOT`, `BUNNY`, `NINJA`, `NEON_AURA`), `StudioPoseRenderMode` (`VIDEO_ONLY`, `SKELETON_ONLY`, `VIDEO_AND_POSE`), shared `findNearestPoseFrame(poseFrames, timestampMs)` binary search utility, and zero-allocation `SkeletonStyleRenderer` with proportional sizing from `destRect.width()` and chroma-safe `IceMint` (`#20E0C8`).

#### 9. `app/src/main/java/com/jumpropeai/ui/components/PoseOverlay.kt` (**Modify**)
*   **Type / Scope:** Compose Overlay Adapter
*   **Proposed Changes:** Accept `skeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME` and delegate to a remembered `SkeletonStyleRenderer` via `drawIntoCanvas { canvas -> renderer.draw(canvas.nativeCanvas, ...) }`.

#### 10. `app/src/main/java/com/jumpropeai/debug/SessionDiagnosticLogger.kt` (**Modify**)
*   **Type / Scope:** Zero-GC Log Reader
*   **Proposed Changes:** Keep zero-allocation `chunkBuffer` hot path unchanged. Add `suspend fun flushAndReadTailLines(maxLines: Int = 5_000, maxBytes: Int = 1_048_576): List<String>` on `Dispatchers.IO` and expose `activeLogFile(): File?` for direct streaming Copy/Share.

#### 11. `app/src/main/java/com/jumpropeai/ui/components/LiveLogDialog.kt` (**Create**)
*   **Type / Scope:** Full Live Log Dialog
*   **Proposed Changes:** Modal dialog loading `SessionDiagnosticLogger.flushAndReadTailLines()` into a `LazyColumn` with stable keys, auto-scroll toggle, live refresh while `isSessionRunning`, and file-backed Copy/Share actions.

#### 12. `app/src/main/java/com/jumpropeai/ui/JumpRopeViewModel.kt` (**Modify**)
*   **Type / Scope:** State Owner
*   **Proposed Changes:** Remove all Ghost Rival fields/methods; enforce `isSessionRunning`-gated Pacemaker start/stop (`0 = OFF`, `30..300` manual, `30..500` IJRC); assign `SessionSource.VIDEO_STUDIO` at line 1365 when saving Video Studio runs and `LIVE_CAMERA` / `NON_CAMERA` for live runs; add session-ephemeral `MutableStateFlow` properties `selectedSkeletonStyle` and `studioPoseRenderMode` with setters.

#### 13. `app/src/main/java/com/jumpropeai/ui/JumpRopeScreen.kt` (**Modify**)
*   **Type / Scope:** Live Play UI & Share Wiring
*   **Proposed Changes:** Apply semi-transparent styling (`alpha = 0.56f`) across Live Workout panels; implement `IDLE` → `RUNNING_MINIMAL` (`isSessionRunning && !isEcoMode`) ↔ `RUNNING_ECO` (`isSessionRunning && isEcoMode`, with 4s non-destructive tap-to-wake) → `PAUSED`; remove Ghost Rival UI; wire Live Diagnostics pill to `LiveLogDialog`; pass `poseFrames` and `selectedSkeletonStyle` into `ShareCardRequest` (lines 342–375).

#### 14. `app/src/main/java/com/jumpropeai/ui/components/WorkoutSettingsSheet.kt` (**Modify**) & `app/src/main/java/com/jumpropeai/ui/components/ProV6Dialogs.kt` (**Modify**)
*   **Type / Scope:** Settings & Skill Tree Dialog
*   **Proposed Changes:** Single-line `Thermal` badge (`Cool`/`Warm`/`Hot`, `maxLines = 1, softWrap = false`); 1-button dropdown pickers for Rope Type and Daily Jump Goal; remove Ghost Rival toggle; custom numeric Pacemaker input (`0–300` SPM, up to `500` in `IJRC_SPRINT`); add `"Calculated from Live Camera sessions only"` caption to `SkillAcademyDialog`.
*   **Phase 2 Gate:** `./gradlew :app:compileDebugKotlin :app:testDebugUnitTest` passes.

---

### Phase 3: Video Studio Player, Telemetry Graphs & Compact Tabs

#### 15. `app/src/main/java/com/jumpropeai/ui/studio/StudioVideoPlayer.kt` (**Create**)
*   **Type / Scope:** Fit-Inside Pillarbox Video Player
*   **Proposed Changes:** Extract `SyncedSlowMoVideoPlayer`. Compute fitted dimensions inside `BoxWithConstraints` (`fitW = min(maxW, maxH * aspect)`, `fitH = fitW / aspect`, fallback `9f / 16f` clamped `0.4f..2.5f`, portrait height `264.dp` expandable to `340.dp`) wrapping both `TextureView` and `PoseOverlay`. Release `Surface` in `onSurfaceTextureDestroyed`. Replace 4 speed chips with 1 dropdown (`0.25x`, `0.5x`, `0.75x`, `1.0x`). Add 3-mode pose toggle (`Video`, `Skeleton`, `Both`) and 5-style skeleton selector bar (hidden/disabled in `Video Only`).

#### 16. `app/src/main/java/com/jumpropeai/ui/studio/StudioTelemetryGraphs.kt` (**Create**)
*   **Type / Scope:** High-Precision Telemetry Graphs
*   **Proposed Changes:** Render **Step Speed vs Rope Rotation**, **VAR Rope**, and **Leg Drive** using synchronous peak-preserving min/max bucket decimation (`<= 180` points) and cached `Path`/gradient brushes inside `remember(result)`, with horizontal gridlines, peak callouts, and playhead cursor synced to `scrubTimeMs`.

#### 17. `app/src/main/java/com/jumpropeai/ui/components/VideoTelemetryCharts.kt` (**Modify**) & `app/src/main/java/com/jumpropeai/ui/components/VideoAnalyzerScreen.kt` (**Modify**)
*   **Type / Scope:** Video Studio Shell & Sub-Tabs
*   **Proposed Changes:** Delegate player and charts in `VideoTelemetryCharts.kt` to `StudioVideoPlayer` and `StudioTelemetryGraphs` (removing duplicate `findNearestPoseFrame`). Simplify Overview tab and compact `AI Form, Trick & Rhythm` card in Logs in `VideoAnalyzerScreen.kt`.
*   **Phase 3 Gate:** `./gradlew :app:compileDebugKotlin :app:testDebugUnitTest` passes.

---

### Phase 4: Export Matrix (`WorkoutCardRenderer`, `VideoWatermarkExporter`, `ShareCardDialog`) & History Fix

#### 18. `app/src/main/java/com/jumpropeai/share/WorkoutCardRenderer.kt` (**Modify**)
*   **Type / Scope:** Dynamic Telemetry Frame Renderer
*   **Proposed Changes:** Overload/update `renderDynamicTelemetryFrame()` to accept a reusable `Canvas` and `clearCanvas: Boolean = true` so backdrop and skeleton layers drawn prior to HUD are not wiped by `PorterDuff.Mode.CLEAR`.

#### 19. `app/src/main/java/com/jumpropeai/share/VideoWatermarkExporter.kt` (**Modify**) & `app/src/main/java/com/jumpropeai/ui/components/ShareCardDialog.kt` (**Modify**)
*   **Type / Scope:** Media3 Export Pipeline & Export UI
*   **Proposed Changes:**
    *   Add `VideoExportConfig` (`visualMode: ExportVisualMode` [`VIDEO_CLEAN`, `VIDEO_FULL_POSE`, `VIDEO_CORNER_SKELETON`, `SKELETON_ONLY`], `skeletonStyle`, `skeletonBackdrop` [`BLACK_000000`, `CHROMA_GREEN_00FF00`], `showHud`, `muteAudio`).
    *   Cap `DynamicTelemetryBitmapOverlay` bitmap to `<= 1080p`, reuse 1 `Bitmap` + `Canvas` + thread-local `SkeletonStyleRenderer`, bypass `80 ms` throttle when pose overlay is active, draw `VIDEO_CORNER_SKELETON` proportionally above the bottom-right Jumpvex watermark safe-zone, honor `showHud`, and run a `MediaExtractor` pre-scan forcing `setRemoveAudio(true)` if `muteAudio` is enabled or no `audio/mp4a-latm` track exists.
    *   Update `ShareCardDialog.kt` with the single 4-way `ExportVisualMode` selector, conditional 5-style + Black/Chroma-Green pickers, `HUD ON/OFF`, and `Audio ON/Mute` toggles.

#### 20. `app/src/main/java/com/jumpropeai/ui/components/HistoryTabScreen.kt` (**Modify**)
*   **Type / Scope:** History List UI
*   **Proposed Changes:** Add `Modifier.weight(1f, fill = false)` to the `modeLabel` `Surface` (line 537), set `maxLines = 1, softWrap = false` on `"Form ${session.formScore}%"`, and display a `"Studio"` pill on `SessionSource.VIDEO_STUDIO` rows.
*   **Phase 4 Gate:** Full verification suite passes (`./gradlew :app:testDebugUnitTest :app:assembleDebug :app:assembleRelease`).

### Verification Plan

*   **Compilation & Release Build:** `./gradlew :app:assembleDebug :app:assembleRelease` (Kotlin compilation, `lintVitalRelease`, R8 minification).
*   **Automated Unit & Benchmark Tests:** `./gradlew :app:testDebugUnitTest` (all existing 66 tests + `UiV82ContractsTest` + 64-video Heavy v18 benchmark).
*   **Manual On-Device Smoke Checks (Xiaomi Redmi Note 9, Android 12):**
    1.  Live Play: translucent HUD in `IDLE`, minimal HUD on Play, AMOLED blackout strictly after Play with safe wake, custom `0` / `180` / `300` Pacemaker (`500` in IJRC), single-line `Thermal` pill, 1-button Rope Type & Daily Goal pickers, smooth scrolling in `LiveLogDialog`.
    2.  Video Studio: unstretched portrait `9:16` and landscape `16:9` pillarbox playback aligned with all 5 skeleton styles, `0.25x–1.0x` speed dropdown, upgraded Speed / VAR / Leg Drive graphs, compact Overview & Logs, and exported MP4s across `ExportVisualMode` × `HUD ON/OFF` × `Black/Chroma-Green` × `Audio ON/Mute`.
    3.  History & Skill Tree: single-line `"Form **%"` pill and `"Studio"` badge in History; Live-Camera-only XP in Skill Tree.

--------------------------------------------------------------------------------

*Drafted and 5-Stage Reviewed with EGM*
