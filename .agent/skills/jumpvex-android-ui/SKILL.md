---
name: jumpvex-android-ui
description: Android UI/UX design system, workout lifecycle guards, and Media3 video export guidelines for Jumpvex.
---

# Jumpvex Android UI/UX & Media3 Skill

## Visual Design System
- **Primary Palette:** Deep Midnight `#0D1321` (background/surface) + Ice Mint `#2EE59D` (primary accent, active counters, AMOLED-high-contrast telemetry).
- **Glanceability (2–3 m):** Primary jump counter must use high-contrast AMOLED typography readable from 2–3 meters.
- **Accessibility / Touch Targets:** Every interactive button, toggle, and control MUST have a minimum touch target of `>= 48.dp`.
- **Language:** All Android UI strings must be in **International English**.

## Workout Lifecycle & Hardware Guards
- **Screen WakeLock:** Enable `WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON` as soon as the 3-2-1 countdown starts (prevents MIUI/HyperOS dimming).
- **Foreground Service:** Active recording/analysis sessions must run with Foreground Service types `camera|microphone` declared and active.
- **Orientation Lock:** Automatically lock orientation (`ActivityInfo.SCREEN_ORIENTATION_LOCKED`) on 3-2-1 countdown start and restore on session end so accidental rotation never tears down CameraX.

## Media3 Video Export & Watermark
- **Golden-Ratio Top-Left Watermark:** Align the Jumpvex watermark to the top-left golden-ratio safe inset across all export resolutions (`720p`, `1080p`, `4K`) and aspect ratios (`9:16`, `16:9`, `1:1`), scaling proportionally to the shorter edge.

## Probabilistic AI States & Layout Constraints
- **Layout Constraint Engine:** Cap active HUD/Studio cards to `2–3` per screen with fixed-height slots (`zero layout shift` during live telemetry or analysis updates) and place confirmation/export actions in bottom sheets.
- **Probabilistic AI States (Offline CV/DSP):**
  - **Progressive Thinking:** Show concise stage progress (e.g., pose -> audio -> VAR) instead of generic spinners.
  - **Low Confidence / Ambiguous:** Offer 1-tap disambiguation/recovery cues (e.g., step back, switch scan mode) without forcing a full session restart.
  - **Correction & HITL (`[SIG-08]`):** Support inline jump-count/peak correction and explicit-consent `.jvxfix` export.
  - **Deterministic Escape Hatch:** Always keep manual frame-step (`[-1]/[+1] Frame`) and manual controls accessible when automated detection is uncertain.

## Promoted Fixes
- [UI-08]: Hide Video Studio avatar skin bar until Bot is active, auto-hide sub-tabs during playback, pause playback on +/-1 frame step with haptic tick, and strip duplicate % from analysis stage labels
- [UI-01]: Render 3D rope catenary phase arc, Athlete HUD metrics, and athlete-friendly Studio labels without allocating in the draw loop.
- [UI-02]: Throttle secondary UI rendering to 10-15 Hz under thermal stress while keeping AI inference locked to 33.3 ms and AudioFormCoach responsive.
- [UI-03]: Show soft orange border overlay and debounced step-back voice alert on tracking loss.
- [UI-05]: Enforce WakeLock and orientation lock during active jump workouts to prevent screen sleep or mid-session rotation resets.
- [UI-06]: Keep Core-First UX Labs layout focused on primary jump metrics before secondary diagnostics.
- [UI-07]: Render Core-Chain 2D skeleton and Hologram Bot overlay with pre-allocated reusable buffers.
- [UI-09]: Separate Export Modal into Photo vs Video tabs, enforce >=48dp top and >=16dp left safe-zone padding on 9:16 Media3 exports, gate brand watermark to Intro & Milestones by default, and scale 720p/1080p via Media3.
