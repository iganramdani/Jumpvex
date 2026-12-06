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

## Promoted Fixes
- [UI-08]: Hide Video Studio avatar skin bar until Bot is active, auto-hide sub-tabs during playback, pause playback on +/-1 frame step with haptic tick, and strip duplicate % from analysis stage labels
