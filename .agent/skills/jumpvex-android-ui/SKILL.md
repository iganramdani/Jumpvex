---
name: jumpvex-android-ui
description: Enforce Jumpvex Jetpack Compose design system, AMOLED glanceability, Pure Freestyle Studio UX, workout lifecycle guards (WakeLock, Foreground Service, orientation lock), HITL correction UX, and Watermark Zero-Touch Media3 exports. Use whenever editing Android UI screens, ViewModels, Studio playback controls, or Media3 export pipelines.
---
# Jumpvex Android UI, Lifecycle, and Media3 Export

Deliver glanceable, zero-layout-shift Pure Freestyle workout and Studio interfaces with rock-solid recording lifecycles and clean Media3 exports.

## When to Use

- Editing Jetpack Compose screens, HUD overlays, Video Studio playback/correction UI, `JumpRopeViewModel.kt`, or Media3 video export pipelines.

## Steps

1. **Apply the Design System:** Use Deep Midnight `#0D1321` / `#151D2E` surfaces, Ice Mint `#2EE59D` + Sky Mint `#38BDF8` accents, tabular numerals (`tnum`), AMOLED high-contrast counters readable from 2-3 m, touch targets `>= 48.dp`, and **International English** UI strings (zero emojis in code).
2. **Enforce Pure Freestyle Studio & Lifecycle Guards:** Keep 100% Pure Freestyle UX (zero IJRC/IJRU tabs or strings), enable `FLAG_KEEP_SCREEN_ON` and `SCREEN_ORIENTATION_LOCKED` on 3-2-1 countdown start (restore on end), and run active sessions inside a `camera|microphone` Foreground Service.
3. **Keep Probabilistic UX Calm and Controllable:** Cap active cards to 2-3 fixed-height slots (zero layout shift), preserve `[-1]/[+1] Frame` manual stepping, `"24-ch"` copy everywhere, and gate `.jvxfix` exports to `+-1.5 s` (24-ch GZIP, zero PII, explicit `userConsentConfirmed == true`).
4. **Watermark Zero-Touch & Media3 Export Rules:** NEVER modify `WorkoutCardRenderer.kt` or `WatermarkTemplate.JUMPVEX_SIGNATURE`. Auto-pause `StudioVideoPlayer` (`forcePause = true`) whenever `ShareCardDialog` is open, keep `O(log N)` frame lookup in `VideoWatermarkExporter.kt`, and enforce `>= 48dp` top and `>= 16dp` left safe-zone padding on 9:16 exports.

## Gotchas

- **Allocations in draw loops:** Pre-allocate reusable buffers for skeleton, catenary arc, and hologram overlays so `check_zero_gc.py` stays green.
- **MIUI/HyperOS screen dimming:** Always acquire `FLAG_KEEP_SCREEN_ON` before countdown completes, not after recording starts.

## Promoted Fixes
- [UI-05] Enforce WakeLock and orientation lock during active workouts.
- [UI-08] Auto-hide sub-tabs during playback, pause on +/-1 frame step with haptic tick, and hide avatar bar until Bot is active.
- [UI-09] Enforce >=48dp top and >=16dp left safe-zone watermark padding on 9:16 Media3 exports.
- [UI-10] Watermark Zero-Touch on Jumpvex Signature, auto-pause StudioVideoPlayer during ShareCardDialog/export, Zero-Video StudioNeuralAnalysisVisualizer loading, and 100% Pure Freestyle Studio mode.
