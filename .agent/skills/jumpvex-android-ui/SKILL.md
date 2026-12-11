---
name: jumpvex-android-ui
description: Enforce Jumpvex Jetpack Compose design system, AMOLED glanceability, workout lifecycle guards (WakeLock, Foreground Service, orientation lock), HITL correction UX, and Media3 video export watermarks. Use whenever editing Android UI screens, ViewModels, Studio playback controls, or Media3 export pipelines.
---
# Jumpvex Android UI, Lifecycle, and Media3 Export

Deliver glanceable, zero-layout-shift workout and Studio interfaces with rock-solid recording lifecycles and clean Media3 exports.

## When to Use

- Editing Jetpack Compose screens, HUD overlays, Video Studio playback/correction UI, `JumpRopeViewModel.kt`, or Media3 video export pipelines.

## Steps

1. **Apply the Design System:** Use Deep Midnight `#0D1321` surfaces, Ice Mint `#2EE59D` primary accents, AMOLED high-contrast counters readable from 2-3 m, touch targets `>= 48.dp`, and **International English** UI strings.
2. **Enforce Workout Lifecycle Guards:** Enable `FLAG_KEEP_SCREEN_ON` and `SCREEN_ORIENTATION_LOCKED` on 3-2-1 countdown start (restore on end), and run active sessions inside a `camera|microphone` Foreground Service.
3. **Keep Probabilistic UX Calm and Controllable:** Cap active cards to 2-3 fixed-height slots (zero layout shift), display stage progress instead of generic spinners, preserve `[-1]/[+1] Frame` manual stepping, and gate `.jvxfix` exports to `+-1.5 s` (20-ch GZIP, zero PII, explicit `userConsentConfirmed == true`).
4. **Follow Media3 Export Rules:** Separate Photo vs Video export tabs, scale 720p/1080p cleanly via Media3, enforce `>= 48dp` top and `>= 16dp` left safe-zone padding on 9:16 exports, and gate the brand watermark to Intro and Milestones by default.

## Gotchas

- **Allocations in draw loops:** Pre-allocate reusable buffers for skeleton, catenary arc, and hologram overlays so `check_zero_gc.py` stays green.
- **MIUI/HyperOS screen dimming:** Always acquire `FLAG_KEEP_SCREEN_ON` before countdown completes, not after recording starts.

## Promoted Fixes
- [UI-05] Enforce WakeLock and orientation lock during active workouts.
- [UI-08] Auto-hide sub-tabs during playback, pause on +/-1 frame step with haptic tick, and hide avatar bar until Bot is active.
- [UI-09] Enforce >=48dp top and >=16dp left safe-zone watermark padding on 9:16 Media3 exports.
- [UI-10] Unified single-identity Jumpvex Signature watermark, auto-pause StudioVideoPlayer during ShareCardDialog/export, Zero-Video StudioNeuralAnalysisVisualizer loading (1 initial thumbnail only), and streamlined 2-tab Studio mode (JumpRope | IJRC Speed).
