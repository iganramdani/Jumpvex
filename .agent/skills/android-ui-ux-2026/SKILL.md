---
name: android-ui-ux-2026
description: Design, audit, and upgrade Android Jetpack Compose UI/UX using 2026 standards including Material 3 Expressive (M3E), Android 16 edge-to-edge WindowInsets, adaptive layouts, WCAG AA accessibility, anti-fake-Material rules, Zero-Clutter ergonomics, and lightweight Zero-GC Compose Canvas animations. Use whenever designing new Android screens, reviewing screenshots or layouts, upgrading visuals, fixing dead space or cramped controls, optimizing AMOLED dark themes, or building smooth 60 FPS Compose UIs for mid-range devices.
---
# Android UI/UX 2026

Design and refine modern Android Jetpack Compose interfaces that combine 2026 Material 3 Expressive polish, Android 16 edge-to-edge compliance, high-contrast accessibility, and lightweight 60 FPS performance on mid-range hardware.

## When to Use

- Designing or refactoring Jetpack Compose screens, navigation bars, dialogs, or interactive cards.
- Reviewing Android screenshots or mockups for visual hierarchy, dead space, clutter, or ergonomics.
- Upgrading legacy dark or flat Material layouts to Material 3 Expressive (M3E) and Android 16 (API 36) standards.
- Building AMOLED fitness, camera, video studio, or social-export UIs that must stay smooth on mid-range ARM64 devices.

## Steps

### 1. Apply Material 3 Expressive (M3E) with Restraint

- Use expressive color, shape morphing, emphasized typography, and spring-based motion (`Spring.DampingRatioMediumBouncy`) to direct attention to primary actions and live metrics.
- Prefer modern M3E patterns where they clarify intent: SplitButton for primary action plus format/option menu, ButtonGroup for 2 to 4 related toggles, FloatingToolbar for contextual media controls, and expressive/wavy progress indicators for active jobs.
- Enforce **anti-fake-Material** discipline: do not wrap every section in a rounded card, do not turn every control into a pill, do not apply the primary accent color everywhere, do not stack shadows on dark surfaces, and never place multiple competing primary CTAs or FABs on the same screen.

### 2. Enforce Android 16 Edge-to-Edge and Adaptive Ergonomics

- Call `enableEdgeToEdge()` and manage safe areas strictly through Compose `WindowInsets` (`systemBars`, `ime`, `safeDrawing`, `displayCutout`). Never hardcode status-bar or navigation-bar padding.
- Keep primary actions in the lower thumb zone, preserve full Predictive Back gesture behavior on every screen and modal, and design structurally for window width classes (`Compact < 600dp`, `Medium 600-839dp`, `Expanded >= 840dp`).
- Eliminate **Zero-Clutter** and **Dead-Space** failures: cap primary mode selectors to 2 or 3 genuinely distinct choices (cut redundant placebo tabs), auto-hide secondary controls during active playback or workouts, and fill large empty viewport voids during loading or idle states with meaningful live telemetry, pipeline progress stages, or actionable guidance.

### 3. Build Layered AMOLED Depth and Broadcast Readability

- Structure dark themes with clear tonal depth (`base` -> `surface` -> `elevated`) separated by subtle `1.dp` borders and restrained accent glow rather than flat black boxes.
- Use tabular numerals (`fontFeatureSettings = "tnum"`) on every changing counter, timer, percentage, or RPM readout so digits never jitter horizontally.
- For athletic, camera, or video-export flows, maintain high AMOLED contrast readable from 2 to 3 meters, pair hero numbers with concise labels, and protect 9:16 export safe zones (`>= 48.dp` top, `>= 16.dp` left/right) so overlays are never clipped by TikTok, Reels, or Shorts UI.

### 4. Keep Animations Zero-GC and Mid-Range Friendly

- Replace heavy background video decoding or continuous `Bitmap` preview copies during analysis or export with pure Compose `Canvas` animations (`rememberInfiniteTransition`, orbital progress rings, waveform bars) so CPU and RAM remain dedicated to core processing.
- Avoid per-frame allocations inside `Canvas` draw scopes and throttle secondary HUD redraws to 10 to 15 Hz when device thermal status rises.
- Pair key state transitions (mode switches, tab changes, completion states) with subtle `LocalHapticFeedback` cues and honor system reduced-motion settings.

### 5. Verify Accessibility and Release Readiness

- Guarantee `>= 48.dp x 48.dp` touch targets on all interactive controls, WCAG AA contrast (`>= 4.5:1` normal text, `>= 3:1` large text and UI components), `sp` font sizing (`>= 12.sp` body floor), and `contentDescription` semantics on icon-only controls.
- Never rely on color alone to communicate state; pair color shifts with clear status text (`DONE`, `ACTIVE`, `NEXT`) or iconography.
- After editing Compose code, verify brace/parenthesis balance, run any Zero-GC or lint checks in the project, and inspect a rendered visual mockup when making major layout changes.

## Gotchas

- **Over-decorating with M3E:** Expressive shapes and gradients hurt usability if they slow down scanning; every flourish must improve hierarchy or clarity.
- **Duplicate or placebo tabs:** Before keeping 4+ segmented buttons on a narrow phone screen, verify that each tab changes real underlying behavior; merge or remove redundant options.
- **Hidden CPU drains in loading screens:** Rendering live video frames or unpaused `MediaPlayer` instances behind loading or export modals causes thermal spikes and frame drops on mid-range devices.
- **Hardcoded bar padding:** Fixed top/bottom `dp` spacers break on Android 15/16 edge-to-edge devices and 3-button vs gesture navigation bars; always use `WindowInsets`.
