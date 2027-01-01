package com.jumpropeai.share

import com.jumpropeai.ai.KineticMove
import com.jumpropeai.video.VideoTelemetryEvent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Ui09ExportModalAndSafeZoneWatermarkTest {

    @Test
    fun `transparent sticker theme label uses PNG Sticker for single line pill fit`() {
        assertEquals("PNG Sticker", CardTheme.TRANSPARENT_STICKER.label)
    }

    @Test
    fun `export modal separates Photo and Video tabs and defaults cleanly`() {
        assertEquals(listOf(ExportModalTab.PHOTO, ExportModalTab.VIDEO), ExportModalTab.entries)
        assertEquals("Photo", ExportModalTab.PHOTO.label)
        assertEquals("Video", ExportModalTab.VIDEO.label)
        assertEquals(ExportModalTab.VIDEO, VideoExportPolicy.defaultModalTab(hasSourceVideo = true))
        assertEquals(ExportModalTab.PHOTO, VideoExportPolicy.defaultModalTab(hasSourceVideo = false))
    }

    @Test
    fun `three hud presets stay inside safe zone bounds without overlapping top logo`() {
        assertEquals(
            listOf("Top-Stack", "Bottom-Card", "Minimal Corner"),
            HudPositionPreset.entries.map { it.label }
        )

        for ((w, h) in listOf(1080 to 1920, 720 to 1280, 1920 to 1080)) {
            val safe = VideoExportPolicy.computeSafeZonePadding(w, h)
            val topRect = VideoExportPolicy.computeHudPresetRect(w, h, HudPositionPreset.TOP_STACK)
            val botRect = VideoExportPolicy.computeHudPresetRect(w, h, HudPositionPreset.BOTTOM_CARD)
            val minRect = VideoExportPolicy.computeHudPresetRect(w, h, HudPositionPreset.MINIMAL_CORNER)

            for (rect in listOf(topRect, botRect, minRect)) {
                assertTrue("rect.left >= safe left on ${w}x${h}", rect.left >= safe.leftPx - 0.5f)
                assertTrue("rect.top >= safe top on ${w}x${h}", rect.top >= safe.topPx - 0.5f)
                assertTrue("rect.right <= w on ${w}x${h}", rect.right <= w.toFloat() + 0.5f)
                assertTrue("rect.bottom <= h on ${w}x${h}", rect.bottom <= h.toFloat() + 0.5f)
                assertTrue("rect positive size on ${w}x${h}", rect.right > rect.left && rect.bottom > rect.top)
            }

            assertTrue("Top-Stack sits in top half on ${w}x${h}", topRect.bottom <= h * 0.45f)
            assertTrue("Bottom-Card sits in bottom half on ${w}x${h}", botRect.top >= h * 0.50f)
            assertTrue(
                "Minimal Corner stays compact on ${w}x${h}",
                (minRect.right - minRect.left) <= w * 0.50f && (minRect.bottom - minRect.top) <= h * 0.16f
            )
            assertTrue("Minimal Corner anchors near bottom on ${w}x${h}", minRect.top >= h * 0.70f)
        }
    }

    @Test
    fun `target export dimensions preserve orientation enforce even sizes and never upscale`() {
        assertEquals(
            720 to 1280,
            VideoExportPolicy.computeTargetExportDimensions(1080, 1920, ExportResolutionPreset.FAST_SHARE_720P)
        )
        assertEquals(
            1280 to 720,
            VideoExportPolicy.computeTargetExportDimensions(1920, 1080, ExportResolutionPreset.FAST_SHARE_720P)
        )
        assertEquals(
            1080 to 1920,
            VideoExportPolicy.computeTargetExportDimensions(2160, 3840, ExportResolutionPreset.HQ_1080P)
        )
        // Low-res clip must never upscale
        assertEquals(
            480 to 854,
            VideoExportPolicy.computeTargetExportDimensions(480, 854, ExportResolutionPreset.FAST_SHARE_720P)
        )
        // Invalid dimensions fall back safely to positive even dimensions
        val fallback = VideoExportPolicy.computeTargetExportDimensions(0, -10, ExportResolutionPreset.FAST_SHARE_720P)
        assertTrue(fallback.first > 0 && fallback.second > 0)
        assertEquals(0, fallback.first % 2)
        assertEquals(0, fallback.second % 2)

        // [P1-13] Tall 19.5:9 (1080x2340) Redmi Note 9 clip MUST stay within maxLongEdgePx (<= 1920 for MTK H.264)
        val tall1080 = VideoExportPolicy.computeTargetExportDimensions(1080, 2340, ExportResolutionPreset.HQ_1080P)
        assertTrue("Tall 1080p long edge must be <= 1920, got $tall1080", maxOf(tall1080.first, tall1080.second) <= 1920)
        assertEquals(0, tall1080.first % 2)
        assertEquals(0, tall1080.second % 2)
        val srcAspect = 1080f / 2340f
        val outAspect = tall1080.first.toFloat() / tall1080.second.toFloat()
        assertEquals("Aspect ratio must be preserved on 1080x2340", srcAspect, outAspect, 0.01f)

        val tall720 = VideoExportPolicy.computeTargetExportDimensions(1080, 2340, ExportResolutionPreset.FAST_SHARE_720P)
        assertTrue("Tall 720p long edge must be <= 1280, got $tall720", maxOf(tall720.first, tall720.second) <= 1280)
        assertEquals(0, tall720.first % 2)
        assertEquals(0, tall720.second % 2)
    }

    @Test
    fun `export eta estimates 720p faster than 1080p handles zero duration and counts down`() {
        val eta720 = VideoExportPolicy.estimateExportEtaSeconds(30_000L, ExportResolutionPreset.FAST_SHARE_720P, hasPoseOverlay = true)
        val eta1080 = VideoExportPolicy.estimateExportEtaSeconds(30_000L, ExportResolutionPreset.HQ_1080P, hasPoseOverlay = true)
        assertTrue("720p Fast Share ETA ($eta720) must be < 1080p HQ ($eta1080)", eta720 < eta1080)

        val etaClean = VideoExportPolicy.estimateExportEtaSeconds(30_000L, ExportResolutionPreset.FAST_SHARE_720P, hasPoseOverlay = false)
        assertTrue("Pose overlay ETA ($eta720) >= clean ($etaClean)", eta720 >= etaClean)

        val etaHalf = VideoExportPolicy.estimateExportEtaSeconds(30_000L, ExportResolutionPreset.HQ_1080P, hasPoseOverlay = true, progressPct = 50)
        assertTrue("Progress 50% ETA ($etaHalf) <= 0% ETA ($eta1080)", etaHalf <= eta1080)
        assertEquals(0, VideoExportPolicy.estimateExportEtaSeconds(30_000L, ExportResolutionPreset.HQ_1080P, hasPoseOverlay = true, progressPct = 100))

        // Zero/negative duration safety
        val etaZero = VideoExportPolicy.estimateExportEtaSeconds(0L, ExportResolutionPreset.FAST_SHARE_720P, hasPoseOverlay = false)
        assertTrue(etaZero >= 1)
        assertTrue(VideoExportPolicy.formatExportEta(etaZero).startsWith("~"))
        assertEquals("Done", VideoExportPolicy.formatExportEta(0))
    }

    @Test
    fun `watermark alpha gates cleanly to intro and milestone windows only`() {
        val events = (1..60).map { j ->
            VideoTelemetryEvent(
                timestampMs = j * 300L, // Jump #50 happens at 15,000ms
                jumpNumber = j,
                currentRpm = 180,
                currentStreak = j,
                move = KineticMove.REGULAR,
                calories = j * 0.1
            )
        }

        // Always-on mode stays 1.0f
        assertEquals(
            1.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.ALWAYS_ON, 5_000L, 20_000L, events),
            1e-5f
        )

        // Intro window: visible at 0ms & 1500ms, fading around 2800ms
        assertEquals(
            1.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 0L, 20_000L, events),
            1e-5f
        )
        assertEquals(
            1.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 1_500L, 20_000L, events),
            1e-5f
        )
        val fadeIntro = VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 2_800L, 20_000L, events)
        assertTrue("Intro fade at 2800ms should be in (0, 1), got $fadeIntro", fadeIntro in 0.01f..0.99f)

        // Mid-workout outside intro & milestones -> hidden (0.0f)
        assertEquals(
            0.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 5_000L, 20_000L, events),
            1e-5f
        )

        // Milestone #50 at 15,000ms -> visible at 15,000ms & 16,000ms, then gone at 17,500ms
        assertEquals(
            1.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 15_000L, 20_000L, events),
            1e-5f
        )
        assertEquals(
            1.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 16_000L, 20_000L, events),
            1e-5f
        )
        assertEquals(
            0.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 17_500L, 20_000L, events),
            1e-5f
        )

        // Empty events & negative timestamp safety
        assertEquals(
            0.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, -100L, 20_000L, emptyList()),
            1e-5f
        )
        assertEquals(
            0.0f,
            VideoExportPolicy.computeWatermarkAlpha(WatermarkVisibilityMode.INTRO_AND_MILESTONE, 5_000L, 20_000L, emptyList()),
            1e-5f
        )
    }

    @Test
    fun `safe zone padding on 9_16 enforces at least 48dp top and 16dp left within 8 percent ceiling`() {
        val portrait916 = listOf(720 to 1280, 1080 to 1920, 2160 to 3840)
        for ((w, h) in portrait916) {
            val safe = VideoExportPolicy.computeSafeZonePadding(w, h)
            val dp = w.toFloat() / 360f
            assertTrue("Top safe zone >= 48dp on ${w}x${h}", safe.topPx >= 48f * dp - 0.1f)
            assertTrue("Left safe zone >= 16dp on ${w}x${h}", safe.leftPx >= 16f * dp - 0.1f)

            val layout = computeEdgeAnchoredHudLayout(w, h, overlayScale = 1.0f)
            assertTrue("Layout marginTop >= 48dp on ${w}x${h}", layout.marginTop >= 48f * dp - 0.1f)
            assertTrue("Layout marginX >= 16dp on ${w}x${h}", layout.marginX >= 16f * dp - 0.1f)
            assertTrue("Layout marginTop <= 8% height on ${w}x${h}", layout.marginTop <= h * 0.08f)
            assertTrue("Layout marginX <= 8% width on ${w}x${h}", layout.marginX <= w * 0.08f)
        }
        assertFalse(WatermarkVisibilityMode.INTRO_AND_MILESTONE == WatermarkVisibilityMode.ALWAYS_ON)
    }

    @Test
    fun `ui10 consolidates watermark templates into single Jumpvex Signature identity`() {
        assertEquals(listOf(WatermarkTemplate.JUMPVEX_SIGNATURE), WatermarkTemplate.entries)
        assertEquals("Jumpvex Signature", WatermarkTemplate.JUMPVEX_SIGNATURE.label)
    }

    @Test
    fun `ui10 signature telemetry snapshot computes 5s splits rhythm on-pace sparkline and final score alpha`() {
        // 30s steady sprint: 1 jump every 300ms (200 RPM) from 300ms to 27,000ms (90 jumps)
        val events = (1..90).map { j ->
            VideoTelemetryEvent(
                timestampMs = j * 300L,
                jumpNumber = j,
                currentRpm = 200 + (j / 30) * 10,
                currentStreak = j,
                move = KineticMove.REGULAR,
                calories = j * 0.12
            )
        }

        val mid = VideoExportPolicy.computeSignatureTelemetrySnapshot(
            events = events,
            presentationTimeMs = 15_000L,
            totalDurationMs = 30_000L
        )
        assertEquals(6, mid.splitJumps.size)
        assertTrue("First 3 splits should be populated at 15s", mid.splitJumps[0] > 0 && mid.splitJumps[1] > 0 && mid.splitJumps[2] > 0)
        assertEquals("Splits past 15s should still be 0", 0, mid.splitJumps[4])
        assertTrue("Steady 300ms intervals must yield high rhythm >= 95%", mid.rhythmConsistencyPct >= 95)
        assertTrue("On-pace projection for 30s should be >= current jump count", mid.onPaceTargetJumps >= 50)
        assertTrue("Sparkline should be populated", mid.sparklineCount == VideoExportPolicy.SIGNATURE_SPARKLINE_POINTS)
        assertEquals("Mid-video final score card alpha must be 0", 0f, mid.finalScoreAlpha, 1e-5f)

        // Closing 2.5s window (27,500ms..30,000ms) fades in Final Score Summary Card
        val fadeIn = VideoExportPolicy.computeFinalScoreCardAlpha(27_675L, 30_000L)
        assertTrue("Final score card fade-in should be in (0, 1), got $fadeIn", fadeIn in 0.01f..0.99f)
        assertEquals(1.0f, VideoExportPolicy.computeFinalScoreCardAlpha(29_000L, 30_000L), 1e-5f)

        // Short < 5s video must not display closing card
        assertEquals(0f, VideoExportPolicy.computeFinalScoreCardAlpha(3_500L, 4_000L), 1e-5f)

        // Empty events safety
        val emptySnap = VideoExportPolicy.computeSignatureTelemetrySnapshot(emptyList(), 5_000L, 30_000L)
        assertEquals(-1, emptySnap.activeSplitIndex)
        assertEquals(0, emptySnap.rhythmConsistencyPct)
        assertEquals(0, emptySnap.sparklineCount)
    }
}
