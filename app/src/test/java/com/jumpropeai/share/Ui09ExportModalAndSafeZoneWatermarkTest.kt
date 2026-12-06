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
}
