package com.jumpropeai.ui

import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.TelemetryChartPoint
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.ui.studio.StudioErgonomics
import com.jumpropeai.ui.studio.StudioResultSubTab
import com.jumpropeai.ui.studio.TimelineMarkerType
import com.jumpropeai.video.VideoTelemetryEvent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Ui08StudioErgonomicsAndFrameStepTest {

    @Test
    fun `avatar skin bar is hidden by default and only shows when Bot and pose layer are active`() {
        assertFalse(
            "Default Pro wireframe must hide avatar skin bar",
            StudioErgonomics.shouldShowAvatarSkinBar(
                poseRenderMode = StudioPoseRenderMode.VIDEO_AND_POSE,
                selectedStyle = SkeletonStyle.PRO_WIREFRAME,
                botToggleEnabled = false
            )
        )
        assertFalse(
            "Video-only mode must hide avatar skin bar even if bot toggle was enabled",
            StudioErgonomics.shouldShowAvatarSkinBar(
                poseRenderMode = StudioPoseRenderMode.VIDEO_ONLY,
                selectedStyle = SkeletonStyle.SIGNATURE_JUMPVEX,
                botToggleEnabled = true
            )
        )
        assertTrue(
            "Bot active with pose layer must show avatar skin bar",
            StudioErgonomics.shouldShowAvatarSkinBar(
                poseRenderMode = StudioPoseRenderMode.VIDEO_AND_POSE,
                selectedStyle = SkeletonStyle.SIGNATURE_JUMPVEX,
                botToggleEnabled = true
            )
        )
        assertTrue(
            "Bot toggle on Skeleton-only mode must show avatar skin bar",
            StudioErgonomics.shouldShowAvatarSkinBar(
                poseRenderMode = StudioPoseRenderMode.SKELETON_ONLY,
                selectedStyle = SkeletonStyle.PRO_WIREFRAME,
                botToggleEnabled = true
            )
        )

        assertFalse(
            "AVATAR_SKIN_STYLES must exclude PRO_WIREFRAME",
            StudioErgonomics.AVATAR_SKIN_STYLES.contains(SkeletonStyle.PRO_WIREFRAME)
        )
        assertEquals(1, StudioErgonomics.AVATAR_SKIN_STYLES.size)
        assertFalse(StudioErgonomics.isBotAvatarStyle(SkeletonStyle.PRO_WIREFRAME))
        assertTrue(StudioErgonomics.isBotAvatarStyle(SkeletonStyle.SIGNATURE_JUMPVEX))

        val enabledBot = StudioErgonomics.toggleBotMode(
            currentStyle = SkeletonStyle.PRO_WIREFRAME,
            lastAvatarStyle = SkeletonStyle.SIGNATURE_JUMPVEX
        )
        assertEquals(SkeletonStyle.SIGNATURE_JUMPVEX, enabledBot)

        val disabledBot = StudioErgonomics.toggleBotMode(
            currentStyle = SkeletonStyle.SIGNATURE_JUMPVEX,
            lastAvatarStyle = SkeletonStyle.SIGNATURE_JUMPVEX
        )
        assertEquals(SkeletonStyle.PRO_WIREFRAME, disabledBot)
    }

    @Test
    fun `sub tabs auto hide during playback and return when paused`() {
        assertFalse(StudioErgonomics.shouldShowSubTabs(isPlaying = true))
        assertTrue(StudioErgonomics.shouldShowSubTabs(isPlaying = false))
    }

    @Test
    fun `frame stepping clamps bounds handles invalid inputs and infers fps step`() {
        // Invalid/zero duration safely returns 0
        assertEquals(0L, StudioErgonomics.stepFrameTimestampMs(100L, 0L, deltaFrames = 1))
        assertEquals(0L, StudioErgonomics.stepFrameTimestampMs(100L, -50L, deltaFrames = -1))

        // Invalid frameStepMs falls back to 33ms
        assertEquals(133L, StudioErgonomics.stepFrameTimestampMs(100L, 1_000L, deltaFrames = 1, frameStepMs = 0L))
        assertEquals(67L, StudioErgonomics.stepFrameTimestampMs(100L, 1_000L, deltaFrames = -1, frameStepMs = -10L))

        // Negative currentMs clamps before stepping
        assertEquals(0L, StudioErgonomics.stepFrameTimestampMs(-20L, 1_000L, deltaFrames = -1, frameStepMs = 33L))
        assertEquals(1_000L, StudioErgonomics.stepFrameTimestampMs(990L, 1_000L, deltaFrames = 1, frameStepMs = 33L))

        // Infer 60fps (~17ms) vs 30fps (~33ms) vs empty fallback
        assertEquals(33L, StudioErgonomics.inferFrameStepMs(emptyList()))
        val frames60 = (0..10).map { i ->
            PoseFrame(emptyMap(), timestampMs = (i * 16.67f).toLong(), imageWidth = 480, imageHeight = 360, isMirrored = false)
        }
        val step60 = StudioErgonomics.inferFrameStepMs(frames60)
        assertTrue("60fps step should be 16..18ms, got $step60", step60 in 16L..18L)

        val frames30 = (0..10).map { i ->
            PoseFrame(emptyMap(), timestampMs = i * 33L, imageWidth = 720, imageHeight = 1280, isMirrored = false)
        }
        assertEquals(33L, StudioErgonomics.inferFrameStepMs(frames30))
    }

    @Test
    fun `timeline markers coalesce trip zones exclude regular jumps and detect crossing`() {
        assertTrue(StudioErgonomics.extractTimelineMarkers(0L, emptyList(), emptyList()).isEmpty())

        val events = listOf(
            VideoTelemetryEvent(500L, 1, 140, 1, KineticMove.REGULAR, 0.2),
            VideoTelemetryEvent(1_200L, 2, 150, 2, KineticMove.CRISS_CROSS, 0.5),
            VideoTelemetryEvent(4_000L, 8, 180, 8, KineticMove.DOUBLE_UNDER, 1.4)
        )
        val points = listOf(
            TelemetryChartPoint(2_000L, 2f, 2f, 0f, 0.1f, isTripZone = true),
            TelemetryChartPoint(2_120L, 1f, 1f, 0f, 0.1f, isTripZone = true),
            TelemetryChartPoint(2_250L, 0.5f, 0.5f, 0f, 0.1f, isTripZone = true),
            TelemetryChartPoint(3_000L, 2.5f, 2.5f, 0f, 0.2f, isTripZone = false)
        )
        val markers = StudioErgonomics.extractTimelineMarkers(
            durationMs = 5_000L,
            events = events,
            points = points
        )
        // Expected: CRISS_CROSS @ 1200ms, 1 coalesced TRIP @ 2000ms, DOUBLE_UNDER @ 4000ms
        assertEquals(3, markers.size)
        assertEquals(TimelineMarkerType.TRICK, markers[0].type)
        assertEquals(1_200L, markers[0].timestampMs)
        assertEquals(TimelineMarkerType.TRIP, markers[1].type)
        assertEquals(2_000L, markers[1].timestampMs)
        assertEquals(TimelineMarkerType.TRICK, markers[2].type)
        assertEquals(4_000L, markers[2].timestampMs)
        assertTrue(markers.all { it.fraction in 0f..1f })

        // Forward and backward marker crossing for haptic tick
        assertNotNull(StudioErgonomics.findCrossedMarker(1_950L, 2_020L, markers))
        assertNotNull(StudioErgonomics.findCrossedMarker(2_050L, 1_980L, markers))
        assertNull(StudioErgonomics.findCrossedMarker(1_400L, 1_500L, markers))
        assertNull(StudioErgonomics.findCrossedMarker(2_000L, 2_000L, markers))
    }

    @Test
    fun `athlete priority sub tabs order and labels match spec`() {
        assertEquals(
            listOf(
                StudioResultSubTab.OVERVIEW,
                StudioResultSubTab.SPEED,
                StudioResultSubTab.TRICKS,
                StudioResultSubTab.VAR_LAB
            ),
            StudioErgonomics.ATHLETE_PRIORITY_SUB_TABS
        )
        assertEquals(
            listOf("Overview", "Speed", "Tricks", "VAR Lab"),
            StudioErgonomics.ATHLETE_PRIORITY_SUB_TABS.map { it.label }
        )
    }

    @Test
    fun `analysis stage label deduplicates embedded percentages to single clean status`() {
        for (raw in listOf(
            "Heavy VAR (42%)",
            "Fast Hybrid (99%)",
            "Scanning (100%)",
            "Skipping idle frame (15%)",
            "Processing video...",
            "",
            null
        )) {
            val formatted = StudioErgonomics.formatAnalysisStageLabel(raw)
            assertEquals("Analyzing Video...", formatted)
            assertFalse("Must not duplicate % inside stage label: $formatted", formatted.contains("%"))
        }

        val custom = StudioErgonomics.formatAnalysisStageLabel("[1/2] Pro Precision (45%)")
        assertFalse(custom.contains("%"))
        assertTrue(custom.startsWith("[1/2]"))
    }
}
