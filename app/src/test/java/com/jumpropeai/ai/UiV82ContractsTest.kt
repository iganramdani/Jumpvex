package com.jumpropeai.ai

import com.jumpropeai.audio.PacemakerMode
import com.jumpropeai.audio.PacemakerSynthesizer
import com.jumpropeai.data.SessionSource
import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.ui.shared.findNearestPoseFrame
import com.jumpropeai.workout.SkillAcademyEngine
import com.jumpropeai.workout.WorkoutModeType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UiV82ContractsTest {

    @Test
    fun pacemakerBoundsEnforceZeroOffCustom300AndIjrc500() {
        val pacer = PacemakerSynthesizer()

        // 0 turns Pacemaker OFF immediately
        pacer.configure(PacemakerMode.CADENCE_LOCK, 0)
        assertEquals(PacemakerMode.OFF, pacer.mode)
        assertEquals(0, pacer.targetRpm)

        // Sub-minimum positive value clamps up to 30 SPM
        pacer.configure(PacemakerMode.CADENCE_LOCK, 12)
        assertEquals(PacemakerMode.CADENCE_LOCK, pacer.mode)
        assertEquals(30, pacer.targetRpm)

        // Custom / non-IJRC modes cap at 300 SPM
        pacer.configure(PacemakerMode.CADENCE_LOCK, 350)
        assertEquals(300, pacer.targetRpm)

        pacer.configure(PacemakerMode.SPEED_LADDER, 420)
        assertEquals(300, pacer.targetRpm)

        // IJRC_SPRINT allows up to 500 SPM
        pacer.configure(PacemakerMode.IJRC_SPRINT, 460)
        assertEquals(460, pacer.targetRpm)

        pacer.configure(PacemakerMode.IJRC_SPRINT, 650)
        assertEquals(500, pacer.targetRpm)

        // Explicit OFF resets targetRpm to 0
        pacer.configure(PacemakerMode.OFF, 180)
        assertEquals(PacemakerMode.OFF, pacer.mode)
        assertEquals(0, pacer.targetRpm)
    }

    @Test
    fun sessionSourceInferenceClassifiesVideoStudioNonCameraAndLiveCamera() {
        assertEquals(SessionSource.VIDEO_STUDIO, SessionSource.inferFromModeLabel("Video • Dual-Tier VAR"))
        assertEquals(SessionSource.VIDEO_STUDIO, SessionSource.inferFromModeLabel("video • 30s Sprint"))
        assertEquals(SessionSource.NON_CAMERA, SessionSource.inferFromModeLabel("Pocket IMU • Free"))
        assertEquals(SessionSource.NON_CAMERA, SessionSource.inferFromModeLabel("Audio-Only • HIIT"))
        assertEquals(SessionSource.LIVE_CAMERA, SessionSource.inferFromModeLabel("Free Jump"))
        assertEquals(SessionSource.LIVE_CAMERA, SessionSource.inferFromModeLabel("IJRU 30s Sprint"))
    }

    @Test
    fun skillAcademyExcludesVideoStudioAndNonCameraSessions() {
        val videoSession = WorkoutSession(
            id = "v1",
            timestampMillis = 1_700_000_000_000L,
            modeLabel = "Video • Heavy VAR",
            modeType = WorkoutModeType.IJRU_SPEED_30S,
            jumpCount = 12_000,
            durationMs = 30_000L,
            averageRpm = 200,
            peakRpm = 240,
            estimatedCalories = 50.0,
            bestStreak = 500,
            trips = 0,
            formScore = 98,
            moveBreakdown = mapOf("Boxer Step" to 50, "Criss-Cross" to 80, "Running Man" to 300),
            sessionSource = SessionSource.VIDEO_STUDIO
        )
        val pocketSession = videoSession.copy(
            id = "p1",
            modeLabel = "Pocket IMU • Free",
            sessionSource = SessionSource.NON_CAMERA
        )
        val liveSession = WorkoutSession(
            id = "l1",
            timestampMillis = 1_700_000_010_000L,
            modeLabel = "Free",
            modeType = WorkoutModeType.FREE,
            jumpCount = 40,
            durationMs = 20_000L,
            averageRpm = 120,
            peakRpm = 135,
            estimatedCalories = 5.0,
            bestStreak = 40,
            trips = 0,
            formScore = 85,
            moveBreakdown = mapOf("Boxer Step" to 5),
            sessionSource = SessionSource.LIVE_CAMERA
        )

        val tree = SkillAcademyEngine.evaluateSkillTree(listOf(videoSession, pocketSession, liveSession))
        assertEquals(5, tree.size)
        assertFalse("Video/Pocket sessions must not unlock Tier 1", tree[0].unlocked)
        assertEquals(40, tree[0].progressPct)
        assertFalse("Video/Pocket sessions must not unlock Tier 2", tree[1].unlocked)
        assertFalse("Video/Pocket sessions must not unlock Tier 3", tree[2].unlocked)
        assertFalse("Video/Pocket sessions must not unlock Tier 4", tree[3].unlocked)
        assertFalse("Video/Pocket sessions must not unlock Tier 5", tree[4].unlocked)
        assertTrue("Live session progress should still be tracked", tree[1].progressPct in 30..35)
    }

    @Test
    fun skeletonStylesAndPoseLookupContractsHold() {
        assertEquals(5, SkeletonStyle.entries.size)
        assertEquals(3, StudioPoseRenderMode.entries.size)

        val frames = listOf(100L, 200L, 300L, 450L).map { ts ->
            PoseFrame(emptyMap(), ts, 720, 1280, false)
        }
        assertEquals(200L, findNearestPoseFrame(frames, 215L)?.timestampMs)
        assertEquals(300L, findNearestPoseFrame(frames, 285L)?.timestampMs)
        assertNull(findNearestPoseFrame(frames, 800L, maxDeltaMs = 120L))
        assertNull(findNearestPoseFrame(emptyList(), 100L))
    }
}
