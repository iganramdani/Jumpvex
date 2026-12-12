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
        assertEquals(8, SkeletonStyle.entries.size)
        assertEquals(3, StudioPoseRenderMode.entries.size)

        val frames = listOf(100L, 200L, 300L, 450L).map { ts ->
            PoseFrame(emptyMap(), ts, 720, 1280, false)
        }
        assertEquals(200L, findNearestPoseFrame(frames, 215L)?.timestampMs)
        assertEquals(300L, findNearestPoseFrame(frames, 285L)?.timestampMs)
        assertNull(findNearestPoseFrame(frames, 800L, maxDeltaMs = 120L))
        assertNull(findNearestPoseFrame(emptyList(), 100L))
    }

    @Test
    fun kenneyHeadSpecMapsExactlyFourStylesOneToOne() {
        val spec = com.jumpropeai.ui.shared.KenneyHeadSpec
        val allPaths = spec.allRequiredAssetPaths()
        assertEquals("Exactly 4 styles x 2 expressions = 8 PNGs", 8, allPaths.size)
        assertEquals(8, allPaths.toSet().size)

        // All 4 Kenney styles map 1:1 to head & headFocus PNGs
        assertEquals("characters/kenney/robot_head.png", spec.assetPathFor(SkeletonStyle.CYBER_ROBOT, false))
        assertEquals("characters/kenney/robot_headFocus.png", spec.assetPathFor(SkeletonStyle.CYBER_ROBOT, true))
        assertEquals("characters/kenney/male_adv_head.png", spec.assetPathFor(SkeletonStyle.KENNEY_ADVENTURER, false))
        assertEquals("characters/kenney/male_adv_headFocus.png", spec.assetPathFor(SkeletonStyle.KENNEY_ADVENTURER, true))
        assertEquals("characters/kenney/female_per_head.png", spec.assetPathFor(SkeletonStyle.KENNEY_ATHLETE, false))
        assertEquals("characters/kenney/female_per_headFocus.png", spec.assetPathFor(SkeletonStyle.KENNEY_ATHLETE, true))
        assertEquals("characters/kenney/zombie_head.png", spec.assetPathFor(SkeletonStyle.KENNEY_ZOMBIE, false))
        assertEquals("characters/kenney/zombie_headFocus.png", spec.assetPathFor(SkeletonStyle.KENNEY_ZOMBIE, true))

        // All 4 vector-only styles return null
        for (vectorStyle in listOf(
            SkeletonStyle.PRO_WIREFRAME,
            SkeletonStyle.BUNNY,
            SkeletonStyle.NINJA,
            SkeletonStyle.NEON_AURA
        )) {
            assertNull(spec.assetPathFor(vectorStyle, false))
            assertNull(spec.assetPathFor(vectorStyle, true))
        }

        // Verify all 8 PNG assets physically exist under src/main/assets/
        val assetsRoot = listOf(
            java.io.File("src/main/assets"),
            java.io.File("app/src/main/assets")
        ).firstOrNull { it.isDirectory }
        assertTrue("src/main/assets directory must exist", assetsRoot != null)
        for (relPath in allPaths) {
            val f = java.io.File(assetsRoot!!, relPath)
            assertTrue("Missing bundled Kenney asset: ${f.path}", f.isFile && f.length() > 0L)
        }

        // Verify CHROMA_SAFE_MINT stays cleanly outside #00FF00 Chroma Key tolerance
        val mint = com.jumpropeai.ui.shared.SkeletonStyleRenderer.CHROMA_SAFE_MINT
        val r = (mint shr 16) and 0xFF
        val g = (mint shr 8) and 0xFF
        val b = mint and 0xFF
        assertTrue("CHROMA_SAFE_MINT must have high cyan-blue channel to resist #00FF00 keying", b >= 180 && (g - maxOf(r, b)) < 40)
    }

    @Test
    fun poseRenderSmootherEnforcesDuplicateFrameSeekDropoutAndTrailInvariants() {
        val smoother = com.jumpropeai.ui.shared.PoseRenderSmoother(alpha = 0.5f, maxGapMs = 250L)
        fun mkFrame(
            ts: Long,
            ankleX: Float,
            ankleConf: Float = 0.9f,
            isMirrored: Boolean = false
        ): PoseFrame {
            val map = java.util.EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            map[BodyLandmark.LEFT_ANKLE] = LandmarkPoint(ankleX, 500f, ankleConf)
            return PoseFrame(map, ts, 1000, 1000, isMirrored)
        }

        val idx = BodyLandmark.LEFT_ANKLE.ordinal
        // Frame 1: snaps immediately
        smoother.update(mkFrame(100L, 200f), 0.5f, isAirborne = true)
        assertEquals(0.20f, smoother.normX[idx], 1e-4f)
        assertEquals(1, smoother.trailCount)

        // Duplicate timestamp (deltaMs == 0L) while airborne: must NOT advance EMA or push duplicate trail
        smoother.update(mkFrame(100L, 800f), 0.5f, isAirborne = true)
        assertEquals(0.20f, smoother.normX[idx], 1e-4f)
        assertEquals(1, smoother.trailCount)

        // Duplicate timestamp (deltaMs == 0L) with airborne -> grounded transition: must clear trail
        smoother.update(mkFrame(100L, 800f), 0.5f, isAirborne = false)
        assertEquals(0.20f, smoother.normX[idx], 1e-4f)
        assertEquals(0, smoother.trailCount)

        // Next frame (deltaMs = 33ms): frame-rate-independent EMA anchored to 33.33ms (~0.2993) and adds trail
        smoother.update(mkFrame(133L, 400f), 0.5f, isAirborne = true)
        assertEquals(0.30f, smoother.normX[idx], 2e-3f)
        assertEquals(1, smoother.trailCount)

        // Ring-buffer wraparound (> TRAIL_CAPACITY airborne frames): count caps at TRAIL_CAPACITY
        for (step in 1..8) {
            smoother.update(mkFrame(133L + step * 30L, 400f + step * 10f), 0.5f, isAirborne = true)
        }
        assertEquals(com.jumpropeai.ui.shared.PoseRenderSmoother.TRAIL_CAPACITY, smoother.trailCount)

        // Landing transition (isAirborne true -> false): clears airborne trail immediately
        smoother.update(mkFrame(400L, 480f), 0.5f, isAirborne = false)
        assertEquals(0, smoother.trailCount)

        // Backward seek (deltaMs < 0L): resets & snaps directly to new position
        smoother.update(mkFrame(120L, 700f), 0.5f, isAirborne = true)
        assertEquals(0.70f, smoother.normX[idx], 1e-4f)
        assertEquals(1, smoother.trailCount)

        // Large gap (deltaMs > 250ms): resets & snaps directly
        smoother.update(mkFrame(600L, 900f), 0.5f, isAirborne = false)
        assertEquals(0.90f, smoother.normX[idx], 1e-4f)
        assertEquals(0, smoother.trailCount)

        // Confidence dropout then re-appearance: snaps cleanly without blending stale coords
        smoother.update(mkFrame(633L, 900f, ankleConf = 0.1f), 0.5f, isAirborne = false)
        assertFalse(smoother.valid[idx])
        smoother.update(mkFrame(666L, 300f, ankleConf = 0.95f), 0.5f, isAirborne = false)
        assertTrue(smoother.valid[idx])
        assertEquals(0.30f, smoother.normX[idx], 1e-4f)

        // Mirrored frame (isMirrored = true): inverts X across imageWidth (1000 - 200 = 800 -> 0.80)
        smoother.update(mkFrame(1000L, 200f, isMirrored = true), 0.5f, isAirborne = true)
        assertEquals(0.80f, smoother.normX[idx], 1e-4f)
        assertEquals(1, smoother.trailCount)

        // Flipping isMirrored within maxGapMs (front <-> back camera switch): must hard-reset & snap (no midline smear)
        smoother.update(mkFrame(1033L, 200f, isMirrored = false), 0.5f, isAirborne = true)
        assertEquals(0.20f, smoother.normX[idx], 1e-4f)
        assertEquals(1, smoother.trailCount)

        // Degenerate / empty frame: resets smoother and clears airborne trail
        smoother.update(PoseFrame(emptyMap(), 1066L, 0, 1000, false), 0.5f, isAirborne = true)
        assertFalse(smoother.valid[idx])
        assertEquals(0, smoother.trailCount)
    }
}
