package com.jumpropeai.ai

import com.jumpropeai.ai.decoder.StandardSkipDecoder
import com.jumpropeai.ai.pose.ProBiomechanicalPoseLock
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.KinematicSignalExtractor
import com.jumpropeai.ai.temporal.TemporalOutput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

/**
 * Medium-level multi-component pipeline integration tests (closing the Test Hourglass gap).
 *
 * Chains real production components without mocks:
 * SubjectIdentityGuard -> rtsZeroPhaseKalmanSmooth -> KinematicSignalExtractor -> StandardSkipDecoder.
 */
class PipelineChainIntegrationTest {

    private fun buildAthletePose(
        timestampMs: Long,
        hipX: Float,
        hipY: Float,
        torsoH: Float = 120f,
        conf: Float = 0.95f
    ): PoseFrame {
        val shY = hipY - torsoH
        val kneeY = hipY + torsoH * 0.70f
        val ankleY = hipY + torsoH * 1.40f
        val footY = ankleY + 12f
        val lms = mapOf(
            BodyLandmark.NOSE to LandmarkPoint(hipX, shY - 30f, conf),
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(hipX - 28f, shY, conf),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(hipX + 28f, shY, conf),
            BodyLandmark.LEFT_ELBOW to LandmarkPoint(hipX - 42f, shY + 45f, conf),
            BodyLandmark.RIGHT_ELBOW to LandmarkPoint(hipX + 42f, shY + 45f, conf),
            BodyLandmark.LEFT_WRIST to LandmarkPoint(hipX - 52f, hipY - 10f, conf),
            BodyLandmark.RIGHT_WRIST to LandmarkPoint(hipX + 52f, hipY - 10f, conf),
            BodyLandmark.LEFT_HIP to LandmarkPoint(hipX - 20f, hipY, conf),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(hipX + 20f, hipY, conf),
            BodyLandmark.LEFT_KNEE to LandmarkPoint(hipX - 22f, kneeY, conf),
            BodyLandmark.RIGHT_KNEE to LandmarkPoint(hipX + 22f, kneeY, conf),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(hipX - 20f, ankleY, conf),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(hipX + 20f, ankleY, conf),
            BodyLandmark.LEFT_HEEL to LandmarkPoint(hipX - 22f, footY, conf),
            BodyLandmark.RIGHT_HEEL to LandmarkPoint(hipX + 22f, footY, conf),
            BodyLandmark.LEFT_FOOT_INDEX to LandmarkPoint(hipX - 18f, footY, conf),
            BodyLandmark.RIGHT_FOOT_INDEX to LandmarkPoint(hipX + 18f, footY, conf)
        )
        return PoseFrame(
            landmarks = lms,
            timestampMs = timestampMs,
            imageWidth = 360,
            imageHeight = 640,
            isMirrored = false
        )
    }

    private fun buildTemporal(
        timestampMs: Long,
        pJump: Float,
        pActive: Float,
        pTrip: Float = 0.01f
    ): TemporalOutput = TemporalOutput(
        timestampMs = timestampMs,
        pJump = pJump,
        pLeftStep = 0.05f,
        pRightStep = 0.05f,
        pActive = pActive,
        pTrip = pTrip,
        armLogits = FloatArray(5),
        legLogits = FloatArray(7),
        ropeMultLogits = FloatArray(3)
    )

    @Test
    fun positiveBasicJumpWithTransientBystanderGlitchSurvivesFullPipelineChain() {
        val guard = ProBiomechanicalPoseLock.SubjectIdentityGuard(maxHoldFrames = 3)
        val rawFrames = ArrayList<PoseFrame>(90)
        // 90 frames @ 33 ms (~3.0 s), 6 basic jump cycles (~120 RPM), 2 bystander glitches injected
        for (i in 0 until 90) {
            val ts = i * 33L
            val phase = (i % 15) / 15.0
            val liftPx = (24.0 * maxOf(0.0, sin(phase * PI))).toFloat()
            val isBystanderGlitch = (i == 22 || i == 23 || i == 55 || i == 56)
            val hipX = if (isBystanderGlitch) 315f else 180f
            rawFrames.add(buildAthletePose(ts, hipX = hipX, hipY = 320f - liftPx))
        }

        val guarded = rawFrames.map { guard.filter(it) }
        assertEquals(90, guard.framesProcessed)
        assertEquals(4, guard.glitchesBlocked)
        assertEquals(0, guard.relockCount)

        val smoothed = ProBiomechanicalPoseLock.rtsZeroPhaseKalmanSmooth(guarded)
        assertEquals(90, smoothed.size)
        for (f in smoothed) {
            val lHip = f.landmarks[BodyLandmark.LEFT_HIP]!!
            assertTrue("Smoothed hip X must remain finite", lHip.x.isFinite())
            assertTrue("Bystander teleport must not leak past guard+smoother", lHip.x < 210f)
        }

        val extractor = KinematicSignalExtractor()
        val features = ArrayList<FeatureFrame>(90)
        val temporals = ArrayList<TemporalOutput>(90)
        for (i in 0 until 90) {
            val f = extractor.extract(smoothed[i])
            assertEquals(FeatureFrame.NUM_CHANNELS, f.channels.size)
            for (ch in f.channels) {
                assertTrue("All 24 JVF8 channels must remain finite", ch.isFinite())
            }
            // Inject pre-workout and post-workout edge trip flags to verify edge trip filter end-to-end
            if (i == 2 || i == 87) {
                f.isTripJerkFlag = true
            }
            features.add(f)

            val cyclePos = i % 15
            val inWorkout = i in 8..82
            val isPeak = inWorkout && (cyclePos in 6..8)
            val pJump = if (isPeak) 0.92f else 0.08f
            val pActive = if (inWorkout) 0.92f else 0.12f
            val pTrip = if (i == 2 || i == 87) 0.85f else 0.02f
            temporals.add(buildTemporal(smoothed[i].timestampMs, pJump = pJump, pActive = pActive, pTrip = pTrip))
        }

        val decoder = StandardSkipDecoder()
        val decoded = decoder.decodeOfflineSequence(features = features, temporals = temporals)
        val jumps = decoded.count { !it.isTrip }
        val trips = decoded.count { it.isTrip }

        assertTrue("Full positive chain must decode steady basic jumps (got $jumps)", jumps >= 4)
        assertEquals("Pre/post-workout edge trip flags must be filtered out", 0, trips)
    }

    @Test
    fun hardNegativeRopelessJumpingVetoedAcrossFullPipelineChain() {
        val guard = ProBiomechanicalPoseLock.SubjectIdentityGuard(maxHoldFrames = 3)
        val rawFrames = List(90) { i ->
            val phase = (i % 15) / 15.0
            val liftPx = (24.0 * maxOf(0.0, sin(phase * PI))).toFloat()
            buildAthletePose(i * 33L, hipX = 180f, hipY = 320f - liftPx)
        }

        val smoothed = ProBiomechanicalPoseLock.rtsZeroPhaseKalmanSmooth(rawFrames.map { guard.filter(it) })
        val extractor = KinematicSignalExtractor()
        val features = smoothed.map { extractor.extract(it) }
        // Hard negative: athlete jumps kinematically, but neural VAR rejects (no rope)
        val temporals = smoothed.map { buildTemporal(it.timestampMs, pJump = 0.04f, pActive = 0.08f, pTrip = 0.02f) }

        val decoder = StandardSkipDecoder()
        val decoded = decoder.decodeOfflineSequence(features = features, temporals = temporals)
        assertEquals("Hard negative ropeless session must decode 0 jumps", 0, decoded.count { !it.isTrip })
        assertEquals("Hard negative ropeless session must decode 0 trips", 0, decoded.count { it.isTrip })
    }

    @Test
    fun sustainedRepositioningRelocksCleanlyAndIncrementsTelemetryCounters() {
        val guard = ProBiomechanicalPoseLock.SubjectIdentityGuard(maxHoldFrames = 3)
        val seq = listOf(
            buildAthletePose(0L, hipX = 180f, hipY = 320f),
            // 2 transient glitch frames -> blocked
            buildAthletePose(33L, hipX = 315f, hipY = 320f),
            buildAthletePose(66L, hipX = 315f, hipY = 320f),
            // Return to athlete
            buildAthletePose(99L, hipX = 182f, hipY = 320f),
            // 3 held frames + 1 relock frame + 1 normal frame at new location
            buildAthletePose(132L, hipX = 315f, hipY = 320f),
            buildAthletePose(165L, hipX = 315f, hipY = 320f),
            buildAthletePose(198L, hipX = 315f, hipY = 320f),
            buildAthletePose(231L, hipX = 315f, hipY = 320f),
            buildAthletePose(264L, hipX = 316f, hipY = 320f)
        )

        val out = seq.map { guard.filter(it) }
        assertEquals(9, guard.framesProcessed)
        assertEquals(5, guard.glitchesBlocked)
        assertEquals(1, guard.relockCount)
        assertEquals(295f, out[7].landmarks[BodyLandmark.LEFT_HIP]!!.x, 1e-3f)

        val smoothed = ProBiomechanicalPoseLock.rtsZeroPhaseKalmanSmooth(out)
        assertTrue(smoothed.all { it.landmarks[BodyLandmark.LEFT_HIP]!!.x.isFinite() })
    }
}
