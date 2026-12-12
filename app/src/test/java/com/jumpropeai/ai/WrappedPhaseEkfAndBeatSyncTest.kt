package com.jumpropeai.ai

import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.pose.PoseStrideInterpolator
import com.jumpropeai.audio.BeatSyncEngine
import com.jumpropeai.audio.FluxSample
import com.jumpropeai.ui.shared.RopePhaseKalmanSolver
import com.jumpropeai.video.VideoTelemetryEvent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap
import kotlin.math.PI
import kotlin.math.abs

class WrappedPhaseEkfAndBeatSyncTest {

    @Test
    fun ekfWrapsPhaseInnovationCleanlyAcrossTwoPiBoundary() {
        val ekf = RopePhaseKalmanSolver()

        // Initialize at 180 RPM (3 rev/s -> 6*PI rad/s) and advance near 2*PI - 0.10 rad
        ekf.updateFromSpm(180f, gain = 1.0f)
        repeat(10) { ekf.predict(0.0328f) }
        val preTheta = ekf.thetaRad
        assertTrue("Expected theta near 2*PI seam, got $preTheta", preTheta > 5.8f)

        // Measurement just across the 0 / 2*PI seam at +0.08 rad
        val preVar = ekf.getPhaseVariance()
        ekf.updateFromOpticalRope(opticalPhaseRad = 0.08f, confidence = 0.95f)
        val postTheta = ekf.thetaRad

        // Must wrap across the seam (shortest angular distance < 0.25 rad), NOT jump backwards to ~3.14 rad
        val shortestDistToTarget = abs(RopePhaseKalmanSolver.wrapAngleSigned(0.08f - postTheta))
        assertTrue(
            "Wrapped phase must converge near 0.08 rad, got $postTheta (err=$shortestDistToTarget)",
            shortestDistToTarget < 0.25f
        )
        assertTrue("Phase variance must decrease after optical measurement", ekf.getPhaseVariance() < preVar)
    }

    @Test
    fun ekfMultiModalFusionAndRopeToLandingTrackingAcrossDoubleUnderAndSideSwing() {
        val ekf = RopePhaseKalmanSolver()
        ekf.updateFromSpm(240f, gain = 0.8f) // 4 rev/s (Double-Under rope speed)
        val halfPi = (PI / 2.0).toFloat()

        // Fuse wrist orbit, optical pass, and audio whip while advancing through 1 second
        for (step in 0 until 30) {
            ekf.predict(1f / 30f)
            ekf.updateFromWristOrbit(ekf.thetaRad, confidence = 0.75f)
            if (step % 8 == 0) {
                ekf.updateFromOpticalRope(halfPi, confidence = 0.92f)
                ekf.updateFromAudioWhip(halfPi + 0.05f, confidence = 0.88f)
                val sample = ekf.recordLandingObservation(halfPi)
                assertTrue("Rope-to-Landing sample must be finite", sample.isFinite())
                assertTrue("Locked EKF Rope-to-Landing should stay within +/- 40ms, got $sample", abs(sample) <= 40f)
            }
        }
        assertTrue("Running meanRopeToLandingMs must be finite", ekf.meanRopeToLandingMs.isFinite())
        assertTrue("Expected >= 3 R2L samples", ekf.ropeToLandingSampleCount >= 3)

        // Wire through RopeAngularVelocityEngine end-to-end
        val poses = (0 until 60).map { i ->
            val m = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            m[BodyLandmark.LEFT_HIP] = LandmarkPoint(300f, 560f, 0.95f)
            m[BodyLandmark.RIGHT_HIP] = LandmarkPoint(420f, 560f, 0.95f)
            m[BodyLandmark.LEFT_ELBOW] = LandmarkPoint(230f, 470f, 0.95f)
            m[BodyLandmark.RIGHT_ELBOW] = LandmarkPoint(490f, 470f, 0.95f)
            m[BodyLandmark.LEFT_WRIST] = LandmarkPoint(210f, 550f, 0.95f)
            m[BodyLandmark.RIGHT_WRIST] = LandmarkPoint(510f, 550f, 0.95f)
            PoseFrame(m, i * 50L, 720, 1280, false)
        }
        val audio = (0 until 300).map { i ->
            val t = i * 10L
            val whip = if (t % 500L == 0L) 15f else 1f
            FluxSample(t, mid = 1f, high1 = whip, high2 = whip, wideHigh = whip)
        }
        val events = listOf(
            VideoTelemetryEvent(timestampMs = 500L, jumpNumber = 1, currentRpm = 120, currentStreak = 1, move = KineticMove.DOUBLE_UNDER, calories = 0.1),
            VideoTelemetryEvent(timestampMs = 1000L, jumpNumber = 2, currentRpm = 120, currentStreak = 2, move = KineticMove.DOUBLE_UNDER, calories = 0.2),
            VideoTelemetryEvent(timestampMs = 1500L, jumpNumber = 3, currentRpm = 120, currentStreak = 3, move = KineticMove.SIDE_SWING, calories = 0.3),
            VideoTelemetryEvent(timestampMs = 2000L, jumpNumber = 4, currentRpm = 120, currentStreak = 4, move = KineticMove.REGULAR, calories = 0.4)
        )
        val series = RopeAngularVelocityEngine.buildTelemetrySeries(
            durationMs = 3000L,
            poseFrames = poses,
            audioFlux = audio,
            telemetryEvents = events,
            visualPassTimestampsMs = longArrayOf(500L, 1000L, 1500L, 2000L)
        )
        assertTrue("Series meanRopeToLandingMs must be populated by EKF", series.meanRopeToLandingMs.isFinite())
        assertTrue("Series medianRopeToLandingMs must be populated by EKF", series.medianRopeToLandingMs.isFinite())
        assertTrue("Expected R2L samples recorded", series.ropeToLandingSamplesMs.isNotEmpty())
        assertEquals(6, series.totalRopeTurns) // 2 + 2 + 1 + 1
    }

    @Test
    fun beatSyncEngineSupportsHalfTimeOneToOneAndDoubleTimeSubdivisions() {
        // 125 BPM = 480 ms beat period (48 samples at 100 Hz)
        val flux = (0 until 400).map { i ->
            val t = i * 10L
            val isBeat = (i % 48 == 0)
            FluxSample(t, mid = if (isBeat) 20f else 1f, high1 = 1f, high2 = 1f, wideHigh = 1f, bass = if (isBeat) 22f else 0.5f)
        }

        // 1. Half-time (0.5x): Double-Under / slow-bounce every 960 ms
        val halfEngine = BeatSyncEngine()
        halfEngine.updateFromAudio(flux, 4000L)
        for (k in 1..5) {
            halfEngine.recordMoveOnBeat(k * 960L)
        }
        val halfSnap = halfEngine.snapshot()
        assertEquals("Half-time must lock to 0.5x", 0.5f, halfSnap.activeSubdivision, 1e-4f)
        assertTrue("Half-time on-beat score must be >= 85%, got ${halfSnap.beatSyncScore}", halfSnap.beatSyncScore >= 85)

        // 2. 1:1 beat (1.0x): every 480 ms
        val oneEngine = BeatSyncEngine()
        oneEngine.updateFromAudio(flux, 4000L)
        for (k in 1..5) {
            oneEngine.recordMoveOnBeat(k * 480L)
        }
        val oneSnap = oneEngine.snapshot()
        assertEquals("1:1 beat must lock to 1.0x", 1.0f, oneSnap.activeSubdivision, 1e-4f)
        assertTrue("1:1 on-beat score must be >= 85%, got ${oneSnap.beatSyncScore}", oneSnap.beatSyncScore >= 85)

        // 3. Double-time (2.0x): every 240 ms
        val doubleEngine = BeatSyncEngine()
        doubleEngine.updateFromAudio(flux, 4000L)
        for (k in 1..6) {
            doubleEngine.recordMoveOnBeat(k * 240L)
        }
        val doubleSnap = doubleEngine.snapshot()
        assertEquals("Double-time must lock to 2.0x", 2.0f, doubleSnap.activeSubdivision, 1e-4f)
        assertTrue("Double-time on-beat score must be >= 85%, got ${doubleSnap.beatSyncScore}", doubleSnap.beatSyncScore >= 85)

        // 4. Off-beat 1:1 (every 480 ms shifted by +240 ms): must stay locked to 1.0x with low score
        val offBeatEngine = BeatSyncEngine()
        offBeatEngine.updateFromAudio(flux, 4000L)
        for (k in 1..6) {
            offBeatEngine.recordMoveOnBeat(k * 480L + 240L)
        }
        val offSnap = offBeatEngine.snapshot()
        assertEquals("1:1 cadence off-beat must still lock to 1.0x", 1.0f, offSnap.activeSubdivision, 1e-4f)
        assertTrue("Off-beat 1:1 score must be low (< 35%), got ${offSnap.beatSyncScore}", offSnap.beatSyncScore < 35)
    }

    @Test
    fun catmullRomInterpolatorTracksCurvatureAndFallsBackAtBoundariesOrLowConfidence() {
        val caps = PoseCapabilities(true, false, 60, "TEST")
        fun frameAt(ts: Long, x: Float, y: Float, conf: Float = 0.95f): PoseFrame {
            val m = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            m[BodyLandmark.LEFT_HIP] = LandmarkPoint(x, y, conf, 0f, x / 720f, y / 1280f, 0f)
            return PoseFrame(m, ts, 720, 1280, false, caps)
        }

        // Parabolic jump trajectory: y(t) = 500 - 40*(1 - ((t - 1.5)/1.5)^2)
        // Linear midpoint at t=1.5 is 464.44, whereas true parabolic apex is 460.0 (higher / smaller Y)
        val p0 = frameAt(0L, 300f, 500f)
        val p1 = frameAt(100L, 310f, 464.44f)
        val p2 = frameAt(200L, 320f, 464.44f)
        val p3 = frameAt(300L, 330f, 500f)

        val interp = PoseStrideInterpolator(60f)
        val usedSpline = interp.interpolateCatmullRomIntoBuffers(p0, p1, p2, p3, targetTsMs = 150L)
        assertTrue("Expected Catmull-Rom spline to activate for valid 4-point window", usedSpline)
        assertTrue(interp.lastUsedCatmullRom)
        assertTrue(interp.isBufferValid(BodyLandmark.LEFT_HIP))

        val splineY = interp.getBufferY(BodyLandmark.LEFT_HIP)
        assertTrue("Catmull-Rom apex must curve above flat linear chord (< 464.0), got $splineY", splineY < 464.0f)
        assertTrue("Centripetal Catmull-Rom apex must curve toward true parabolic apex (~462.86), got $splineY", abs(splineY - 460.0f) < 3.2f)

        // Sequence boundary (p0 == null) must fall back cleanly to linear interpolation
        val usedAtBoundary = interp.interpolateCatmullRomIntoBuffers(null, p1, p2, p3, targetTsMs = 150L)
        assertFalse("Boundary must fall back to linear interpolation", usedAtBoundary)
        assertEquals(464.44f, interp.getBufferY(BodyLandmark.LEFT_HIP), 1e-3f)

        // Low confidence on outer neighbor must fall back cleanly to linear interpolation
        val lowConfP3 = frameAt(300L, 330f, 500f, conf = 0.20f)
        val usedLowConf = interp.interpolateCatmullRomIntoBuffers(p0, p1, p2, lowConfP3, targetTsMs = 150L)
        assertFalse("Low confidence outer anchor must fall back to linear", usedLowConf)
        assertEquals(464.44f, interp.getBufferY(BodyLandmark.LEFT_HIP), 1e-3f)

        // Companion PoseFrame builder matches buffer output
        val frameOut = PoseStrideInterpolator.interpolateCatmullRom(p0, p1, p2, p3, targetTsMs = 150L)
        val hipOut = frameOut.landmarks[BodyLandmark.LEFT_HIP]!!
        assertEquals(splineY, hipOut.y, 1e-4f)
    }
}
