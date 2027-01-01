package com.jumpropeai.ai

import com.jumpropeai.ai.decoder.RopeToLandingEstimator
import com.jumpropeai.audio.FluxSample
import com.jumpropeai.data.WorkoutHistoryRepository
import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.metrics.MetricsTracker
import com.jumpropeai.workout.WorkoutModeType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Calendar
import java.util.TimeZone

/**
 * Deterministic JVM regression tests for Wave 5 Checkpoint 2:
 * - P2-12: ModeDecoder non-finite whooshHigh safety, MetricsTracker.snapshot(nowMs) atomicity,
 *   WorkoutHistoryRepository DST-safe streak calculation.
 * - Coordinator carry-over: KineticTrickCoach tiny/zero/extreme torsoH denominator floor.
 */
class Wave5Checkpoint2RegressionTest {

    @Test
    fun modeDecoder_ropeToLandingLatency_ignoresNonFiniteWhooshHigh() {
        val poses = ArrayList<PoseFrame>()
        for (i in 0 until 20) {
            val ts = i * 33L
            // Ankle Y reaches local maximum (lowest point on screen = landing) at i=9 (t=297ms)
            val dist = kotlin.math.abs(i - 9)
            val ankleY = when (dist) {
                0 -> 0.90f
                1 -> 0.86f
                else -> 0.80f
            }
            val lm = mapOf(
                BodyLandmark.LEFT_ANKLE to LandmarkPoint(0.45f, ankleY, 0.95f),
                BodyLandmark.RIGHT_ANKLE to LandmarkPoint(0.55f, ankleY, 0.95f)
            )
            poses.add(PoseFrame(lm, ts, 720, 1280, isMirrored = false))
        }

        // Inject NaN/Inf whooshHigh on neighbor samples around a finite wideHigh peak at t=260ms
        val audio = listOf(
            FluxSample(timestampMs = 240L, mid = 0f, high1 = 0f, high2 = 0f, wideHigh = 0.2f, whooshHigh = Float.NaN),
            FluxSample(timestampMs = 250L, mid = 0f, high1 = 0f, high2 = 0f, wideHigh = 1.0f, whooshHigh = Float.NaN),
            FluxSample(timestampMs = 260L, mid = 0f, high1 = 0f, high2 = 0f, wideHigh = 4.5f, whooshHigh = Float.POSITIVE_INFINITY),
            FluxSample(timestampMs = 270L, mid = 0f, high1 = 0f, high2 = 0f, wideHigh = 1.2f, whooshHigh = Float.NaN),
            FluxSample(timestampMs = 280L, mid = 0f, high1 = 0f, high2 = 0f, wideHigh = 0.3f, whooshHigh = Float.NaN)
        )

        val summary = RopeToLandingEstimator.computeLatencies(
            poses = poses,
            audioFlux200Hz = audio,
            jumpTimestampsMs = listOf(297.0)
        )

        assertTrue("Expected finite latency sample despite NaN/Inf whooshHigh", summary.validPairs >= 1)
        assertTrue("Mean latency must be finite", summary.meanLatencyMs.isFinite())
        assertTrue("Median latency must be finite", summary.medianLatencyMs.isFinite())
        for (v in summary.perJumpLatencyMs) {
            assertTrue("Per-jump latency must be finite", v.isFinite())
        }
    }

    @Test
    fun metricsTracker_snapshot_returnsCoherentAtomicValues() {
        val tracker = MetricsTracker(userWeightKg = 70.0)
        tracker.start(1_000L)
        for (i in 0 until 8) {
            tracker.recordJump(1_500L + i * 500L)
        }
        val nowMs = 5_200L
        val snap = tracker.snapshot(nowMs)

        assertEquals(8, snap.jumpCount)
        assertEquals(4_200L, snap.elapsedMs)
        assertTrue("Expected positive currentRpm", snap.currentRpm > 0)
        assertTrue("Expected peakRpm >= currentRpm", snap.peakRpm >= snap.currentRpm)
        assertEquals(8, snap.currentStreak)
        assertEquals(8, snap.bestStreak)
        assertTrue("Expected positive finite calories", snap.estimatedCalories.isFinite() && snap.estimatedCalories > 0.0)

        // After streak timeout and RPM idle timeout, snapshot reflects expired streak/RPM while preserving bestStreak
        val idleSnap = tracker.snapshot(12_000L)
        assertEquals(8, idleSnap.jumpCount)
        assertEquals(0, idleSnap.currentRpm)
        assertEquals(0, idleSnap.currentStreak)
        assertEquals(8, idleSnap.bestStreak)
    }

    @Test
    fun workoutHistoryRepository_computeStatsAt_handlesDstSpringForwardAndFallBack() {
        val nyTz = TimeZone.getTimeZone("America/New_York")

        fun epochAt(year: Int, monthZeroBased: Int, day: Int, hour: Int, min: Int): Long {
            return Calendar.getInstance(nyTz).apply {
                set(Calendar.YEAR, year)
                set(Calendar.MONTH, monthZeroBased)
                set(Calendar.DAY_OF_MONTH, day)
                set(Calendar.HOUR_OF_DAY, hour)
                set(Calendar.MINUTE, min)
                set(Calendar.SECOND, 0)
                set(Calendar.MILLISECOND, 0)
            }.timeInMillis
        }

        fun makeSession(id: String, tsMs: Long, jumps: Int): WorkoutSession = WorkoutSession(
            id = id,
            timestampMillis = tsMs,
            modeLabel = "Free",
            modeType = WorkoutModeType.FREE,
            jumpCount = jumps,
            durationMs = 60_000L,
            averageRpm = jumps,
            peakRpm = jumps,
            estimatedCalories = 12.0,
            bestStreak = jumps
        )

        // Spring-forward DST day in New York: 2026-03-08 (23-hour day)
        val springSessions = listOf(
            makeSession("s1", epochAt(2026, Calendar.MARCH, 7, 18, 0), 100),
            makeSession("s2", epochAt(2026, Calendar.MARCH, 8, 12, 0), 120),
            makeSession("s3", epochAt(2026, Calendar.MARCH, 9, 8, 0), 140)
        )
        val springNow = epochAt(2026, Calendar.MARCH, 9, 20, 0)
        val springStats = WorkoutHistoryRepository.computeStatsAt(springSessions, springNow, nyTz)
        assertEquals(3, springStats.activeDayStreak)
        assertEquals(140, springStats.todayJumps)

        // Fall-back DST day in New York: 2026-11-01 (25-hour day)
        // Session at 23:30 local on 2026-11-01 is >24h after 00:00 local, yet still same calendar day!
        val fallSessions = listOf(
            makeSession("f1", epochAt(2026, Calendar.OCTOBER, 31, 9, 0), 80),
            makeSession("f2", epochAt(2026, Calendar.NOVEMBER, 1, 23, 30), 200)
        )
        val fallNow = epochAt(2026, Calendar.NOVEMBER, 1, 23, 45)
        val fallStats = WorkoutHistoryRepository.computeStatsAt(fallSessions, fallNow, nyTz)
        assertEquals(2, fallStats.activeDayStreak)
        assertEquals(200, fallStats.todayJumps)
    }

    @Test
    fun kineticTrickCoach_tinyZeroAndExtremeTorsoH_producesFiniteTelemetryAndFormScores() {
        val coach = KineticTrickCoach()

        fun frameWithTorso(tsMs: Long, shoulderY: Float, hipY: Float): PoseFrame {
            val map = mapOf(
                BodyLandmark.NOSE to LandmarkPoint(0.50f, shoulderY - 0.05f, 0.95f),
                BodyLandmark.LEFT_SHOULDER to LandmarkPoint(0.42f, shoulderY, 0.95f),
                BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(0.58f, shoulderY, 0.95f),
                BodyLandmark.LEFT_ELBOW to LandmarkPoint(0.37f, shoulderY + 0.02f, 0.95f),
                BodyLandmark.RIGHT_ELBOW to LandmarkPoint(0.63f, shoulderY + 0.02f, 0.95f),
                BodyLandmark.LEFT_WRIST to LandmarkPoint(0.34f, hipY, 0.95f),
                BodyLandmark.RIGHT_WRIST to LandmarkPoint(0.66f, hipY, 0.95f),
                BodyLandmark.LEFT_HIP to LandmarkPoint(0.44f, hipY, 0.95f),
                BodyLandmark.RIGHT_HIP to LandmarkPoint(0.56f, hipY, 0.95f),
                BodyLandmark.LEFT_KNEE to LandmarkPoint(0.44f, hipY + 0.12f, 0.95f),
                BodyLandmark.RIGHT_KNEE to LandmarkPoint(0.56f, hipY + 0.12f, 0.95f),
                BodyLandmark.LEFT_ANKLE to LandmarkPoint(0.44f, hipY + 0.25f, 0.95f),
                BodyLandmark.RIGHT_ANKLE to LandmarkPoint(0.56f, hipY + 0.25f, 0.95f),
                BodyLandmark.LEFT_HEEL to LandmarkPoint(0.44f, hipY + 0.26f, 0.90f),
                BodyLandmark.RIGHT_HEEL to LandmarkPoint(0.56f, hipY + 0.26f, 0.90f),
                BodyLandmark.LEFT_FOOT_INDEX to LandmarkPoint(0.45f, hipY + 0.28f, 0.90f),
                BodyLandmark.RIGHT_FOOT_INDEX to LandmarkPoint(0.57f, hipY + 0.28f, 0.90f)
            )
            return PoseFrame(map, tsMs, 720, 1280, isMirrored = false)
        }

        // Case 1: zero torsoH (shoulderY == hipY) and tiny torsoH (1e-6f) across multiple frames
        val testTorsoPairs = listOf(
            0.50f to 0.50f,
            0.50f to 0.500001f,
            0.50f to 0.501f,
            0.50f to 0.50f,
            0.50f to 0.5000001f,
            0.50f to 0.50f
        )
        var lastResult: KineticFrameResult? = null
        testTorsoPairs.forEachIndexed { idx, (sy, hy) ->
            lastResult = coach.processFrame(
                frame = frameWithTorso(tsMs = 1_000L + idx * 33L, shoulderY = sy, hipY = hy),
                isAirborne = idx % 2 == 1,
                jumpAccepted = idx == testTorsoPairs.lastIndex,
                jumpAmplitude = 0.08f,
                audioHistory = emptyList(),
                isShuffleMode = true
            )
        }

        assertTrue("lastShRatio must be finite", coach.lastShRatio.isFinite())
        assertTrue("lastShRatio must be bounded by 0.05f torsoH floor", coach.lastShRatio <= 4.0f)
        assertTrue("lastAnkSep must be finite", coach.lastAnkSep.isFinite())
        assertTrue("lastAnkDy must be finite", coach.lastAnkDy.isFinite())
        assertTrue("lastKnAsym must be finite", coach.lastKnAsym.isFinite())
        assertTrue("lastVLxTimesVRx must be finite", coach.lastVLxTimesVRx.isFinite())
        assertTrue("lastHipVx must be finite", coach.lastHipVx.isFinite())
        assertTrue("lastHipStd must be finite", coach.lastHipStd.isFinite())
        assertTrue("lastLPitch must be finite", coach.lastLPitch.isFinite())
        assertTrue("lastRPitch must be finite", coach.lastRPitch.isFinite())
        assertTrue("lastVYawL must be finite", coach.lastVYawL.isFinite())
        assertTrue("lastVYawR must be finite", coach.lastVYawR.isFinite())
        val form = lastResult!!.formSnapshot
        assertTrue("Form score must be in 0..100", form.overallScore in 0..100)
    }
}
