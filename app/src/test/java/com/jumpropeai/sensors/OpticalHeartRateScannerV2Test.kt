package com.jumpropeai.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.random.Random

class OpticalHeartRateScannerV2Test {

    @Test
    fun parabolicPeakOffsetInterpolatesSubFrameVertexAndClampsSafely() {
        val scanner = OpticalHeartRateScanner()

        // Symmetric peak -> exact 0 offset
        assertEquals(0f, scanner.parabolicPeakOffset(0.8f, 1.0f, 0.8f), 1e-5f)

        // Right-shifted peak -> positive offset: 0.5 * (0.8 - 0.9) / (0.8 - 2.0 + 0.9) = +1/6
        assertEquals(1f / 6f, scanner.parabolicPeakOffset(0.8f, 1.0f, 0.9f), 1e-5f)

        // Left-shifted peak -> negative offset: -1/6
        assertEquals(-1f / 6f, scanner.parabolicPeakOffset(0.9f, 1.0f, 0.8f), 1e-5f)

        // Non-finite or flat inputs -> 0f
        assertEquals(0f, scanner.parabolicPeakOffset(1f, 1f, 1f), 1e-6f)
        assertEquals(0f, scanner.parabolicPeakOffset(Float.NaN, 1f, 0.5f), 1e-6f)
    }

    @Test
    fun subFrameParabolicIbiEliminates30FpsQuantizationErrorInRmssd() {
        val scanner = OpticalHeartRateScanner()

        // 77 BPM -> true period = 779.2208 ms = 23.6127 frames at 33 ms step (non-integer frame period)
        // Integer-frame quantization at 33 ms produces > 15 ms artificial RMSSD jitter;
        // sub-frame parabolic interpolation should keep RMSSD < 2.0 ms and IBI within +-2 ms.
        val bpm = 77.0
        val trueIbiMs = 60_000.0 / bpm
        val freqHz = bpm / 60.0

        var snap = HeartRateScanSnapshot()
        for (frame in 0 until 360) {
            val tMs = frame * 33L
            val pulse = (12.0 * sin(2.0 * PI * freqHz * (tMs / 1000.0))).toFloat()
            snap = scanner.processOpticalSample(
                meanRed = 195f + pulse,
                meanGreen = 60f,
                timestampMs = tMs
            )
        }

        assertTrue("Clean 77 BPM pulse must lock finger", snap.isFingerDetected)
        assertEquals(RppgSignalStability.OPTIMAL, snap.signalStability)
        assertTrue("BPM should be near 77, got ${snap.currentBpm}", snap.currentBpm in 75..79)
        assertTrue(
            "Sub-frame IBI (${scanner.lastIbiMs} ms) should be within 2 ms of $trueIbiMs ms",
            abs(scanner.lastIbiMs - trueIbiMs) < 2.0
        )
        assertTrue(
            "Sub-frame parabolic RMSSD (${snap.rmssdMs} ms) should be < 2.0 ms on pure sinusoid",
            snap.rmssdMs < 2.0f
        )
    }

    @Test
    fun autocorrelationSqiIsHighForCleanSinusoidAndLowForWhiteNoise() {
        // 1. Clean 75 BPM sinusoid
        val cleanScanner = OpticalHeartRateScanner()
        var cleanSnap = HeartRateScanSnapshot()
        for (frame in 0 until 210) {
            val tMs = frame * 33L
            val pulse = (12.0 * sin(2.0 * PI * 1.25 * (tMs / 1000.0))).toFloat()
            cleanSnap = cleanScanner.processOpticalSample(
                meanRed = 195f + pulse,
                meanGreen = 60f,
                timestampMs = tMs
            )
        }
        assertTrue(
            "Clean sinusoid SQI should be > 0.85, got ${cleanSnap.autocorrelationSqi}",
            cleanSnap.autocorrelationSqi > 0.85f
        )
        assertEquals(RppgSignalStability.OPTIMAL, cleanSnap.signalStability)

        // 2. White noise (loose finger / motion artifact)
        val noisyScanner = OpticalHeartRateScanner()
        val rng = Random(42)
        var noisySnap = HeartRateScanSnapshot()
        for (frame in 0 until 210) {
            val tMs = frame * 33L
            val redNoise = 195f + (rng.nextFloat() * 30f - 15f)
            val greenNoise = 60f + (rng.nextFloat() * 10f - 5f)
            noisySnap = noisyScanner.processOpticalSample(
                meanRed = redNoise,
                meanGreen = greenNoise,
                timestampMs = tMs
            )
        }
        assertTrue(
            "White noise SQI should be < 0.45, got ${noisySnap.autocorrelationSqi}",
            noisySnap.autocorrelationSqi < OpticalHeartRateScanner.SQI_REJECT_THRESHOLD
        )
        assertNotEquals(
            "Noisy frames must not report OPTIMAL stability",
            RppgSignalStability.OPTIMAL,
            noisySnap.signalStability
        )
    }

    @Test
    fun pulsedHrr60ComputesRecoveryDropAt60SecondsAndResetsCleanly() {
        val scanner = OpticalHeartRateScanner()

        // Before starting recovery, update returns 0
        assertEquals(0, scanner.updateHrr60(currentBpm = 120, timestampMs = 60_000L, sqi = 0.95f))

        scanner.startHrr60Recovery(peakBpm = 172, startTimestampMs = 10_000L)
        assertTrue(scanner.isHrr60Active)
        assertFalse(scanner.isHrr60Complete)
        assertEquals(172, scanner.hrr60PeakBpm)

        // At 30 seconds elapsed -> not yet at 60s mark
        val at30s = scanner.updateHrr60(currentBpm = 150, timestampMs = 40_000L, sqi = 0.92f)
        assertEquals(0, at30s)
        assertEquals(30, scanner.hrr60ElapsedSec)
        assertFalse(scanner.isHrr60Complete)

        // At 60 seconds elapsed with low SQI -> rejected
        val lowSqiAt60s = scanner.updateHrr60(currentBpm = 120, timestampMs = 70_000L, sqi = 0.20f)
        assertEquals(0, lowSqiAt60s)
        assertFalse(scanner.isHrr60Complete)

        // At 61 seconds elapsed with high SQI -> locks HRR-60 drop = 172 - 134 = 38 BPM
        val validAt61s = scanner.updateHrr60(currentBpm = 134, timestampMs = 71_000L, sqi = 0.90f)
        assertEquals(38, validAt61s)
        assertTrue(scanner.isHrr60Complete)
        assertEquals(38, scanner.hrr60DropBpm)
        assertEquals(61, scanner.hrr60ElapsedSec)

        // Subsequent reading at 75s preserves locked 60s recovery drop
        val at75s = scanner.updateHrr60(currentBpm = 110, timestampMs = 85_000L, sqi = 0.95f)
        assertEquals(38, at75s)

        // Clean reset lifecycle
        scanner.reset()
        assertFalse(scanner.isHrr60Active)
        assertFalse(scanner.isHrr60Complete)
        assertEquals(0, scanner.hrr60PeakBpm)
        assertEquals(0, scanner.hrr60DropBpm)
        assertEquals(0, scanner.hrr60ElapsedSec)
    }

    @Test
    fun hrr60InvalidPeakAndNonFiniteSqiAreHandledSafely() {
        val scanner = OpticalHeartRateScanner()
        scanner.startHrr60Recovery(peakBpm = 0)
        assertFalse("Zero peak BPM must not activate HRR-60", scanner.isHrr60Active)

        scanner.startHrr60Recovery(peakBpm = 160, startTimestampMs = 0L)
        assertEquals(0, scanner.updateHrr60(currentBpm = 120, timestampMs = 65_000L, sqi = Float.NaN))
        assertFalse(scanner.isHrr60Complete)

        // Recovery BPM higher than peak floors at 0 drop
        assertEquals(0, scanner.updateHrr60(currentBpm = 170, timestampMs = 66_000L, sqi = 0.9f))
        assertTrue(scanner.isHrr60Complete)
        assertEquals(0, scanner.hrr60DropBpm)
    }

    @Test
    fun p1_16_highBpm160WithDicroticNotchAt150msStillLocksWithoutStarvingLastPeak() {
        val scanner = OpticalHeartRateScanner()
        // 160 BPM -> period = 375 ms; secondary dicrotic notch at +150 ms (< MIN_IBI_MS)
        // Before P1-16 fix, the dicrotic notch overwrote lastPeakMs at +150 ms, leaving the next
        // systolic peak only 225 ms later (< MIN_IBI_MS), permanently starving BPM updates.
        val periodMs = 375.0
        var snap = HeartRateScanSnapshot()
        for (frame in 0 until 360) {
            val tMs = frame * 25L // 40 Hz sampling resolves both 375 ms systolic and +150 ms notch clearly
            val phaseMs = tMs % periodMs
            val sysDist = phaseMs - 60.0
            val notchDist = phaseMs - 210.0 // +150 ms after systolic peak
            val systolic = 14.0 * kotlin.math.exp(-(sysDist * sysDist) / (2.0 * 24.0 * 24.0))
            val dicrotic = 5.5 * kotlin.math.exp(-(notchDist * notchDist) / (2.0 * 20.0 * 20.0))
            val pulse = (systolic + dicrotic).toFloat()
            snap = scanner.processOpticalSample(
                meanRed = 195f + pulse,
                meanGreen = 60f,
                timestampMs = tMs
            )
        }
        assertTrue("160 BPM with dicrotic notch must detect finger", snap.isFingerDetected)
        assertTrue(
            "160 BPM with +150 ms dicrotic notch must lock ~160 BPM (145..175), got ${snap.currentBpm}",
            snap.currentBpm in 145..175
        )
    }

    @Test
    fun p1_17_pocketImuBackwardTimestampRecoversCleanlyWithoutLockout() {
        val engine = PocketImuEngine()
        engine.updateGravity(0f, 9.81f, 0f)

        fun simulateJump(startMs: Long): PocketJumpEvent? {
            var t = startMs
            // Calm baseline (50 ms)
            repeat(5) {
                engine.processLinearAcceleration(0f, 0f, 0f, t)
                t += 10L
            }
            // Free-fall phase (200 ms)
            repeat(20) {
                engine.processLinearAcceleration(0f, -8.5f, 0f, t)
                t += 10L
            }
            // Landing impulse phase (60 ms)
            var event: PocketJumpEvent? = null
            repeat(6) {
                val res = engine.processLinearAcceleration(0f, 18.0f, 0f, t)
                if (res != null) event = res
                t += 10L
            }
            return event
        }

        val jump1 = simulateJump(5_000L)
        assertTrue("Initial jump at t=5000ms must be detected", jump1 != null)
        assertEquals(1, engine.totalJumps)

        // Simulate backward clock jump (t = 1000 ms < lastJumpMs ~ 5260 ms)
        val jump2 = simulateJump(1_000L)
        assertTrue("Post-backward-timestamp jump at t=1000ms must recover cleanly", jump2 != null)
        assertEquals(2, engine.totalJumps)
    }
}
