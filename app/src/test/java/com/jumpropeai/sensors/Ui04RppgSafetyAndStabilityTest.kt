package com.jumpropeai.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class Ui04RppgSafetyAndStabilityTest {

    @Test
    fun torchAutoOffTriggersExactlyAt15SecondsEvenWithoutFinger() {
        val scanner = OpticalHeartRateScanner()

        val t0 = scanner.processOpticalSample(meanRed = 40f, meanGreen = 40f, timestampMs = 1_000L)
        assertFalse("Torch should remain active at t=0", t0.isTorchAutoOff)
        assertEquals(15, t0.torchRemainingSec)
        assertEquals(RppgSignalStability.NO_SIGNAL, t0.signalStability)

        val beforeCutoff = scanner.processOpticalSample(meanRed = 40f, meanGreen = 40f, timestampMs = 15_999L)
        assertFalse("Torch must stay active at 14.999s", beforeCutoff.isTorchAutoOff)
        assertEquals(1, beforeCutoff.torchRemainingSec)

        val atCutoff = scanner.processOpticalSample(meanRed = 40f, meanGreen = 40f, timestampMs = 16_000L)
        assertTrue("Torch must auto-off at exactly 15.000s", atCutoff.isTorchAutoOff)
        assertEquals(0, atCutoff.torchRemainingSec)
    }

    @Test
    fun signalStabilityTransitionsFromRedToGreenOnOptimalFingerPressure() {
        val scanner = OpticalHeartRateScanner()

        // 1. No finger -> NO_SIGNAL (red)
        val noFinger = scanner.processOpticalSample(meanRed = 50f, meanGreen = 50f, timestampMs = 0L)
        assertEquals(RppgSignalStability.NO_SIGNAL, noFinger.signalStability)
        assertFalse(noFinger.isFingerDetected)

        // 2. Finger placed initially -> ADJUST_PRESSURE (amber) before pulse lock
        val initialFinger = scanner.processOpticalSample(meanRed = 190f, meanGreen = 60f, timestampMs = 33L)
        assertTrue(initialFinger.isFingerDetected)
        assertEquals(RppgSignalStability.ADJUST_PRESSURE, initialFinger.signalStability)

        // 3. Feed 6 seconds of clean 75 BPM (1.25 Hz) capillary pulse at 30 FPS -> OPTIMAL (green)
        var latest = initialFinger
        for (frame in 2..180) {
            val tMs = frame * 33L
            val tSec = tMs / 1000.0
            val pulse = (12.0 * sin(2.0 * PI * 1.25 * tSec)).toFloat()
            latest = scanner.processOpticalSample(
                meanRed = 195f + pulse,
                meanGreen = 60f,
                timestampMs = tMs
            )
        }
        assertTrue("Finger should remain detected", latest.isFingerDetected)
        assertEquals(RppgSignalStability.OPTIMAL, latest.signalStability)
        assertTrue("BPM should lock near 75 BPM, got ${latest.currentBpm}", latest.currentBpm in 65..85)
        assertFalse("Torch should still be active at 6s", latest.isTorchAutoOff)
    }

    @Test
    fun nonFiniteOrNonMonotonicTimestampsDoNotCrashOrProduceNegativeTorchTime() {
        val scanner = OpticalHeartRateScanner()

        val nanSnap = scanner.processOpticalSample(
            meanRed = Float.NaN,
            meanGreen = Float.POSITIVE_INFINITY,
            timestampMs = 5_000L
        )
        assertEquals(RppgSignalStability.NO_SIGNAL, nanSnap.signalStability)
        assertFalse(nanSnap.isFingerDetected)
        assertTrue(nanSnap.latestWaveSample.isFinite())
        assertFalse(nanSnap.isTorchAutoOff)
        assertEquals(15, nanSnap.torchRemainingSec)

        // Backward timestamp must not produce negative elapsed or >15s remaining
        val backwardSnap = scanner.processOpticalSample(
            meanRed = 180f,
            meanGreen = 55f,
            timestampMs = 4_000L
        )
        assertFalse(backwardSnap.isTorchAutoOff)
        assertEquals(15, backwardSnap.torchRemainingSec)
        assertTrue(backwardSnap.elapsedSec >= 0)
    }

    @Test
    fun resetClearsTorchAutoOffAndStabilityState() {
        val scanner = OpticalHeartRateScanner()
        scanner.processOpticalSample(meanRed = 190f, meanGreen = 60f, timestampMs = 0L)
        val expired = scanner.processOpticalSample(meanRed = 190f, meanGreen = 60f, timestampMs = 15_000L)
        assertTrue(expired.isTorchAutoOff)

        scanner.reset()
        val fresh = scanner.processOpticalSample(meanRed = 40f, meanGreen = 40f, timestampMs = 20_000L)
        assertFalse(fresh.isTorchAutoOff)
        assertEquals(15, fresh.torchRemainingSec)
        assertEquals(RppgSignalStability.NO_SIGNAL, fresh.signalStability)
    }
}
