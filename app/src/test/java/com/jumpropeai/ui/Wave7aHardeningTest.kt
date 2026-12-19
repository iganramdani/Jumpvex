package com.jumpropeai.ui

import com.jumpropeai.ai.TelemetryChartPoint
import com.jumpropeai.sensors.OpticalHeartRateScanner
import com.jumpropeai.ui.studio.nearestTelemetryIndex
import com.jumpropeai.ui.studio.safeMiniVarPercent
import com.jumpropeai.ui.studio.telemetryX
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Pure-JVM JUnit4 catching tests for Wave 7A (ViewModel, Optical HR concurrency, and Studio UI hardening).
 */
class Wave7aHardeningTest {

    private fun chartPoint(tsMs: Long): TelemetryChartPoint = TelemetryChartPoint(
        timeMs = tsMs,
        stepSps = 2.0f,
        ropeRps = 2.0f,
        legOscillator = 0.5f,
        whipEnergy = 0.3f,
        isTripZone = false
    )

    @Test
    fun w7a08_safeMiniVarPercent_handlesNanInfinityAndOutOfRange() {
        assertEquals(0, safeMiniVarPercent(Float.NaN))
        assertEquals(0, safeMiniVarPercent(Float.POSITIVE_INFINITY))
        assertEquals(0, safeMiniVarPercent(Float.NEGATIVE_INFINITY))
        assertEquals(0, safeMiniVarPercent(-0.25f))
        assertEquals(100, safeMiniVarPercent(1.75f))
        assertEquals(63, safeMiniVarPercent(0.634f))
    }

    @Test
    fun w7a27_nearestTelemetryIndex_returnsMinusOneOnEmptyAndFindsClosest() {
        assertEquals(-1, nearestTelemetryIndex(emptyList(), 500L))
        val single = listOf(chartPoint(1000L))
        assertEquals(0, nearestTelemetryIndex(single, 0L))
        assertEquals(0, nearestTelemetryIndex(single, 2000L))

        val pts = listOf(chartPoint(100L), chartPoint(500L), chartPoint(900L))
        assertEquals(0, nearestTelemetryIndex(pts, 0L))
        assertEquals(0, nearestTelemetryIndex(pts, 250L))
        assertEquals(1, nearestTelemetryIndex(pts, 480L))
        assertEquals(2, nearestTelemetryIndex(pts, 1200L))
    }

    @Test
    fun w7a_telemetryX_handlesZeroDurationAndClampsBounds() {
        val xZeroDur = telemetryX(timeMs = 500L, durationMs = 0L, width = 300f)
        assertTrue(xZeroDur.isFinite())
        assertEquals(300f, xZeroDur, 0.01f)
        assertEquals(0f, telemetryX(timeMs = -100L, durationMs = 1000L, width = 300f), 0.01f)
        assertEquals(150f, telemetryX(timeMs = 500L, durationMs = 1000L, width = 300f), 0.01f)
    }

    @Test
    fun w7a12_opticalHeartRateScanner_concurrentSampleAndReset_noExceptions() {
        val scanner = OpticalHeartRateScanner()
        val failure = AtomicReference<Throwable?>(null)
        val latch = CountDownLatch(2)
        val pool = Executors.newFixedThreadPool(2)
        try {
            pool.execute {
                try {
                    for (i in 0 until 400) {
                        val snap = scanner.processOpticalSample(
                            meanRed = 180f + (i % 7),
                            meanGreen = 45f + (i % 5),
                            timestampMs = i * 33L
                        )
                        assertTrue(snap.currentBpm >= 0)
                    }
                } catch (t: Throwable) {
                    failure.compareAndSet(null, t)
                } finally {
                    latch.countDown()
                }
            }
            pool.execute {
                try {
                    for (i in 0 until 80) {
                        scanner.reset()
                        scanner.resetHrr60()
                    }
                } catch (t: Throwable) {
                    failure.compareAndSet(null, t)
                } finally {
                    latch.countDown()
                }
            }
            assertTrue("Concurrency stress test timed out", latch.await(5, TimeUnit.SECONDS))
            val err = failure.get()
            assertEquals("Concurrent processOpticalSample + reset must not throw", null, err)
        } finally {
            pool.shutdownNow()
        }
    }
}
