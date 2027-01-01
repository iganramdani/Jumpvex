package com.jumpropeai.sync

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class MonotonicClockSyncTest {

    @Test
    fun audioHardwareTimestampEliminates35msSchedulingJitter() {
        val sync = MonotonicClockSync()
        val sampleRate = 16_000
        val hopSamples = 160L // 10 ms at 16 kHz

        // Hardware captured frame 1600 at t = 10_000_000_000 ns (10_000 ms).
        // We just finished reading up to frame 1760 (10 ms later -> 10_010 ms),
        // but the AudioRecord thread was delayed by 35 ms of OS scheduling jitter (fallback = 10_045 ms).
        val hwFramePosition = 1_600L
        val hwNanoTime = 10_000_000_000L
        val totalFramesRead = hwFramePosition + hopSamples
        val jitteredFallbackNs = 10_045_000_000L // +35 ms scheduling lag

        val resolvedMs = sync.resolveAudioTimestampMs(
            totalFramesRead = totalFramesRead,
            sampleRate = sampleRate,
            hwFramePosition = hwFramePosition,
            hwNanoTime = hwNanoTime,
            hwValid = true,
            fallbackElapsedNs = jitteredFallbackNs
        )

        // Expected hardware timestamp is 10_010 ms, NOT 10_045 ms.
        val expectedMs = 10_010L
        assertTrue(
            "Expected hardware timestamp within 1 ms of $expectedMs ms, got $resolvedMs ms",
            abs(resolvedMs - expectedMs) <= 1L
        )
    }

    @Test
    fun cameraHalMonotonicDomainMismatchCalibratesZeroDriftAgainstAudio() {
        val sync = MonotonicClockSync()

        // Device slept for 2.5 seconds: elapsedRealtimeNanos (BOOTTIME) is 2.5s ahead of
        // Camera2 HAL timestamp (MONOTONIC).
        val bootOffsetNs = 2_500_000_000L
        val cameraHalFrame1Ns = 50_000_000_000L
        val elapsedFrame1Ns = cameraHalFrame1Ns + bootOffsetNs + 12_000_000L // +12 ms pipeline latency

        // Confirm domain offset across DOMAIN_LOCK_CONFIRM_FRAMES (3 consecutive consistent frames)
        sync.resolveCameraTimestampNs(
            imageTimestampNs = cameraHalFrame1Ns,
            elapsedRealtimeNs = elapsedFrame1Ns
        )
        val cameraHalFrame2Ns = cameraHalFrame1Ns + 33_333_333L
        val elapsedFrame2Ns = cameraHalFrame2Ns + bootOffsetNs + 15_000_000L
        sync.resolveCameraTimestampNs(
            imageTimestampNs = cameraHalFrame2Ns,
            elapsedRealtimeNs = elapsedFrame2Ns
        )
        val cameraHalFrame3Ns = cameraHalFrame2Ns + 33_333_333L
        val elapsedFrame3Ns = cameraHalFrame3Ns + bootOffsetNs + 14_000_000L
        val resolvedCam3Ns = sync.resolveCameraTimestampNs(
            imageTimestampNs = cameraHalFrame3Ns,
            elapsedRealtimeNs = elapsedFrame3Ns
        )

        // Next frame arrives 33.333 ms later on the sensor, but with 28 ms of pipeline/scheduling jitter.
        val cameraHalFrame4Ns = cameraHalFrame3Ns + 33_333_333L
        val elapsedFrame4Ns = cameraHalFrame4Ns + bootOffsetNs + 28_000_000L
        val resolvedCam4Ns = sync.resolveCameraTimestampNs(
            imageTimestampNs = cameraHalFrame4Ns,
            elapsedRealtimeNs = elapsedFrame4Ns
        )

        // Inter-frame delta must preserve exact sensor 33.333 ms cadence (not 49.333 ms wall-clock jitter).
        val dtNs = resolvedCam4Ns - resolvedCam3Ns
        assertTrue(
            "Expected sensor dt ~33.333 ms, got ${dtNs / 1_000_000.0} ms",
            abs(dtNs - 33_333_333L) <= 1_000_000L
        )

        // And the resolved camera timestamp must be aligned to BOOTTIME (within 40 ms of elapsedRealtimeNs, not 2.5s off).
        val driftFromBoottimeMs = abs(elapsedFrame4Ns - resolvedCam4Ns) / 1_000_000L
        assertTrue(
            "Expected camera timestamp aligned to BOOTTIME (< 40 ms), got $driftFromBoottimeMs ms",
            driftFromBoottimeMs < 40L
        )
    }

    @Test
    fun halFailureAndInvalidTimestampsFallbackMonotonically() {
        val sync = MonotonicClockSync()

        // Valid hardware timestamp at 20_000 ms
        val t1Ms = sync.resolveAudioTimestampMs(
            totalFramesRead = 3_200L,
            sampleRate = 16_000,
            hwFramePosition = 3_200L,
            hwNanoTime = 20_000_000_000L,
            hwValid = true,
            fallbackElapsedNs = 20_005_000_000L
        )
        assertEquals(20_000L, t1Ms)

        // Next call: HAL returns ERROR_INVALID_OPERATION (hwValid = false) and fallback slightly behind due to clock skew
        val t2Ms = sync.resolveAudioTimestampMs(
            totalFramesRead = 3_360L,
            sampleRate = 16_000,
            hwFramePosition = 0L,
            hwNanoTime = 0L,
            hwValid = false,
            fallbackElapsedNs = 19_995_000_000L
        )
        assertTrue("Audio timestamp must remain monotonic: t2=$t2Ms < t1=$t1Ms", t2Ms >= t1Ms)

        // Camera invalid imageInfo.timestamp <= 0 falls back to elapsedRealtimeNanos monotonically
        val cam1Ns = sync.resolveCameraTimestampNs(imageTimestampNs = 0L, elapsedRealtimeNs = 30_000_000_000L)
        val cam2Ns = sync.resolveCameraTimestampNs(imageTimestampNs = -1L, elapsedRealtimeNs = 29_990_000_000L)
        assertEquals(30_000_000_000L, cam1Ns)
        assertTrue("Camera timestamp must remain monotonic: cam2=$cam2Ns < cam1=$cam1Ns", cam2Ns >= cam1Ns)
    }

    @Test
    fun p2_07_singleFrameWarmupSpikeDoesNotShiftClockOrClampSubsequentFrames() {
        val sync = MonotonicClockSync()

        // Frame #0 suffers a 650 ms cold-start HAL warm-up stall (> 500 ms threshold)
        val f0ImgNs = 50_000_000_000L
        val f0ElapsedNs = f0ImgNs + 650_000_000L
        val r0 = sync.resolveCameraTimestampNs(imageTimestampNs = f0ImgNs, elapsedRealtimeNs = f0ElapsedNs)

        // Frame #1 arrives normally 33.333 ms later with 12 ms pipeline latency (same clock domain)
        val f1ImgNs = f0ImgNs + 33_333_333L
        val f1ElapsedNs = f1ImgNs + 12_000_000L
        val r1 = sync.resolveCameraTimestampNs(imageTimestampNs = f1ImgNs, elapsedRealtimeNs = f1ElapsedNs)

        // Frame #2 arrives normally 33.333 ms later
        val f2ImgNs = f1ImgNs + 33_333_333L
        val f2ElapsedNs = f2ImgNs + 12_000_000L
        val r2 = sync.resolveCameraTimestampNs(imageTimestampNs = f2ImgNs, elapsedRealtimeNs = f2ElapsedNs)

        // Frame #0 must NOT apply the unconfirmed +650 ms offset
        assertEquals(f0ImgNs, r0)
        // Subsequent frames must NOT be clamped to dt = 0 ms
        assertEquals(33_333_333L, r1 - r0)
        assertEquals(33_333_333L, r2 - r1)
    }
}
