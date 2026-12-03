package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class KinematicSignalExtractorDtResamplingTest {

    private fun makePoseFrame(timestampMs: Long, hipY: Float, ankleY: Float): PoseFrame {
        val landmarks = mapOf(
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(200f, hipY - 120f, 0.95f),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(280f, hipY - 120f, 0.95f),
            BodyLandmark.LEFT_HIP to LandmarkPoint(210f, hipY, 0.95f),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(270f, hipY, 0.95f),
            BodyLandmark.LEFT_KNEE to LandmarkPoint(210f, hipY + 90f, 0.95f),
            BodyLandmark.RIGHT_KNEE to LandmarkPoint(270f, hipY + 90f, 0.95f),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(210f, ankleY, 0.95f),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(270f, ankleY, 0.95f)
        )
        return PoseFrame(
            landmarks = landmarks,
            timestampMs = timestampMs,
            imageWidth = 480,
            imageHeight = 640,
            isMirrored = false
        )
    }

    @Test
    fun velocityUsesActualDtNsUnder20FpsFrameDrop() {
        val extractor = KinematicSignalExtractor()
        // Frame 0 at t = 0 ns
        extractor.extract(makePoseFrame(0L, hipY = 300f, ankleY = 480f), timestampNs = 0L)
        // Frame 1 at t = 50 ms (20 FPS thermal throttle), hip moves up 12 px (= 0.1 torso)
        // Actual velocity should be ~0.1 / 0.05s = 2.0 torso/s (NOT 0.1 / 0.0333s = 3.0 torso/s)
        extractor.extract(makePoseFrame(50L, hipY = 288f, ankleY = 468f), timestampNs = 50_000_000L)

        assertEquals(0.05f, extractor.lastDtSec, 1e-4f)
        assertTrue(
            "Expected hip velocity ~2.0 torso/s with actual 50ms dt, got ${extractor.hipVelocityNormPerSec}",
            extractor.hipVelocityNormPerSec in 1.5f..2.5f
        )
        assertFalse(extractor.hipVelocityNormPerSec.isNaN())
        assertFalse(extractor.hipAccelNormPerSec2.isNaN())
    }

    @Test
    fun resamples20FpsStreamOnto33MsGridWhenDtDeviatesOver20Percent() {
        val extractor = KinematicSignalExtractor()
        val emittedTimestamps = mutableListOf<Long>()
        val emittedHipY = mutableListOf<Float>()

        // Simulate 20 FPS (50 ms interval, +50% deviation > 20% threshold) over 200 ms (5 raw frames)
        val rawTimesNs = longArrayOf(0L, 50_000_000L, 100_000_000L, 150_000_000L, 200_000_000L)
        val hipYs = floatArrayOf(300f, 280f, 260f, 280f, 300f)

        for (i in rawTimesNs.indices) {
            val frame = makePoseFrame(rawTimesNs[i] / 1_000_000L, hipY = hipYs[i], ankleY = hipYs[i] + 180f)
            extractor.extractResampledTo30Fps(frame, timestampNs = rawTimesNs[i]) { tsNs, ch ->
                emittedTimestamps.add(tsNs)
                emittedHipY.add(ch[0])
            }
        }

        // Over 200 ms on a 33.333 ms grid, we expect 7 frames: 0, 33.3, 66.7, 100, 133.3, 166.7, 200 ms
        assertTrue(
            "Expected >= 6 resampled frames on 33.3ms grid for 200ms @ 20fps, got ${emittedTimestamps.size}",
            emittedTimestamps.size >= 6
        )
        for (i in 1 until emittedTimestamps.size) {
            val dtNs = emittedTimestamps[i] - emittedTimestamps[i - 1]
            assertEquals(
                "Grid spacing must stay locked to 33.333 ms",
                KinematicSignalExtractor.NOMINAL_DT_NS.toDouble(),
                dtNs.toDouble(),
                1_000_000.0
            )
        }
        assertTrue(emittedHipY.all { it.isFinite() })
    }

    @Test
    fun guardsAgainstZeroOrNegativeDtWithoutNanOrInfinity() {
        val extractor = KinematicSignalExtractor()
        extractor.extract(makePoseFrame(100L, hipY = 300f, ankleY = 480f), timestampNs = 100_000_000L)
        // Duplicate timestamp (dt = 0)
        extractor.extract(makePoseFrame(100L, hipY = 290f, ankleY = 470f), timestampNs = 100_000_000L)
        assertTrue(extractor.hipVelocityNormPerSec.isFinite())
        assertTrue(extractor.hipAccelNormPerSec2.isFinite())
        assertEquals(0f, abs(extractor.hipVelocityNormPerSec), 1e-6f)
    }
}
