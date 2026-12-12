package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import org.junit.Assert.*
import org.junit.Test

class KinematicSignalExtractorReusableTest {
    private fun pose(ts: Long, hip: Float): PoseFrame {
        val points = mapOf(
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(200f, hip - 120f, .95f),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(280f, hip - 120f, .95f),
            BodyLandmark.LEFT_HIP to LandmarkPoint(210f, hip, .95f),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(270f, hip, .95f),
            BodyLandmark.LEFT_KNEE to LandmarkPoint(210f, hip + 90f, .95f),
            BodyLandmark.RIGHT_KNEE to LandmarkPoint(270f, hip + 90f, .95f),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(210f, hip + 180f, .95f),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(270f, hip + 180f, .95f)
        )
        return PoseFrame(points, ts, 480, 640, false)
    }

    @Test fun reusableLiveFrameMatchesOwnedSnapshots() {
        val owned = KinematicSignalExtractor()
        val live = KinematicSignalExtractor()
        val reusable = FeatureFrame(0, FloatArray(FeatureFrame.NUM_CHANNELS), 0f, 0f, 0f, false, false)
        for (i in 0..20) {
            val input = pose(i * 33L, 300f + (i % 5) * 4f)
            val snapshot = owned.extract(input)
            val result = live.extract(input, outputFrame = reusable)
            assertSame(reusable, result)
            assertSame(reusable.channels, result.channels)
            assertArrayEquals(snapshot.channels, result.channels, 1e-5f)
            assertEquals(snapshot.ankleJerkNormPerSec3, result.ankleJerkNormPerSec3, 1e-5f)
        }
    }
}
