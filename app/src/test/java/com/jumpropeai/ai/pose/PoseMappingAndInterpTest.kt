package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap

class PoseMappingAndInterpTest {

    @Test
    fun mediaPipeUprightRotationProjectionMatchesAllFourOrientations() {
        val (x0, y0) = MediaPipeLandmarkMapper.rotateNormalizedToUpright(0.2f, 0.3f, 0)
        assertEquals(0.2f, x0, 1e-5f)
        assertEquals(0.3f, y0, 1e-5f)

        // 90 deg CW: top-left (0, 0) -> top-right (1, 0); (0.2, 0.3) -> (0.7, 0.2)
        val (x90, y90) = MediaPipeLandmarkMapper.rotateNormalizedToUpright(0.2f, 0.3f, 90)
        assertEquals(0.7f, x90, 1e-5f)
        assertEquals(0.2f, y90, 1e-5f)

        // 180 deg: (0.2, 0.3) -> (0.8, 0.7)
        val (x180, y180) = MediaPipeLandmarkMapper.rotateNormalizedToUpright(0.2f, 0.3f, 180)
        assertEquals(0.8f, x180, 1e-5f)
        assertEquals(0.7f, y180, 1e-5f)

        // 270 deg CW: (0.2, 0.3) -> (0.3, 0.8)
        val (x270, y270) = MediaPipeLandmarkMapper.rotateNormalizedToUpright(0.2f, 0.3f, 270)
        assertEquals(0.3f, x270, 1e-5f)
        assertEquals(0.8f, y270, 1e-5f)
    }

    @Test
    fun mlKitMapperPopulatesNormalizedCoordinatesAndZeroesWorld3D() {
        val caps = PoseCapabilities(true, false, 30, "MLKIT_FAST_NV21")
        val raw = mapOf(
            BodyLandmark.NOSE to MlKitLandmarkMapper.RawPoint(180f, 120f, -15f, 0.95f),
            BodyLandmark.LEFT_ANKLE to MlKitLandmarkMapper.RawPoint(144f, 432f, 5f, 0.88f)
        )
        val pf = MlKitLandmarkMapper.mapRawPointsToPoseFrame(
            rawPoints = raw,
            timestampMs = 500L,
            imageWidth = 360,
            imageHeight = 480,
            isMirrored = true,
            capabilities = caps,
            inferenceMs = 24.5f
        )
        assertEquals(24.5f, pf.inferenceMs, 1e-4f)
        val nose = pf.landmarks[BodyLandmark.NOSE]!!
        assertEquals(0.5f, nose.normalizedX, 1e-4f)
        assertEquals(0.25f, nose.normalizedY, 1e-4f)
        assertEquals(0f, nose.torsoNormalizedZ, 1e-5f)
        assertEquals(0.95f, nose.confidence, 1e-4f)
    }

    @Test
    fun poseStrideInterpolatorAdaptsBudgetAndLinearlyInterpolatesLandmarks() {
        val interp = PoseStrideInterpolator(effectiveInputFps = 30f) // targetMs = 35.0 ms
        // Warmup 12 frames at 55 ms (exceeds 35 * 1.35 = 47.25 ms -> 2:1 stride)
        repeat(12) { interp.recordInferenceMs(55f) }
        assertEquals(PoseStrideInterpolator.StrideMode.STRIDE_2_TO_1, interp.strideMode)
        assertTrue(interp.isStrided)
        // Must never skip when no previous anchor or when already holding a pending skipped frame
        assertFalse(interp.shouldSkipInferenceForStride(hasPreviousAnchor = false, hasPendingSkipped = false))
        assertFalse(interp.shouldSkipInferenceForStride(hasPreviousAnchor = true, hasPendingSkipped = true))

        val caps = PoseCapabilities(true, true, 60, "MEDIAPIPE_FULL_CPU_FALLBACK")
        val m0 = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java).apply {
            put(BodyLandmark.LEFT_HIP, LandmarkPoint(100f, 200f, 0.8f, 0f, 0.2f, 0.4f, 0.1f))
            put(BodyLandmark.NOSE, LandmarkPoint(100f, 50f, 0.9f, 0f, 0.2f, 0.1f, 0f))
        }
        val m1 = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java).apply {
            put(BodyLandmark.LEFT_HIP, LandmarkPoint(120f, 240f, 1.0f, 0f, 0.4f, 0.6f, 0.3f))
            // NOSE missing in next frame -> must be dropped cleanly
        }
        val p0 = PoseFrame(m0, 1000L, 320, 480, false, caps)
        val p1 = PoseFrame(m1, 1066L, 320, 480, false, caps)
        val mid = PoseStrideInterpolator.interpolate(p0, p1, 1033L)
        val hipMid = mid.landmarks[BodyLandmark.LEFT_HIP]!!
        assertEquals(110f, hipMid.x, 1e-3f)
        assertEquals(220f, hipMid.y, 1e-3f)
        assertEquals(0.9f, hipMid.confidence, 1e-3f)
        assertEquals(0.3f, hipMid.normalizedX, 1e-3f)
        assertEquals(0.5f, hipMid.normalizedY, 1e-3f)
        assertNull("Landmark missing in endpoint must be dropped", mid.landmarks[BodyLandmark.NOSE])
    }
}
