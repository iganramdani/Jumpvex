package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.KinematicSignalExtractor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap

class PoseMappingAndInterpTest {

    @Test
    fun halpe26MappingPopulatesAll26KeypointsAndFootTriangleWithZeroWorld3D() {
        val xyc78 = FloatArray(RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS * 3)
        for (k in 0 until RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS) {
            xyc78[k * 3] = 60f + k * 8f
            xyc78[k * 3 + 1] = 80f + k * 12f
            xyc78[k * 3 + 2] = 0.92f
        }
        val caps = PoseCapabilities(true, false, 60, "RTMPOSE_T_HALPE26_ONNX_SIMCC")
        val pf = RtmPoseOnnxProvider.mapHalpe26KeypointsToPoseFrame(
            keypointsXyc78 = xyc78,
            timestampMs = 500L,
            imageWidth = 360,
            imageHeight = 480,
            isMirrored = true,
            capabilities = caps,
            inferenceMs = 8.5f
        )
        assertEquals(8.5f, pf.inferenceMs, 1e-4f)
        assertFalse(pf.capabilities.hasWorld3D)
        assertTrue(pf.capabilities.hasFootTriangle)
        // All 26 Halpe26 keypoints + 2 composite foot index points = 28 mapped BodyLandmark entries
        assertEquals(28, pf.landmarks.size)
        val nose = pf.landmarks[BodyLandmark.NOSE]!!
        assertEquals(60f / 360f, nose.normalizedX, 1e-4f)
        assertEquals(80f / 480f, nose.normalizedY, 1e-4f)
        assertEquals(0f, nose.torsoNormalizedZ, 1e-5f)
        assertEquals(0.92f, nose.confidence, 1e-4f)
        assertNotNull(pf.landmarks[BodyLandmark.HEAD])
        assertNotNull(pf.landmarks[BodyLandmark.NECK])
        assertNotNull(pf.landmarks[BodyLandmark.HIP_CENTER])
        assertNotNull(pf.landmarks[BodyLandmark.LEFT_BIG_TOE])
        assertNotNull(pf.landmarks[BodyLandmark.RIGHT_BIG_TOE])
        assertNotNull(pf.landmarks[BodyLandmark.LEFT_SMALL_TOE])
        assertNotNull(pf.landmarks[BodyLandmark.RIGHT_SMALL_TOE])
        assertNotNull(pf.landmarks[BodyLandmark.LEFT_HEEL])
        assertNotNull(pf.landmarks[BodyLandmark.RIGHT_HEEL])
        assertTrue(PoseFrame.HALPE26_SKELETON_CONNECTIONS.contains(BodyLandmark.HEAD to BodyLandmark.NECK))
        assertTrue(PoseFrame.HALPE26_SKELETON_CONNECTIONS.contains(BodyLandmark.NECK to BodyLandmark.HIP_CENTER))
        assertTrue(PoseFrame.HALPE26_SKELETON_CONNECTIONS.contains(BodyLandmark.LEFT_BIG_TOE to BodyLandmark.LEFT_SMALL_TOE))
    }

    @Test
    fun halpe26KinematicSignalExtractorProduces24ChWithCh12Zeroed() {
        val xyc78 = FloatArray(RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS * 3)
        fun setKp(idx: Int, x: Float, y: Float, c: Float = 0.95f) {
            xyc78[idx * 3] = x
            xyc78[idx * 3 + 1] = y
            xyc78[idx * 3 + 2] = c
        }
        setKp(0, 180f, 80f)   // nose
        setKp(5, 140f, 140f)  // l_shoulder
        setKp(6, 220f, 140f)  // r_shoulder
        setKp(7, 125f, 210f)  // l_elbow
        setKp(8, 235f, 210f)  // r_elbow
        setKp(9, 115f, 265f)  // l_wrist
        setKp(10, 245f, 265f) // r_wrist
        setKp(11, 155f, 270f) // l_hip
        setKp(12, 205f, 270f) // r_hip
        setKp(13, 155f, 360f) // l_knee
        setKp(14, 205f, 360f) // r_knee
        setKp(15, 155f, 440f) // l_ankle
        setKp(16, 205f, 440f) // r_ankle
        setKp(17, 180f, 55f)  // head
        setKp(18, 180f, 120f) // neck
        setKp(19, 180f, 270f) // hip_center
        setKp(20, 150f, 460f) // l_big_toe
        setKp(21, 210f, 460f) // r_big_toe
        setKp(22, 142f, 458f) // l_small_toe
        setKp(23, 218f, 458f) // r_small_toe
        setKp(24, 158f, 452f) // l_heel
        setKp(25, 202f, 452f) // r_heel

        val caps = PoseCapabilities(true, false, 60, "RTMPOSE_T_HALPE26_ONNX_SIMCC")
        val frame = RtmPoseOnnxProvider.mapHalpe26KeypointsToPoseFrame(
            keypointsXyc78 = xyc78,
            timestampMs = 1000L,
            imageWidth = 360,
            imageHeight = 480,
            isMirrored = false,
            capabilities = caps
        )
        val extractor = KinematicSignalExtractor(useHalpe26 = true)
        val feat = extractor.extract(frame)
        assertEquals(FeatureFrame.NUM_CHANNELS, feat.channels.size)
        assertEquals("Locked empirical contract: ch[12] must be 0.0f", 0.0f, feat.channels[12], 1e-6f)
        assertFalse(feat.hasWorld3D)
        assertTrue(feat.torsoScalePx > 0f)
        for (c in 0 until FeatureFrame.NUM_CHANNELS) {
            assertTrue("Channel $c must be finite", feat.channels[c].isFinite())
        }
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

        val caps = PoseCapabilities(true, false, 60, "RTMPOSE_T_HALPE26_ONNX_SIMCC")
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
