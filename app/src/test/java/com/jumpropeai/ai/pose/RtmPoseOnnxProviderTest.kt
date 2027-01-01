package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.exp

class RtmPoseOnnxProviderTest {

    private fun buildGaussianSimCc1D(
        numKeypoints: Int,
        numBins: Int,
        centersBin: FloatArray,
        peakLogit: Float = 8.0f,
        sigmaBins: Float = 1.6f
    ): FloatArray {
        val out = FloatArray(numKeypoints * numBins)
        val inv2Sig2 = 1.0f / (2.0f * sigmaBins * sigmaBins)
        for (k in 0 until numKeypoints) {
            val c = centersBin[k]
            val off = k * numBins
            for (b in 0 until numBins) {
                val d = b.toFloat() - c
                out[off + b] = -4.0f + (peakLogit + 4.0f) * exp((-d * d * inv2Sig2).toDouble()).toFloat()
            }
        }
        return out
    }

    @Test
    fun simCcSubPixelDecodingRecoversFractionalPeakWithHighPrecision() {
        val kCount = RtmPoseOnnxProvider.NUM_COCO_KEYPOINTS
        val splitRatio = 2.0f
        val binsX = 384 // 192 * 2
        val binsY = 512 // 256 * 2

        // Sub-pixel target coordinates (fractional bins, e.g., 100.35 -> bin 200.70)
        val targetX = FloatArray(kCount) { idx -> 40.35f + idx * 6.2f }
        val targetY = FloatArray(kCount) { idx -> 50.65f + idx * 9.1f }
        val centersBinX = FloatArray(kCount) { idx -> targetX[idx] * splitRatio }
        val centersBinY = FloatArray(kCount) { idx -> targetY[idx] * splitRatio }

        val simccX = buildGaussianSimCc1D(kCount, binsX, centersBinX)
        val simccY = buildGaussianSimCc1D(kCount, binsY, centersBinY)

        val decoded = RtmPoseOnnxProvider.decodeSimCc(
            simccX = simccX,
            simccY = simccY,
            numKeypoints = kCount,
            numBinsX = binsX,
            numBinsY = binsY,
            splitRatio = splitRatio,
            windowRadius = 4,
            temperature = 1.0f
        )

        assertEquals(kCount, decoded.size)
        for (k in 0 until kCount) {
            assertEquals("Sub-pixel X mismatch for kp $k", targetX[k], decoded[k].x, 0.15f)
            assertEquals("Sub-pixel Y mismatch for kp $k", targetY[k], decoded[k].y, 0.15f)
            assertTrue("Expected high confidence for sharp peak kp $k", decoded[k].confidence > 0.95f)
        }
    }

    @Test
    fun simCcDecodingRejectsFlatAndNanLogitsCleanly() {
        val kCount = RtmPoseOnnxProvider.NUM_COCO_KEYPOINTS
        val binsX = 64
        val binsY = 64
        val flatX = FloatArray(kCount * binsX) { 1.0f }
        val flatY = FloatArray(kCount * binsY) { 1.0f }
        flatX[0] = Float.NaN
        flatY[1] = Float.POSITIVE_INFINITY

        val decoded = RtmPoseOnnxProvider.decodeSimCc(
            simccX = flatX,
            simccY = flatY,
            numKeypoints = kCount,
            numBinsX = binsX,
            numBinsY = binsY,
            splitRatio = 2.0f
        )
        assertEquals(kCount, decoded.size)
        for (kp in decoded) {
            assertTrue(kp.x.isFinite() && kp.y.isFinite() && kp.confidence.isFinite())
            assertEquals(0.0f, kp.confidence, 1e-5f)
        }
    }

    @Test
    fun flipTtaAveragesMirroredCocoLeftRightSymmetryWithConfidenceWeighting() {
        val kCount = RtmPoseOnnxProvider.NUM_COCO_KEYPOINTS
        val splitRatio = 2.0f
        val binsX = 384
        val binsY = 512
        val maxCoordX = (binsX - 1).toFloat() / splitRatio

        // Normal pose: left shoulder (5) at x=60, right shoulder (6) at x=130, nose (0) at x=95
        val normX = FloatArray(kCount) { 95.0f }
        val normY = FloatArray(kCount) { 100.0f }
        normX[0] = 95.0f
        normY[0] = 50.0f
        normX[5] = 60.0f
        normY[5] = 90.0f
        normX[6] = 130.0f
        normY[6] = 92.0f
        normX[15] = 70.0f
        normY[15] = 220.0f
        normX[16] = 120.0f
        normY[16] = 218.0f

        // Flipped pose: horizontal mirror AND left-right COCO channel swap with a +2px offset on flipped left shoulder
        val flipX = FloatArray(kCount) { maxCoordX - 95.0f }
        val flipY = FloatArray(kCount) { 100.0f }
        flipX[0] = maxCoordX - 95.0f
        flipY[0] = 50.0f
        // Flipped index 6 corresponds to normal index 5 (left shoulder)
        flipX[6] = maxCoordX - 62.0f
        flipY[6] = 90.0f
        // Flipped index 5 corresponds to normal index 6 (right shoulder)
        flipX[5] = maxCoordX - 130.0f
        flipY[5] = 92.0f
        // Flipped index 16 corresponds to normal index 15 (left ankle)
        flipX[16] = maxCoordX - 70.0f
        flipY[16] = 220.0f
        // Flipped index 15 corresponds to normal index 16 (right ankle)
        flipX[15] = maxCoordX - 120.0f
        flipY[15] = 218.0f

        val normalSimX = buildGaussianSimCc1D(kCount, binsX, FloatArray(kCount) { normX[it] * splitRatio }, peakLogit = 8.0f)
        val normalSimY = buildGaussianSimCc1D(kCount, binsY, FloatArray(kCount) { normY[it] * splitRatio }, peakLogit = 8.0f)
        val flippedSimX = buildGaussianSimCc1D(kCount, binsX, FloatArray(kCount) { flipX[it] * splitRatio }, peakLogit = 8.0f)
        val flippedSimY = buildGaussianSimCc1D(kCount, binsY, FloatArray(kCount) { flipY[it] * splitRatio }, peakLogit = 8.0f)

        val fused = RtmPoseOnnxProvider.decodeSimCcWithFlipTta(
            normalSimccX = normalSimX,
            normalSimccY = normalSimY,
            flippedSimccX = flippedSimX,
            flippedSimccY = flippedSimY,
            numKeypoints = kCount,
            numBinsX = binsX,
            numBinsY = binsY,
            splitRatio = splitRatio
        )

        assertEquals(kCount, fused.size)
        // Nose remains centered
        assertEquals(95.0f, fused[0].x, 0.15f)
        assertEquals(50.0f, fused[0].y, 0.15f)
        // Left shoulder (5) averages 60.0 and 62.0 -> 61.0 with equal confidence
        assertEquals(61.0f, fused[5].x, 0.15f)
        assertEquals(90.0f, fused[5].y, 0.15f)
        // Right shoulder (6) matches swapped flipped index 5 -> 130.0
        assertEquals(130.0f, fused[6].x, 0.15f)
        assertEquals(92.0f, fused[6].y, 0.15f)
        // Ankles (15, 16) swap symmetrically
        assertEquals(70.0f, fused[15].x, 0.15f)
        assertEquals(120.0f, fused[16].x, 0.15f)
    }

    @Test
    fun mapCocoKeypointsToPoseFrameScalesAndPopulatesNormalizedCoordinates() {
        val kps = Array(RtmPoseOnnxProvider.NUM_COCO_KEYPOINTS) {
            RtmPoseOnnxProvider.SimCcKeypoint(96f, 128f, 0.90f)
        }
        val caps = PoseCapabilities(false, false, 60, "RTMPOSE_M_ONNX_SIMCC")
        val frame = RtmPoseOnnxProvider.mapCocoKeypointsToPoseFrame(
            keypoints = kps,
            timestampMs = 500L,
            imageWidth = 384,
            imageHeight = 512,
            isMirrored = false,
            capabilities = caps,
            inputWidth = 192,
            inputHeight = 256,
            inferenceMs = 12.5f
        )

        assertEquals(500L, frame.timestampMs)
        assertEquals(12.5f, frame.inferenceMs, 1e-4f)
        val nose = frame.landmarks[BodyLandmark.NOSE]
        assertNotNull(nose)
        assertEquals(192f, nose!!.x, 1e-3f)
        assertEquals(256f, nose.y, 1e-3f)
        assertEquals(0.5f, nose.normalizedX, 1e-4f)
        assertEquals(0.5f, nose.normalizedY, 1e-4f)
        assertEquals(0.90f, nose.confidence, 1e-4f)
        assertNotNull(frame.landmarks[BodyLandmark.LEFT_ANKLE])
        assertNotNull(frame.landmarks[BodyLandmark.RIGHT_ANKLE])
    }

    @Test
    fun missingModelFileReturnsUnavailableWithoutCrash() {
        val missingFile = File("/nonexistent/jumpvex/models/rtmpose_m.onnx")
        val provider = RtmPoseOnnxProvider(
            context = null,
            flipTtaEnabled = true,
            modelFileOverride = missingFile
        )
        assertFalse("Provider must report unavailable when weights are missing", provider.isAvailable())
        assertEquals("rtmpose_model_not_installed", provider.unavailabilityReason())
        assertEquals("RTMPOSE_M_ONNX_SIMCC_TTA", provider.capabilities.backendName)
        provider.close()
    }

    @Test
    fun halpe26AssetDiscoveryPrefersHalpe26BeforeLegacyCocoModel() {
        assertEquals("rtmpose_t_halpe26.onnx", RtmPoseOnnxProvider.HALPE26_MODEL_FILENAME)
        assertEquals(26, RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS)
        assertFalse(RtmPoseOnnxProvider.HALPE26_BGR_ORDER)

        val bothPresent = RtmPoseOnnxProvider.resolvePreferredModelName { name ->
            name == "rtmpose_t_halpe26.onnx" || name == "rtmpose_m.onnx"
        }
        assertEquals("rtmpose_t_halpe26.onnx", bothPresent)

        val fallbackOnly = RtmPoseOnnxProvider.resolvePreferredModelName { name ->
            name == "rtmpose_m.onnx"
        }
        assertEquals("rtmpose_m.onnx", fallbackOnly)

        val nonePresent = RtmPoseOnnxProvider.resolvePreferredModelName { false }
        assertEquals(null, nonePresent)
    }

    @Test
    fun halpe26SimCcDecodeAndPoseFrameMappingPreserve26KeypointsAndFootTriangle() {
        val kCount = RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS
        val splitRatio = RtmPoseOnnxProvider.DEFAULT_SIMCC_SPLIT_RATIO
        val binsX = 384
        val binsY = 512

        val targetX = FloatArray(kCount) { idx -> 24.25f + idx * 5.1f }
        val targetY = FloatArray(kCount) { idx -> 30.75f + idx * 7.2f }
        val simccX = buildGaussianSimCc1D(kCount, binsX, FloatArray(kCount) { targetX[it] * splitRatio })
        val simccY = buildGaussianSimCc1D(kCount, binsY, FloatArray(kCount) { targetY[it] * splitRatio })

        val decoded = RtmPoseOnnxProvider.decodeSimCc(
            simccX = simccX,
            simccY = simccY,
            numKeypoints = kCount,
            numBinsX = binsX,
            numBinsY = binsY,
            splitRatio = splitRatio,
            windowRadius = RtmPoseOnnxProvider.DEFAULT_SOFT_ARGMAX_RADIUS,
            temperature = RtmPoseOnnxProvider.DEFAULT_SOFT_ARGMAX_TEMP
        )
        assertEquals(26, decoded.size)
        for (k in 0 until kCount) {
            assertEquals("Halpe26 X mismatch for kp $k", targetX[k], decoded[k].x, 0.15f)
            assertEquals("Halpe26 Y mismatch for kp $k", targetY[k], decoded[k].y, 0.15f)
            assertTrue("Expected sharp confidence for kp $k", decoded[k].confidence > 0.95f)
        }

        val xyc78 = FloatArray(kCount * 3)
        for (k in 0 until kCount) {
            xyc78[k * 3] = 100f + k * 2f
            xyc78[k * 3 + 1] = 200f + k * 3f
            xyc78[k * 3 + 2] = 0.90f
        }
        // Left big toe (20) at (140, 260) and left small toe (22) at (144, 266) -> avg (142, 263)
        val caps = PoseCapabilities(true, false, 60, "RTMPOSE_T_HALPE26_ONNX_SIMCC")
        val frame = RtmPoseOnnxProvider.mapHalpe26KeypointsToPoseFrame(
            keypointsXyc78 = xyc78,
            timestampMs = 750L,
            imageWidth = 360,
            imageHeight = 640,
            isMirrored = false,
            capabilities = caps,
            inferenceMs = 6.4f
        )
        assertEquals(750L, frame.timestampMs)
        assertTrue(frame.capabilities.hasFootTriangle)
        assertNotNull(frame.landmarks[BodyLandmark.HEAD])
        assertNotNull(frame.landmarks[BodyLandmark.NECK])
        assertNotNull(frame.landmarks[BodyLandmark.HIP_CENTER])
        assertNotNull(frame.landmarks[BodyLandmark.LEFT_EYE])
        assertNotNull(frame.landmarks[BodyLandmark.RIGHT_EYE])
        assertNotNull(frame.landmarks[BodyLandmark.LEFT_EAR])
        assertNotNull(frame.landmarks[BodyLandmark.RIGHT_EAR])
        assertNotNull(frame.landmarks[BodyLandmark.LEFT_BIG_TOE])
        assertNotNull(frame.landmarks[BodyLandmark.RIGHT_BIG_TOE])
        assertNotNull(frame.landmarks[BodyLandmark.LEFT_SMALL_TOE])
        assertNotNull(frame.landmarks[BodyLandmark.RIGHT_SMALL_TOE])
        assertNotNull(frame.landmarks[BodyLandmark.LEFT_HEEL])
        assertNotNull(frame.landmarks[BodyLandmark.RIGHT_HEEL])
        val leftFoot = frame.landmarks[BodyLandmark.LEFT_FOOT_INDEX]
        assertNotNull(leftFoot)
        assertEquals(142f, leftFoot!!.x, 1e-3f)
        assertEquals(263f, leftFoot.y, 1e-3f)
    }
}
