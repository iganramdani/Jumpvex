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
        val kCount = RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS
        val splitRatio = 2.0f
        val binsX = 384 // 192 * 2
        val binsY = 512 // 256 * 2

        // Sub-pixel target coordinates (fractional bins, e.g., 100.35 -> bin 200.70)
        val targetX = FloatArray(kCount) { idx -> 24.35f + idx * 5.2f }
        val targetY = FloatArray(kCount) { idx -> 30.65f + idx * 7.1f }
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
        val kCount = RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS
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
    fun missingModelFileReturnsUnavailableWithoutCrashAndNeverAppendsTtaSuffix() {
        val missingFile = File("/nonexistent/jumpvex/models/rtmpose_t_halpe26.onnx")
        val provider = RtmPoseOnnxProvider(
            context = null,
            flipTtaEnabled = true,
            modelFileOverride = missingFile
        )
        assertFalse("Provider must report unavailable when weights are missing", provider.isAvailable())
        assertEquals("rtmpose_model_not_installed", provider.unavailabilityReason())
        assertEquals("RTMPOSE_T_HALPE26_ONNX_SIMCC", provider.capabilities.backendName)
        provider.close()
    }

    @Test
    fun halpe26AssetDiscoveryResolvesHalpe26Only() {
        assertEquals("rtmpose_t_halpe26.onnx", RtmPoseOnnxProvider.HALPE26_MODEL_FILENAME)
        assertEquals(26, RtmPoseOnnxProvider.NUM_HALPE26_KEYPOINTS)
        assertFalse(RtmPoseOnnxProvider.HALPE26_BGR_ORDER)

        val halpePresent = RtmPoseOnnxProvider.resolvePreferredModelName { name ->
            name == "rtmpose_t_halpe26.onnx"
        }
        assertEquals("rtmpose_t_halpe26.onnx", halpePresent)

        val legacyOnly = RtmPoseOnnxProvider.resolvePreferredModelName { name ->
            name == "rtmpose_m.onnx"
        }
        assertEquals(null, legacyOnly)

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
