package com.jumpropeai.nativebridge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI

class JumpvexNativeBridgeTest {

    private fun directFloatBuf(values: FloatArray): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in values) buf.putFloat(v)
        buf.rewind()
        return buf
    }

    @Test
    fun hpssSubBandIsolateAndStep_extremeFiniteFlux_neverOverflowsToInfinity() {
        val imp = floatArrayOf(0f, 0f, 0f, 1e20f, 0f, 0f, 0f, 0f, 0f)
        val who = floatArrayOf(0f, 0f, 0f, 1e20f, 0f, 0f, 0f, 0f, 0f)
        val impBuf = directFloatBuf(imp)
        val whoBuf = directFloatBuf(who)
        val outImp = ByteBuffer.allocateDirect(imp.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        val outWho = ByteBuffer.allocateDirect(who.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        val outGated = ByteBuffer.allocateDirect(imp.size * 4).order(ByteOrder.LITTLE_ENDIAN)

        assertTrue(
            JumpvexNativeBridge.hpssSubBandIsolateDirect(
                impactDirect = impBuf,
                whooshDirect = whoBuf,
                count = imp.size,
                hpssWindow = 9,
                coincidenceWindow = 3,
                minImpactPerc = 0.02f,
                minWhooshPerc = 0.02f,
                outImpactPercDirect = outImp,
                outWhooshPercDirect = outWho,
                outGatedDirect = outGated
            )
        )
        val batchGated = outGated.getFloat(3 * 4)
        assertTrue("Batch HPSS gated energy must stay finite, got $batchGated", batchGated.isFinite())
        assertTrue("Batch HPSS gated energy expected > 1e19, got $batchGated", batchGated > 1e19f)

        val stateBuf = ByteBuffer.allocateDirect(JumpvexNativeBridge.SUBBAND_STATE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(JumpvexNativeBridge.hpssSubBandStepDirect(stateBuf, 0f, 0f, 9, 3, 0.02f, 0.02f))
        assertTrue(JumpvexNativeBridge.hpssSubBandStepDirect(stateBuf, 0f, 0f, 9, 3, 0.02f, 0.02f))
        assertTrue(JumpvexNativeBridge.hpssSubBandStepDirect(stateBuf, 1e20f, 1e20f, 9, 3, 0.02f, 0.02f))
        val stepGated = stateBuf.getFloat(JumpvexNativeBridge.SUBBAND_STATE_OUT_GATED_OFFSET)
        assertTrue("Step HPSS gated energy must stay finite, got $stepGated", stepGated.isFinite())
        assertTrue("Step HPSS gated energy expected > 1e19, got $stepGated", stepGated > 1e19f)
    }

    @Test
    fun evalOpticalRoi_halfIntegerMedianDelta_roundsHalfAwayFromZeroLikeRust() {
        // 4x4 ROI (even height): row deltas = [2, 2, 3, 20] => medianSignedDelta = 0.5*(2 + 3) = +2.5f.
        // Round-half-away-from-zero (Rust f32::round) gives medianDeltaRound = +3:
        //   residuals = [1, 1, 0, 17], peakRow = 17, secondRow = 1, meanRow = 4.75
        //   top2 = 0.65*17 + 0.35*1 = 11.40 => streak = 11.40 - 4.75*0.38 = 9.595f.
        // Banker's rounding (+2) would yield residuals [0, 0, 1, 18], top2 = 12.05 => streak = 10.245f.
        val w = 4
        val h = 4
        val prev = ByteBuffer.allocateDirect(w * h)
        val curr = ByteBuffer.allocateDirect(w * h)
        val bgMask = ByteBuffer.allocateDirect(w * h)
        val stateDiff = ByteBuffer.allocateDirect(JumpvexNativeBridge.OPTICAL_STATE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        val rowDeltas = intArrayOf(2, 2, 3, 20)
        for (r in 0 until h) {
            for (c in 0 until w) {
                prev.put(r * w + c, 100.toByte())
                curr.put(r * w + c, (100 + rowDeltas[r]).toByte())
                bgMask.put(r * w + c, 0.toByte())
            }
        }

        assertTrue(
            JumpvexNativeBridge.evalOpticalRoiDirect(
                currDirect = curr,
                prevDirect = prev,
                bgMaskDirect = bgMask,
                stateDirect = stateDiff,
                width = w,
                height = h,
                learnStaticMask = false,
                dtMs = 33.333f
            )
        )
        val streakPos = stateDiff.getFloat(JumpvexNativeBridge.OPTICAL_OUT_STREAK_OFFSET)
        assertEquals(9.595f, streakPos, 1e-3f)

        // Symmetric negative case: row deltas = [-20, -3, -2, -2] => medianSignedDelta = -2.5f.
        // Round-half-away-from-zero gives -3 => row 0 residual = |-20 - (-3)| = 17 => same 15.3375f.
        val currNeg = ByteBuffer.allocateDirect(w * h)
        val stateNeg = ByteBuffer.allocateDirect(JumpvexNativeBridge.OPTICAL_STATE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        val negDeltas = intArrayOf(-20, -3, -2, -2)
        for (r in 0 until h) {
            for (c in 0 until w) {
                currNeg.put(r * w + c, (100 + negDeltas[r]).toByte())
            }
        }
        assertTrue(
            JumpvexNativeBridge.evalOpticalRoiDirect(
                currDirect = currNeg,
                prevDirect = prev,
                bgMaskDirect = bgMask,
                stateDirect = stateNeg,
                width = w,
                height = h,
                learnStaticMask = false,
                dtMs = 33.333f
            )
        )
        val streakNeg = stateNeg.getFloat(JumpvexNativeBridge.OPTICAL_OUT_STREAK_OFFSET)
        assertEquals(9.595f, streakNeg, 1e-3f)

        // Verify Radon 3-frame evaluator also uses half-away-from-zero (+2.5f -> +3).
        val stateRadon = ByteBuffer.allocateDirect(JumpvexNativeBridge.OPTICAL_STATE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(
            JumpvexNativeBridge.evalOpticalRoiRadon3FrameDirect(
                currDirect = curr,
                prevDirect = prev,
                prev2Direct = prev,
                bgMaskDirect = bgMask,
                stateDirect = stateRadon,
                width = w,
                height = h,
                learnStaticMask = false,
                use3Frame = false,
                dtMs = 33.333f
            )
        )
        val radonStreak = stateRadon.getFloat(JumpvexNativeBridge.OPTICAL_OUT_STREAK_OFFSET)
        // For w=4, RADON_SLOPE_DIVISOR=8 => all 5 slopes sample the same rows [1, 1, 0, 17]:
        // top2 = 11.40, meanLine = 4.75 => expected = 11.40 - 4.75 * 0.38 = 9.595f (vs 10.245f on bug).
        assertEquals(9.595f, radonStreak, 1e-3f)
    }

    @Test
    fun ropePhaseKalmanStepDirect_clampsExtremeRestoredCovarianceBounds() {
        val stateBuf = ByteBuffer.allocateDirect(JumpvexNativeBridge.KALMAN_STATE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        val tau = (2.0 * PI).toFloat()
        stateBuf.putFloat(0, 1.0f)
        stateBuf.putFloat(4, tau * 2.0f)
        stateBuf.putFloat(8, 1e38f)
        stateBuf.putFloat(12, 1e38f)
        stateBuf.putFloat(16, -1e38f)
        stateBuf.putFloat(20, 1e38f)
        stateBuf.putFloat(28, 1.0f) // initialized = true (float index 7)

        assertTrue(
            JumpvexNativeBridge.ropePhaseKalmanStepDirect(
                stateDirect = stateBuf,
                dtSec = 0.0f,
                hasBottomHit = false,
                measurementNoiseVar = 0.05f,
                initialRpm = 120.0f
            )
        )
        assertEquals(1e6f, stateBuf.getFloat(8), 1e-2f)
        assertEquals(1e6f, stateBuf.getFloat(12), 1e-2f)
        assertEquals(-1e6f, stateBuf.getFloat(16), 1e-2f)
        assertEquals(1e6f, stateBuf.getFloat(20), 1e-2f)
    }

    @Test
    fun filterSeriesDirect_smoothsAndGuardsNanAndInvalidBuffers() {
        val input = directFloatBuf(floatArrayOf(0.50f, 0.52f, Float.NaN, 0.54f))
        val output = ByteBuffer.allocateDirect(16).order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(
            JumpvexNativeBridge.filterSeriesDirect(
                inputDirect = input,
                outputDirect = output,
                count = 4,
                dtSec = 1f / 30f
            )
        )
        assertEquals(0.50f, output.getFloat(0), 1e-5f)
        assertTrue(output.getFloat(4) > 0.50f && output.getFloat(4) < 0.52f)
        assertEquals(output.getFloat(4), output.getFloat(8), 1e-6f)
        assertTrue(output.getFloat(12).isFinite())

        val heapBuf = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
        assertFalse(JumpvexNativeBridge.filterSeriesDirect(heapBuf, output, 4, 1f / 30f))
        assertFalse(JumpvexNativeBridge.filterSeriesDirect(input, output, 8, 1f / 30f))
    }

    @Test
    fun interpolatePeakMs_symmetryAndNanGuard() {
        val center = JumpvexNativeBridge.interpolatePeakMs(0.4f, 0.9f, 0.4f, 1000.0, 33.3333)
        assertEquals(1000.0, center, 1e-4)
        val nanSafe = JumpvexNativeBridge.interpolatePeakMs(Float.NaN, 0.9f, 0.4f, 1000.0, 33.3333)
        assertEquals(1000.0, nanSafe, 1e-6)
    }

    @Test
    fun decodeSimCcInto_decodesPeakAndRejectsFlatSpan() {
        val sx = FloatArray(32) { -5f }
        val sy = FloatArray(32) { -5f }
        sx[6] = 4f
        sy[10] = 4f
        for (i in 16 until 32) {
            sx[i] = 1f
            sy[i] = 1f
        }
        val out = FloatArray(6)
        assertTrue(JumpvexNativeBridge.decodeSimCcInto(sx, sy, 2, 16, 16, 2f, 2, 1f, out))
        assertEquals(3f, out[0], 1e-2f)
        assertEquals(5f, out[1], 1e-2f)
        assertTrue(out[2] > 0.95f)
        assertEquals(0f, out[5], 1e-6f)
    }

    @Test
    fun evalCatmullRom6ChBatch_interpolatesLinearAndCoincidentKnots() {
        val inp = floatArrayOf(
            0f, 0f, 0f, 0f, 0f, 0f,
            10f, 20f, 1f, 0.1f, 0.2f, 0.3f,
            20f, 40f, 2f, 0.2f, 0.4f, 0.6f,
            30f, 60f, 3f, 0.3f, 0.6f, 0.9f
        )
        val out = FloatArray(6)
        assertTrue(JumpvexNativeBridge.evalCatmullRom6ChBatch(inp, 1, 0.5f, out))
        assertEquals(15f, out[0], 1e-3f)
        assertEquals(30f, out[1], 1e-3f)
        assertEquals(1.5f, out[2], 1e-3f)
        assertEquals(0.45f, out[5], 1e-3f)

        val flat = FloatArray(24) { 5f }
        assertTrue(JumpvexNativeBridge.evalCatmullRom6ChBatch(flat, 1, 0.5f, out))
        for (v in out) assertEquals(5f, v, 1e-5f)
    }

    @Test
    fun oneEuroPoseStepInPlace_snapsOnFirstFrameAndSmoothsSubsequent() {
        val rawX = floatArrayOf(0.5f, 0.8f)
        val rawY = floatArrayOf(0.2f, 0.6f)
        val rawZ = floatArrayOf(-0.1f, 0.4f)
        val rawValid = booleanArrayOf(true, true)
        val prevValid = booleanArrayOf(false, true)
        val normX = floatArrayOf(0f, 0.4f)
        val normY = floatArrayOf(0f, 0.4f)
        val normZ = floatArrayOf(0f, 0f)
        val dxEma = floatArrayOf(0f, 0f)
        val dyEma = floatArrayOf(0f, 0f)
        val outValid = booleanArrayOf(false, false)
        assertTrue(
            JumpvexNativeBridge.oneEuroPoseStepInPlace(
                rawX, rawY, rawZ, rawValid, prevValid, 2, 1f / 30f, 1.8f, 14f, 1f, false,
                normX, normY, normZ, dxEma, dyEma, outValid
            )
        )
        assertEquals(0.5f, normX[0], 1e-6f)
        assertEquals(0.2f, normY[0], 1e-6f)
        assertTrue(normX[1] > 0.4f && normX[1] < 0.8f)
        assertEquals(0.14f, normZ[1], 1e-5f)
        assertTrue(outValid[0] && outValid[1])
    }

    @Test
    fun halpe26Wrappers_rejectNullHeapShortAndOverlappingBuffersSafely() {
        val stateBuf = JumpvexNativeBridge.allocatePoseRoiStateDirect()
        val roiOut = JumpvexNativeBridge.allocatePoseRoiOutDirect()
        val heapBuf = ByteBuffer.allocate(64).order(ByteOrder.LITTLE_ENDIAN)
        val shortBuf = ByteBuffer.allocateDirect(8).order(ByteOrder.LITTLE_ENDIAN)

        assertTrue(JumpvexNativeBridge.poseRoiUpdateDirect(null, null, false, 360, 640, roiOut) < 0)
        assertTrue(JumpvexNativeBridge.poseRoiUpdateDirect(heapBuf, null, false, 360, 640, roiOut) < 0)
        assertTrue(JumpvexNativeBridge.poseRoiUpdateDirect(stateBuf, null, false, 0, 640, roiOut) < 0)
        assertTrue(JumpvexNativeBridge.poseRoiUpdateDirect(stateBuf, null, true, 360, 640, roiOut) < 0)
        assertTrue(JumpvexNativeBridge.poseRoiUpdateDirect(stateBuf, null, false, 360, 640, stateBuf) == -5)

        val argb = ByteBuffer.allocateDirect(16 * 16 * 4).order(ByteOrder.LITTLE_ENDIAN)
        val nchw = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_TENSOR_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        assertFalse(JumpvexNativeBridge.poseRoiCropNormalizeArgbDirect(null, 16, 16, 0f, 0f, 16f, 16f, false, nchw))
        assertFalse(JumpvexNativeBridge.poseRoiCropNormalizeArgbDirect(shortBuf, 16, 16, 0f, 0f, 16f, 16f, false, nchw))
        assertFalse(JumpvexNativeBridge.poseRoiCropNormalizeArgbDirect(argb, 16, 16, 0f, 0f, -1f, 16f, false, nchw))

        val xycOut = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        assertFalse(
            JumpvexNativeBridge.decodeSimCcHalpe26UnprojectDirect(
                null, null, 384, 512, 2.0f, 4, 1.0f, 0f, 0f, 192f, 256f, xycOut
            )
        )
        assertFalse(
            JumpvexNativeBridge.decodeSimCcHalpe26UnprojectDirect(
                shortBuf, shortBuf, 384, 512, 2.0f, 4, 1.0f, 0f, 0f, 192f, 256f, xycOut
            )
        )

        val h26State = JumpvexNativeBridge.allocateHalpe26StateDirect()
        val h26In = JumpvexNativeBridge.allocateHalpe26InputDirect()
        val h26Out = JumpvexNativeBridge.allocateHalpe26OutputDirect()
        assertFalse(JumpvexNativeBridge.extractHalpe26StepDirect(null, h26In, h26Out))
        assertFalse(JumpvexNativeBridge.extractHalpe26StepDirect(shortBuf, h26In, h26Out))
        assertFalse(JumpvexNativeBridge.extractHalpe26StepDirect(h26State, h26In, h26State))
    }

    @Test
    fun halpe26HostJvmFallback_endToEndRoiCropSimCcAnd24ChStepStayFinite() {
        val frameW = 360
        val frameH = 640
        val roiState = JumpvexNativeBridge.allocatePoseRoiStateDirect()
        val roiOut = JumpvexNativeBridge.allocatePoseRoiOutDirect()

        // 1. Frame 1 full-frame 3:4 letterbox ROI
        val rc0 = JumpvexNativeBridge.poseRoiUpdateDirect(roiState, null, false, frameW, frameH, roiOut)
        assertEquals(0, rc0)
        val roiX = roiOut.getFloat(0)
        val roiY = roiOut.getFloat(4)
        val roiW = roiOut.getFloat(8)
        val roiH = roiOut.getFloat(12)
        assertTrue(roiW > 0f && roiH > 0f)
        assertEquals(0.75f, roiW / roiH, 1e-3f)

        // 2. ARGB crop + RGB ImageNet normalization (bgrOrder = false)
        val argbBuf = ByteBuffer.allocateDirect(frameW * frameH * 4).order(ByteOrder.LITTLE_ENDIAN)
        val solidColor = (0xFF shl 24) or (200 shl 16) or (120 shl 8) or 50
        for (i in 0 until frameW * frameH) {
            argbBuf.putInt(i * 4, solidColor)
        }
        val nchwBuf = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_TENSOR_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(
            JumpvexNativeBridge.poseRoiCropNormalizeArgbDirect(
                argbBuf, frameW, frameH, roiX, roiY, roiW, roiH, bgrOrder = false, outNchwDirect = nchwBuf
            )
        )
        val centerIdx = 128 * JumpvexNativeBridge.POSE_ROI_INPUT_W + 96
        val rNorm = nchwBuf.getFloat(centerIdx * 4)
        val gNorm = nchwBuf.getFloat((JumpvexNativeBridge.POSE_ROI_PLANE_FLOATS + centerIdx) * 4)
        val bNorm = nchwBuf.getFloat((2 * JumpvexNativeBridge.POSE_ROI_PLANE_FLOATS + centerIdx) * 4)
        assertEquals((200f - 123.675f) / 58.395f, rNorm, 1e-3f)
        assertEquals((120f - 116.28f) / 57.12f, gNorm, 1e-3f)
        assertEquals((50f - 103.53f) / 57.375f, bNorm, 1e-3f)

        // 3. SimCC Halpe26 decode + unproject into upright pixel coordinates
        val binsX = 64
        val binsY = 64
        val simX = ByteBuffer.allocateDirect(JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS * binsX * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
        val simY = ByteBuffer.allocateDirect(JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS * binsY * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
        for (k in 0 until JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS) {
            for (b in 0 until binsX) {
                simX.putFloat((k * binsX + b) * 4, if (b == 32) 6.0f else -4.0f)
                simY.putFloat((k * binsY + b) * 4, if (b == 32) 6.0f else -4.0f)
            }
        }
        val xycOut = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(
            JumpvexNativeBridge.decodeSimCcHalpe26UnprojectDirect(
                simccXDirect = simX,
                simccYDirect = simY,
                numBinsX = binsX,
                numBinsY = binsY,
                splitRatio = 2.0f,
                windowRadius = 4,
                temperature = 1.0f,
                roiX = 0f,
                roiY = 0f,
                roiW = 192f,
                roiH = 256f,
                outXycDirect = xycOut
            )
        )
        assertEquals(16.0f, xycOut.getFloat(0), 0.1f)
        assertEquals(16.0f, xycOut.getFloat(4), 0.1f)
        assertTrue(xycOut.getFloat(8) > 0.9f)

        // 4. PoseRoi lock update from decoded keypoints
        val rcTrack = JumpvexNativeBridge.poseRoiUpdateDirect(roiState, xycOut, true, frameW, frameH, roiOut)
        assertEquals(1, rcTrack)

        // 5. Halpe26 24-ch JVF8 step with enableCh12WristOrbit = false (ch[12] == 0.0f)
        val h26State = JumpvexNativeBridge.allocateHalpe26StateDirect()
        val h26In = JumpvexNativeBridge.allocateHalpe26InputDirect()
        val h26Out = JumpvexNativeBridge.allocateHalpe26OutputDirect()
        h26In.putLong(JumpvexNativeBridge.HALPE26_IN_TIMESTAMP_NS_OFFSET, 33_333_333L)
        h26In.putInt(JumpvexNativeBridge.HALPE26_IN_IMAGE_WIDTH_OFFSET, frameW)
        h26In.putInt(JumpvexNativeBridge.HALPE26_IN_IMAGE_HEIGHT_OFFSET, frameH)
        h26In.putInt(JumpvexNativeBridge.HALPE26_IN_FLAGS_OFFSET, 0)
        h26In.putFloat(JumpvexNativeBridge.HALPE26_IN_AUDIO_WHIP_OFFSET, 0.5f)
        h26In.putFloat(JumpvexNativeBridge.HALPE26_IN_AUDIO_MAD_Z_OFFSET, 1.25f)
        h26In.putFloat(JumpvexNativeBridge.HALPE26_IN_OPTICAL_ENERGY_OFFSET, 0f)
        h26In.putInt(JumpvexNativeBridge.HALPE26_IN_PRESENT_MASK_OFFSET, (1 shl 26) - 1)
        for (k in 0 until JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS) {
            val base = JumpvexNativeBridge.HALPE26_IN_KEYPOINTS_OFFSET + k * 12
            val px = if (k % 2 == 1) 140f else 220f
            val py = when (k) {
                JumpvexNativeBridge.HALPE26_LEFT_SHOULDER, JumpvexNativeBridge.HALPE26_RIGHT_SHOULDER -> 180f
                JumpvexNativeBridge.HALPE26_LEFT_HIP, JumpvexNativeBridge.HALPE26_RIGHT_HIP -> 320f
                JumpvexNativeBridge.HALPE26_LEFT_KNEE, JumpvexNativeBridge.HALPE26_RIGHT_KNEE -> 440f
                JumpvexNativeBridge.HALPE26_LEFT_ANKLE, JumpvexNativeBridge.HALPE26_RIGHT_ANKLE -> 560f
                JumpvexNativeBridge.HALPE26_LEFT_HEEL, JumpvexNativeBridge.HALPE26_RIGHT_HEEL -> 575f
                JumpvexNativeBridge.HALPE26_LEFT_BIG_TOE, JumpvexNativeBridge.HALPE26_RIGHT_BIG_TOE,
                JumpvexNativeBridge.HALPE26_LEFT_SMALL_TOE, JumpvexNativeBridge.HALPE26_RIGHT_SMALL_TOE -> 585f
                else -> 260f
            }
            h26In.putFloat(base, px)
            h26In.putFloat(base + 4, py)
            h26In.putFloat(base + 8, 0.92f)
        }
        assertTrue(JumpvexNativeBridge.extractHalpe26StepDirect(h26State, h26In, h26Out))
        for (c in 0 until JumpvexNativeBridge.JVF8_NUM_CHANNELS) {
            val v = h26Out.getFloat(c * 4)
            assertTrue("Channel $c must be finite, got $v", v.isFinite())
        }
        assertEquals(0.0f, h26Out.getFloat(12 * 4), 1e-6f)
        assertEquals(140.0f, h26Out.getFloat(JumpvexNativeBridge.HALPE26_OUT_TORSO_SCALE_OFFSET), 1e-2f)
        assertEquals(0.92f, h26Out.getFloat(JumpvexNativeBridge.HALPE26_OUT_MEAN_DISTAL_CONF_OFFSET), 1e-3f)
    }

    @Test
    fun decodeSimCcHalpe26UnprojectDirectOccludedKeypointMatchesRustSigmoid() {
        val binsX = 64
        val binsY = 64
        val simX = ByteBuffer.allocateDirect(JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS * binsX * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
        val simY = ByteBuffer.allocateDirect(JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS * binsY * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
        for (k in 0 until JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS) {
            for (b in 0 until binsX) {
                // Occluded keypoint: max = -4.0f, min = -8.0f -> span = 4.0f, sigmoid(-4.0) ~= 0.017986f
                simX.putFloat((k * binsX + b) * 4, if (b == 16) -4.0f else -8.0f)
                simY.putFloat((k * binsY + b) * 4, if (b == 16) -4.0f else -8.0f)
            }
        }
        val xycOut = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(
            JumpvexNativeBridge.decodeSimCcHalpe26UnprojectDirect(
                simccXDirect = simX,
                simccYDirect = simY,
                numBinsX = binsX,
                numBinsY = binsY,
                splitRatio = 2.0f,
                windowRadius = 4,
                temperature = 1.0f,
                roiX = 0f,
                roiY = 0f,
                roiW = 192f,
                roiH = 256f,
                outXycDirect = xycOut
            )
        )
        val occludedConf = xycOut.getFloat(8)
        assertEquals(
            "Occluded SimCC keypoint (max=-4, min=-8) must match Rust sigmoid(-4) ~= 0.018f",
            0.017986f,
            occludedConf,
            0.002f
        )
        assertTrue("Occluded confidence must be < 0.05f, got $occludedConf", occludedConf < 0.05f)
    }

    @Test
    fun evaluateMiniVarGateShield101SentinelDisablesShieldAtFullConfidence() {
        val res = JumpvexNativeBridge.evaluateMiniVarGate(
            poseProb = 0.85f,
            handleProb = 1.0f,
            eyeScaleConfidence = 1.0f,
            whipProb = null,
            audioConfidence = 0f,
            globalGateProb = 0.40f,
            miniVarEnabled = true,
            ropelessVetoThreshold = 0.15f,
            minEyeScaleConfidence = 0.35f,
            maxEarsForVeto = 0.35f,
            strongEyesOverrideThreshold = 0.10f,
            strongEyesOverrideMinScale = 0.40f,
            studioGlobalGateThreshold = 0.50f,
            strongEyesPositiveShield = 1.01f,
            strongEyesPositiveShieldMinScale = 0.50f,
            strongEyesPositiveShieldMinGate = 0.30f
        )
        assertFalse("1.01f sentinel must disable strongEyesPositiveShield", res.strongEyesPositiveShield)
        assertTrue("Global gate veto must remain active when shield is disabled via 1.01f", res.ropelessVeto)
    }

    @Test
    fun poseRoiCropNormalizeNv21AndYuvDirectMatchArgbReferenceAcrossAllRotations() {
        val rawW = 48
        val rawH = 36
        val ySize = rawW * rawH
        val nv21Buf = ByteBuffer.allocateDirect(ySize + ySize / 2).order(ByteOrder.LITTLE_ENDIAN)
        val yRowStride = rawW + 4
        val uvW = rawW / 2
        val uvH = rawH / 2
        val uRowStride = uvW + 2
        val vRowStride = uvW + 2
        val yBuf = ByteBuffer.allocateDirect(rawH * yRowStride).order(ByteOrder.LITTLE_ENDIAN)
        val uBuf = ByteBuffer.allocateDirect(uvH * uRowStride).order(ByteOrder.LITTLE_ENDIAN)
        val vBuf = ByteBuffer.allocateDirect(uvH * vRowStride).order(ByteOrder.LITTLE_ENDIAN)

        for (r in 0 until rawH) {
            for (c in 0 until rawW) {
                val yv = (24 + (r * 5 + c * 3) % 190).toByte()
                nv21Buf.put(r * rawW + c, yv)
                yBuf.put(r * yRowStride + c, yv)
            }
        }
        for (r in 0 until uvH) {
            for (c in 0 until uvW) {
                val uv = (70 + (r * 7 + c * 5) % 110).toByte()
                val vv = (65 + (r * 9 + c * 3) % 110).toByte()
                val nvOff = ySize + r * rawW + c * 2
                nv21Buf.put(nvOff, vv)
                nv21Buf.put(nvOff + 1, uv)
                uBuf.put(r * uRowStride + c, uv)
                vBuf.put(r * vRowStride + c, vv)
            }
        }

        val outArgb = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_TENSOR_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        val outNv21 = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_TENSOR_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        val outYuv = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_TENSOR_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)

        for (rot in intArrayOf(0, 90, 180, 270)) {
            val swap = rot == 90 || rot == 270
            val effW = if (swap) rawH else rawW
            val effH = if (swap) rawW else rawH
            val argbBuf = ByteBuffer.allocateDirect(effW * effH * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (row in 0 until effH) {
                for (col in 0 until effW) {
                    val srcRow = when (rot) {
                        90 -> effW - 1 - col
                        180 -> effH - 1 - row
                        270 -> col
                        else -> row
                    }
                    val srcCol = when (rot) {
                        90 -> row
                        180 -> effW - 1 - col
                        270 -> effH - 1 - row
                        else -> col
                    }
                    val yVal = nv21Buf.get(srcRow * rawW + srcCol).toInt() and 0xFF
                    val uvOff = ySize + (srcRow ushr 1) * rawW + (srcCol and 1.inv())
                    val vVal = nv21Buf.get(uvOff).toInt() and 0xFF
                    val uVal = nv21Buf.get(uvOff + 1).toInt() and 0xFF
                    val c = (yVal - 16).coerceAtLeast(0)
                    val d = uVal - 128
                    val e = vVal - 128
                    val r = ((298 * c + 409 * e + 128) shr 8).coerceIn(0, 255)
                    val g = ((298 * c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
                    val b = ((298 * c + 516 * d + 128) shr 8).coerceIn(0, 255)
                    argbBuf.putInt((row * effW + col) * 4, (0xFF shl 24) or (r shl 16) or (g shl 8) or b)
                }
            }
            val roiX = -3f
            val roiY = 2f
            val roiW = effW * 0.9f
            val roiH = effH * 0.9f

            assertTrue(
                JumpvexNativeBridge.poseRoiCropNormalizeArgbDirect(
                    argbDirect = argbBuf,
                    frameW = effW,
                    frameH = effH,
                    roiX = roiX,
                    roiY = roiY,
                    roiW = roiW,
                    roiH = roiH,
                    bgrOrder = false,
                    outNchwDirect = outArgb
                )
            )
            assertTrue(
                JumpvexNativeBridge.poseRoiCropNormalizeNv21Direct(
                    nv21Direct = nv21Buf,
                    rawW = rawW,
                    rawH = rawH,
                    rotationDegrees = rot,
                    roiX = roiX,
                    roiY = roiY,
                    roiW = roiW,
                    roiH = roiH,
                    bgrOrder = false,
                    outNchwDirect = outNv21
                )
            )
            assertTrue(
                JumpvexNativeBridge.poseRoiCropNormalizeYuvDirect(
                    yDirect = yBuf,
                    uDirect = uBuf,
                    vDirect = vBuf,
                    yRowStride = yRowStride,
                    yPixelStride = 1,
                    uRowStride = uRowStride,
                    uPixelStride = 1,
                    vRowStride = vRowStride,
                    vPixelStride = 1,
                    rawW = rawW,
                    rawH = rawH,
                    rotationDegrees = rot,
                    roiX = roiX,
                    roiY = roiY,
                    roiW = roiW,
                    roiH = roiH,
                    bgrOrder = false,
                    outNchwDirect = outYuv
                )
            )

            for (i in 0 until JumpvexNativeBridge.POSE_ROI_TENSOR_FLOATS step 17) {
                val ref = outArgb.getFloat(i * 4)
                val nv = outNv21.getFloat(i * 4)
                val yv = outYuv.getFloat(i * 4)
                assertTrue("Non-finite NV21 at rot=$rot i=$i", nv.isFinite())
                assertTrue("Non-finite YUV at rot=$rot i=$i", yv.isFinite())
                assertEquals("NV21 parity mismatch at rot=$rot i=$i", ref, nv, 1e-5f)
                assertEquals("YUV parity mismatch at rot=$rot i=$i", ref, yv, 1e-5f)
            }
        }
    }
}
