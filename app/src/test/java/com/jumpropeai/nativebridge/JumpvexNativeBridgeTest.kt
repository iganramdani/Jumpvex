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
}
