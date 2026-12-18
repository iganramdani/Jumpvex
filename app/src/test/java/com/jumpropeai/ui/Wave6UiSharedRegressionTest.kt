package com.jumpropeai.ui

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.PoseRenderSmoother
import com.jumpropeai.ui.shared.RopeArcProjection
import com.jumpropeai.ui.shared.RopePhaseKalmanSolver
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import com.jumpropeai.ui.shared.SkeletonStyleRenderer
import com.jumpropeai.ui.shared.findNearestPoseFrame
import com.jumpropeai.ui.shared.resolveBracketingPoseFrames
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI

class Wave6UiSharedRegressionTest {

    @Test
    fun `W6-01 computeTopRightCornerPipRect handles small canvases without crashing and rejects NaN`() {
        val rect = FloatArray(SkeletonCoordinateMapper.PIP_RECT_ARRAY_SIZE)

        // Previously threw IllegalArgumentException for all canvasWidth < 320f
        for ((w, h) in listOf(300f to 400f, 200f to 300f, 36f to 28f, 20f to 20f)) {
            val ok = SkeletonCoordinateMapper.computeTopRightCornerPipRect(
                canvasWidth = w,
                canvasHeight = h,
                marginRight = 12f,
                marginTop = 12f,
                outRect = rect
            )
            assertTrue("Expected valid PiP rect for ${w}x${h}", ok)
            assertTrue(rect[SkeletonCoordinateMapper.PIP_LEFT].isFinite())
            assertTrue(rect[SkeletonCoordinateMapper.PIP_TOP].isFinite())
            assertTrue(rect[SkeletonCoordinateMapper.PIP_RIGHT].isFinite())
            assertTrue(rect[SkeletonCoordinateMapper.PIP_BOTTOM].isFinite())
            assertTrue(rect[SkeletonCoordinateMapper.PIP_RIGHT] > rect[SkeletonCoordinateMapper.PIP_LEFT])
            assertTrue(rect[SkeletonCoordinateMapper.PIP_BOTTOM] > rect[SkeletonCoordinateMapper.PIP_TOP])
        }

        // Non-finite inputs must return false cleanly
        assertFalse(
            SkeletonCoordinateMapper.computeTopRightCornerPipRect(
                Float.NaN, 1920f, 48f, 144f, rect
            )
        )
        assertFalse(
            SkeletonCoordinateMapper.computeTopRightCornerPipRect(
                1080f, 1920f, Float.NaN, 144f, rect
            )
        )

        val transform = FloatArray(SkeletonCoordinateMapper.TRANSFORM_ARRAY_SIZE)
        assertFalse(
            SkeletonCoordinateMapper.computeTransform(
                720, 1280, Float.NaN, 0f, 1000f, 1000f, true, transform
            )
        )
        assertFalse(
            SkeletonCoordinateMapper.computeTransform(
                720, 1280, 0f, 0f, Float.NaN, 1000f, true, transform
            )
        )
        assertTrue(transform[SkeletonCoordinateMapper.IDX_OFFSET_X].isFinite())
    }

    @Test
    fun `W6-02 kalman solver rejects NaN gain poisoning and enforces strict half open wrapToTwoPi`() {
        val solver = RopePhaseKalmanSolver()
        // Cold start with NaN gain previously poisoned p11 = NaN permanently
        solver.updateFromSpm(120f, gain = Float.NaN)
        solver.predict(1f / 30f)
        solver.updateFromSpm(180f, gain = 0.5f)
        solver.updateFromJumpPeak(phaseGain = Float.NaN)

        assertTrue("thetaRad must stay finite", solver.thetaRad.isFinite())
        assertTrue("omegaRadPerSec must stay finite", solver.omegaRadPerSec.isFinite())
        assertTrue(
            "omega must track second SPM update instead of being locked by NaN p11",
            solver.omegaRadPerSec > 13.0f
        )

        val twoPi = (2.0 * PI).toFloat()
        val wrappedTinyNeg = RopePhaseKalmanSolver.wrapToTwoPi(-1e-8f)
        assertTrue("wrapToTwoPi(-1e-8f) must be strictly < TWO_PI, got $wrappedTinyNeg", wrappedTinyNeg < twoPi)
        assertTrue("wrapToTwoPi(-1e-8f) must be >= 0f, got $wrappedTinyNeg", wrappedTinyNeg >= 0f)
        assertEquals(0f, RopePhaseKalmanSolver.wrapToTwoPi(-0.0f), 0f)
    }

    @Test
    fun `W6-03 timestamp lookup and bracket resolver resist Long MIN_VALUE overflow`() {
        val f0 = PoseFrame(
            landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(500f, 800f, 0.95f)),
            timestampMs = 0L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = false
        )
        val frames = listOf(f0)

        // abs(0L - Long.MIN_VALUE) overflows to Long.MIN_VALUE (< 120L) without overflow-safe diff
        assertNull(findNearestPoseFrame(frames, Long.MIN_VALUE, maxDeltaMs = 120L))

        val out = IntArray(2)
        val alpha = resolveBracketingPoseFrames(frames, Long.MIN_VALUE, out)
        assertEquals(0f, alpha, 1e-6f)
        assertEquals(-1, out[0])
        assertEquals(-1, out[1])
    }

    @Test
    fun `W6-04 lerpArgb clamps NaN factor safely to c1 instead of transparent black`() {
        val c1 = 0xFF20E0C8.toInt()
        val c2 = 0xFFF8FAFC.toInt()
        assertEquals(c1, SkeletonStyleRenderer.lerpArgb(c1, c2, Float.NaN))
    }

    @Test
    fun `W6-05 pose render smoother handles mirror mismatch NaN alpha and normZ recovery`() {
        val idx = BodyLandmark.LEFT_WRIST.ordinal
        val fA = PoseFrame(
            landmarks = mapOf(BodyLandmark.LEFT_WRIST to LandmarkPoint(200f, 500f, 0.95f, torsoNormalizedZ = -0.1f)),
            timestampMs = 100L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = true
        )
        val fB = PoseFrame(
            landmarks = mapOf(BodyLandmark.LEFT_WRIST to LandmarkPoint(200f, 500f, 0.95f, torsoNormalizedZ = -0.2f)),
            timestampMs = 160L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = false
        )

        // Mirror mismatch under live front camera must snap to closer frame instead of blending across mirror spaces
        val mirrorSmoother = PoseRenderSmoother(alpha = 1.0f)
        mirrorSmoother.updateInterpolated(fA, fB, timestampMs = 120L, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = true)
        assertEquals(0.80f, mirrorSmoother.normX[idx], 1e-4f)
        mirrorSmoother.updateInterpolated(fA, fB, timestampMs = 150L, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = true)
        assertEquals(0.20f, mirrorSmoother.normX[idx], 1e-4f)

        // NaN alpha and NaN One-Euro params must never poison coordinates
        val nanEma = PoseRenderSmoother(alpha = Float.NaN, useOneEuro = false)
        nanEma.update(fA, 0.5f, isAirborne = false, isLiveFrontCamera = false)
        nanEma.update(fB, 0.5f, isAirborne = false, isLiveFrontCamera = false)
        assertTrue(nanEma.normX[idx].isFinite())
        assertTrue(nanEma.normY[idx].isFinite())
        assertTrue(nanEma.normZ[idx].isFinite())

        val nanOneEuro = PoseRenderSmoother(
            useOneEuro = true,
            oneEuroMinCutoff = Float.NaN,
            oneEuroBeta = Float.NaN,
            oneEuroDCutoff = Float.NaN
        )
        nanOneEuro.update(fA, 0.5f, isAirborne = false, isLiveFrontCamera = false)
        nanOneEuro.update(fB, 0.5f, isAirborne = false, isLiveFrontCamera = false)
        assertTrue(nanOneEuro.normX[idx].isFinite())
        assertTrue(nanOneEuro.normY[idx].isFinite())
        assertTrue(nanOneEuro.normZ[idx].isFinite())

        // Corrupted normZ must recover cleanly on next frame
        nanEma.normZ[idx] = Float.NaN
        val fC = fB.copy(timestampMs = 193L)
        nanEma.update(fC, 0.5f, isAirborne = false, isLiveFrontCamera = false)
        assertTrue("normZ must recover from NaN", nanEma.normZ[idx].isFinite())
        assertEquals(-0.2f, nanEma.normZ[idx], 1e-4f)
    }

    @Test
    fun `W6-06 sortSegmentsByDepthDescending preserves order when NaN depth is present`() {
        val depths = floatArrayOf(0.1f, Float.NaN, 0.9f, -0.5f)
        val order = IntArray(4)
        SkeletonStyleRenderer.sortSegmentsByDepthDescending(depths, order, count = 4)

        assertEquals(2, order[0]) // 0.9f (farthest)
        assertEquals(0, order[1]) // 0.1f
        assertEquals(3, order[2]) // -0.5f (closest)
        assertEquals(1, order[3]) // NaN pushed to end
    }

    @Test
    fun `W6-08 computeRopeCatenary3D sanitizes non finite wrist inputs`() {
        val n = SkeletonStyleRenderer.ROPE_ARC_SEGMENTS
        val outX = FloatArray(n + 1) { 99f }
        val outY = FloatArray(n + 1) { 99f }
        val outZ = FloatArray(n + 1) { 99f }

        SkeletonStyleRenderer.computeRopeCatenary3D(
            leftWristX = Float.NaN,
            leftWristY = 0.5f,
            rightWristX = 0.7f,
            rightWristY = 0.5f,
            thetaRad = 1.0f,
            ropeLengthNorm = 0.45f,
            projection = RopeArcProjection.FRONT,
            outX = outX,
            outY = outY,
            outZ = outZ
        )
        for (i in 0..n) {
            assertEquals(0f, outX[i], 0f)
            assertEquals(0f, outY[i], 0f)
            assertEquals(0f, outZ[i], 0f)
        }
    }
}
