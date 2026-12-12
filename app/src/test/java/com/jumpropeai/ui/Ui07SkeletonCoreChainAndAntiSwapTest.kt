package com.jumpropeai.ui

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.KinematicContinuityGuard
import com.jumpropeai.ui.shared.PoseRenderSmoother
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Ui07SkeletonCoreChainAndAntiSwapTest {

    @Test
    fun `core chain contains exactly 14 kinetic landmarks and excludes face`() {
        assertEquals(14, SkeletonCoordinateMapper.CORE_CHAIN_INDICES.size)
        assertFalse("NOSE must be excluded from core chain", SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.NOSE.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.LEFT_SHOULDER.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.RIGHT_SHOULDER.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.LEFT_WRIST.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.RIGHT_WRIST.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.LEFT_ANKLE.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.RIGHT_ANKLE.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.LEFT_FOOT_INDEX.ordinal])
        assertTrue(SkeletonCoordinateMapper.IS_CORE_CHAIN[BodyLandmark.RIGHT_FOOT_INDEX.ordinal])
    }

    @Test
    fun `color coding and hologram bot 50 percent opacity constants match spec`() {
        assertEquals(0xFF2EE59D.toInt(), SkeletonCoordinateMapper.LEFT_LIMB_COLOR)
        assertEquals(0xFF38BDF8.toInt(), SkeletonCoordinateMapper.RIGHT_LIMB_COLOR)
        assertEquals(0.50f, SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY, 1e-6f)
        assertEquals(128, SkeletonCoordinateMapper.HOLOGRAM_AVATAR_ALPHA)
    }

    @Test
    fun `mirroring lock applies 1f minus x strictly for live front camera only`() {
        // Live front camera + mirrored frame -> 1f - x
        assertTrue(SkeletonCoordinateMapper.shouldMirrorX(isLiveFrontCamera = true, frameIsMirrored = true))
        assertEquals(0.75f, SkeletonCoordinateMapper.mapNormalizedX(0.25f, isLiveFrontCamera = true, frameIsMirrored = true), 1e-6f)

        // Live rear camera (frameIsMirrored = false) -> no mirror
        assertFalse(SkeletonCoordinateMapper.shouldMirrorX(isLiveFrontCamera = true, frameIsMirrored = false))
        assertEquals(0.25f, SkeletonCoordinateMapper.mapNormalizedX(0.25f, isLiveFrontCamera = true, frameIsMirrored = false), 1e-6f)

        // Video Studio / recorded playback (isLiveFrontCamera = false) -> NEVER mirrors even if frameIsMirrored = true
        assertFalse(SkeletonCoordinateMapper.shouldMirrorX(isLiveFrontCamera = false, frameIsMirrored = true))
        assertEquals(0.25f, SkeletonCoordinateMapper.mapNormalizedX(0.25f, isLiveFrontCamera = false, frameIsMirrored = true), 1e-6f)
        assertEquals(0.25f, SkeletonCoordinateMapper.mapNormalizedX(0.25f, isLiveFrontCamera = false, frameIsMirrored = false), 1e-6f)
    }

    @Test
    fun `content scale fit transform computes accurate pillarbox and letterbox offsets`() {
        val out = FloatArray(SkeletonCoordinateMapper.TRANSFORM_ARRAY_SIZE)

        // Portrait 720x1280 video inside 1000x1000 square container -> pillarboxed horizontally
        assertTrue(
            SkeletonCoordinateMapper.computeTransform(
                imageWidth = 720,
                imageHeight = 1280,
                destLeft = 0f,
                destTop = 0f,
                destWidth = 1000f,
                destHeight = 1000f,
                fitCenter = true,
                outTransform = out
            )
        )
        val expectedScale = 1000f / 1280f
        assertEquals(expectedScale, out[SkeletonCoordinateMapper.IDX_SCALE], 1e-5f)
        assertEquals(720f * expectedScale, out[SkeletonCoordinateMapper.IDX_SCALED_WIDTH], 1e-3f)
        assertEquals(1000f, out[SkeletonCoordinateMapper.IDX_SCALED_HEIGHT], 1e-3f)
        assertEquals((1000f - 720f * expectedScale) * 0.5f, out[SkeletonCoordinateMapper.IDX_OFFSET_X], 1e-3f)
        assertEquals(0f, out[SkeletonCoordinateMapper.IDX_OFFSET_Y], 1e-3f)

        // Landscape 1280x720 video inside 1000x1000 container -> letterboxed vertically
        assertTrue(
            SkeletonCoordinateMapper.computeTransform(
                imageWidth = 1280,
                imageHeight = 720,
                destLeft = 10f,
                destTop = 20f,
                destWidth = 1000f,
                destHeight = 1000f,
                fitCenter = true,
                outTransform = out
            )
        )
        val expectedScale2 = 1000f / 1280f
        assertEquals(10f, out[SkeletonCoordinateMapper.IDX_OFFSET_X], 1e-3f)
        assertEquals(20f + (1000f - 720f * expectedScale2) * 0.5f, out[SkeletonCoordinateMapper.IDX_OFFSET_Y], 1e-3f)

        // Invalid dimensions return false safely
        assertFalse(
            SkeletonCoordinateMapper.computeTransform(0, 1280, 0f, 0f, 1000f, 1000f, true, out)
        )
    }

    @Test
    fun `kinematic continuity guard prevents sudden left right limb swap`() {
        val guard = KinematicContinuityGuard()
        val count = BodyLandmark.entries.size
        val rawX = FloatArray(count)
        val rawY = FloatArray(count)
        val valid = BooleanArray(count)

        val lw = BodyLandmark.LEFT_WRIST.ordinal
        val rw = BodyLandmark.RIGHT_WRIST.ordinal
        val la = BodyLandmark.LEFT_ANKLE.ordinal
        val ra = BodyLandmark.RIGHT_ANKLE.ordinal

        // Frame 1: Establish baseline (Left at x=0.30, Right at x=0.70)
        rawX[lw] = 0.30f; rawY[lw] = 0.50f; valid[lw] = true
        rawX[rw] = 0.70f; rawY[rw] = 0.50f; valid[rw] = true
        rawX[la] = 0.35f; rawY[la] = 0.85f; valid[la] = true
        rawX[ra] = 0.65f; rawY[ra] = 0.85f; valid[ra] = true
        assertEquals(0, guard.filterInPlace(rawX, rawY, valid))

        // Frame 2: Sudden detector swap (Left and Right wrists & ankles swapped!)
        rawX[lw] = 0.71f; rawY[lw] = 0.51f; valid[lw] = true
        rawX[rw] = 0.29f; rawY[rw] = 0.49f; valid[rw] = true
        rawX[la] = 0.66f; rawY[la] = 0.85f; valid[la] = true
        rawX[ra] = 0.34f; rawY[ra] = 0.85f; valid[ra] = true
        val corrected = guard.filterInPlace(rawX, rawY, valid)

        assertEquals(2, corrected)
        assertEquals(2, guard.swapCorrectionCount)
        // Restored back to continuous left/right tracks
        assertEquals(0.29f, rawX[lw], 1e-5f)
        assertEquals(0.71f, rawX[rw], 1e-5f)
        assertEquals(0.34f, rawX[la], 1e-5f)
        assertEquals(0.66f, rawX[ra], 1e-5f)
    }

    @Test
    fun `pose render smoother integrates anti swap guard and live front camera mirror lock`() {
        val smoother = PoseRenderSmoother(alpha = 1.0f) // alpha=1.0 for exact assertion

        val f1 = PoseFrame(
            landmarks = mapOf(
                BodyLandmark.LEFT_WRIST to LandmarkPoint(x = 300f, y = 500f, confidence = 0.95f),
                BodyLandmark.RIGHT_WRIST to LandmarkPoint(x = 700f, y = 500f, confidence = 0.95f)
            ),
            timestampMs = 100L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = true
        )
        // Studio mode (isLiveFrontCamera = false): should NOT mirror despite frame.isMirrored = true
        smoother.update(f1, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = false)
        assertEquals(0.30f, smoother.normX[BodyLandmark.LEFT_WRIST.ordinal], 1e-5f)
        assertEquals(0.70f, smoother.normX[BodyLandmark.RIGHT_WRIST.ordinal], 1e-5f)

        // Frame 2: Swapped wrists in detector output -> continuity guard restores tracks
        val f2 = PoseFrame(
            landmarks = mapOf(
                BodyLandmark.LEFT_WRIST to LandmarkPoint(x = 705f, y = 500f, confidence = 0.95f),
                BodyLandmark.RIGHT_WRIST to LandmarkPoint(x = 295f, y = 500f, confidence = 0.95f)
            ),
            timestampMs = 133L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = true
        )
        smoother.update(f2, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = false)
        assertEquals(1, smoother.swapCorrectionCount)
        assertEquals(0.295f, smoother.normX[BodyLandmark.LEFT_WRIST.ordinal], 1e-5f)
        assertEquals(0.705f, smoother.normX[BodyLandmark.RIGHT_WRIST.ordinal], 1e-5f)
    }

    @Test
    fun `continuity guard protects heel pair swaps and rejects non finite coordinates`() {
        val guard = KinematicContinuityGuard()
        val count = BodyLandmark.entries.size
        val rawX = FloatArray(count)
        val rawY = FloatArray(count)
        val valid = BooleanArray(count)

        val lh = BodyLandmark.LEFT_HEEL.ordinal
        val rh = BodyLandmark.RIGHT_HEEL.ordinal
        val lw = BodyLandmark.LEFT_WRIST.ordinal

        rawX[lh] = 0.32f; rawY[lh] = 0.90f; valid[lh] = true
        rawX[rh] = 0.68f; rawY[rh] = 0.90f; valid[rh] = true
        rawX[lw] = Float.NaN; rawY[lw] = 0.50f; valid[lw] = true
        assertEquals(0, guard.filterInPlace(rawX, rawY, valid))
        assertFalse("NaN landmark must be invalidated by continuity guard", valid[lw])

        // Frame 2: Swapped heels
        rawX[lh] = 0.67f; rawY[lh] = 0.90f; valid[lh] = true
        rawX[rh] = 0.33f; rawY[rh] = 0.90f; valid[rh] = true
        assertEquals(1, guard.filterInPlace(rawX, rawY, valid))
        assertEquals(0.33f, rawX[lh], 1e-5f)
        assertEquals(0.67f, rawX[rh], 1e-5f)
    }

    @Test
    fun `pose render smoother ignores NaN landmarks and adapts EMA to frame delta`() {
        val smoother15Fps = PoseRenderSmoother(alpha = 0.58f)
        val smoother60Fps = PoseRenderSmoother(alpha = 0.58f)
        val idx = BodyLandmark.LEFT_ANKLE.ordinal

        val fStart = PoseFrame(
            landmarks = mapOf(
                BodyLandmark.LEFT_ANKLE to LandmarkPoint(x = 200f, y = 800f, confidence = 0.95f),
                BodyLandmark.RIGHT_ANKLE to LandmarkPoint(x = Float.NaN, y = 800f, confidence = 0.95f)
            ),
            timestampMs = 100L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = false
        )
        smoother15Fps.update(fStart, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = false)
        smoother60Fps.update(fStart, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = false)
        assertFalse("NaN coordinate must be rejected", smoother15Fps.valid[BodyLandmark.RIGHT_ANKLE.ordinal])

        val fStep15 = fStart.copy(
            landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(x = 400f, y = 800f, confidence = 0.95f)),
            timestampMs = 166L // ~15 FPS
        )
        val fStep60 = fStart.copy(
            landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(x = 400f, y = 800f, confidence = 0.95f)),
            timestampMs = 117L // ~60 FPS
        )
        smoother15Fps.update(fStep15, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = false)
        smoother60Fps.update(fStep60, minConfidence = 0.5f, isAirborne = false, isLiveFrontCamera = false)

        assertTrue(
            "15 FPS step must converge faster per frame than 60 FPS step",
            smoother15Fps.normX[idx] > smoother60Fps.normX[idx] + 0.05f
        )
    }
}
