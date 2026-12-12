package com.jumpropeai.ui

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.KinematicContinuityGuard
import com.jumpropeai.ui.shared.PoseRenderSmoother
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import com.jumpropeai.ui.shared.SkeletonStyleRenderer
import com.jumpropeai.ui.shared.resolveBracketingPoseFrames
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

    @Test
    fun `ui14 chain consistent anti swap resolves crossed forearms and feet with valid parents`() {
        val guard = KinematicContinuityGuard()
        val count = BodyLandmark.entries.size
        val rawX = FloatArray(count)
        val rawY = FloatArray(count)
        val valid = BooleanArray(count)

        val le = BodyLandmark.LEFT_ELBOW.ordinal
        val re = BodyLandmark.RIGHT_ELBOW.ordinal
        val lw = BodyLandmark.LEFT_WRIST.ordinal
        val rw = BodyLandmark.RIGHT_WRIST.ordinal
        val la = BodyLandmark.LEFT_ANKLE.ordinal
        val ra = BodyLandmark.RIGHT_ANKLE.ordinal
        val lf = BodyLandmark.LEFT_FOOT_INDEX.ordinal
        val rf = BodyLandmark.RIGHT_FOOT_INDEX.ordinal

        // Frame 1: Calibrate normal anatomical chain
        rawX[le] = 0.30f; rawY[le] = 0.45f; valid[le] = true
        rawX[re] = 0.70f; rawY[re] = 0.45f; valid[re] = true
        rawX[lw] = 0.28f; rawY[lw] = 0.56f; valid[lw] = true
        rawX[rw] = 0.72f; rawY[rw] = 0.56f; valid[rw] = true
        rawX[la] = 0.38f; rawY[la] = 0.85f; valid[la] = true
        rawX[ra] = 0.62f; rawY[ra] = 0.85f; valid[ra] = true
        rawX[lf] = 0.36f; rawY[lf] = 0.90f; valid[lf] = true
        rawX[rf] = 0.64f; rawY[rf] = 0.90f; valid[rf] = true
        assertEquals(0, guard.filterInPlace(rawX, rawY, valid))

        // Frame 2: Wrists and toes swap diagonally while elbows/ankles remain stable
        rawX[lw] = 0.72f; rawY[lw] = 0.56f
        rawX[rw] = 0.28f; rawY[rw] = 0.56f
        rawX[lf] = 0.64f; rawY[lf] = 0.90f
        rawX[rf] = 0.36f; rawY[rf] = 0.90f
        val corrected = guard.filterInPlace(rawX, rawY, valid)
        assertEquals(2, corrected)
        assertEquals(0.28f, rawX[lw], 1e-5f)
        assertEquals(0.72f, rawX[rw], 1e-5f)
        assertEquals(0.36f, rawX[lf], 1e-5f)
        assertEquals(0.64f, rawX[rf], 1e-5f)
    }

    @Test
    fun `ui14 adaptive one euro filter damps jitter while tracking fast jumps responsively`() {
        val smoother = PoseRenderSmoother(useOneEuro = true)
        val idx = BodyLandmark.LEFT_ANKLE.ordinal

        fun mk(ts: Long, yPx: Float) = PoseFrame(
            landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(500f, yPx, 0.95f, torsoNormalizedZ = -0.25f)),
            timestampMs = ts,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = false
        )

        smoother.update(mk(100L, 800f), 0.5f, isAirborne = false, isLiveFrontCamera = false)
        assertEquals(0.80f, smoother.normY[idx], 1e-5f)
        assertEquals(-0.25f, smoother.normZ[idx], 1e-5f)

        // Small jitter (+2px = 0.002 norm): One-Euro low cutoff damps strongly (< 45% of step)
        smoother.update(mk(133L, 802f), 0.5f, isAirborne = false, isLiveFrontCamera = false)
        val jitterDelta = smoother.normY[idx] - 0.80f
        assertTrue("Tiny jitter should be damped strongly, got $jitterDelta", jitterDelta in 0.0001f..0.0012f)

        // Fast vertical jump (-150px = -0.15 norm in 33ms): One-Euro raises cutoff for fast tracking
        val beforeJump = smoother.normY[idx]
        smoother.update(mk(166L, 650f), 0.5f, isAirborne = true, isLiveFrontCamera = false)
        val jumpFraction = (beforeJump - smoother.normY[idx]) / (beforeJump - 0.65f)
        assertTrue("Fast jump must track responsively (> 0.55), got $jumpFraction", jumpFraction > 0.55f)
    }

    @Test
    fun `ui14 sub frame 60fps pose interpolation and graceful hold fade out work cleanly`() {
        val f1 = PoseFrame(
            landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(200f, 800f, 0.95f, torsoNormalizedZ = -0.1f)),
            timestampMs = 100L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = false
        )
        val f2 = PoseFrame(
            landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(400f, 600f, 0.95f, torsoNormalizedZ = -0.3f)),
            timestampMs = 160L,
            imageWidth = 1000,
            imageHeight = 1000,
            isMirrored = false
        )
        val frames = listOf(f1, f2)
        val out = IntArray(2)

        // Exact midpoint bracket -> alpha = 1.0f, indices [0, 1]
        assertEquals(1.0f, resolveBracketingPoseFrames(frames, 130L, out), 1e-5f)
        assertEquals(0, out[0])
        assertEquals(1, out[1])

        // Midpoint interpolation via smoother (alpha=1.0) hits exact 0.30, 0.70, -0.20
        val smoother = PoseRenderSmoother(alpha = 1.0f)
        smoother.updateInterpolated(f1, f2, timestampMs = 130L, minConfidence = 0.5f, isAirborne = true, isLiveFrontCamera = false)
        val idx = BodyLandmark.LEFT_ANKLE.ordinal
        assertEquals(0.30f, smoother.normX[idx], 1e-4f)
        assertEquals(0.70f, smoother.normY[idx], 1e-4f)
        assertEquals(-0.20f, smoother.normZ[idx], 1e-4f)

        // Hold zone (<= 150ms after f2): alpha = 1.0f
        assertEquals(1.0f, resolveBracketingPoseFrames(frames, 280L, out), 1e-5f)
        assertEquals(1, out[0])
        assertEquals(1, out[1])

        // Graceful ease-out fade zone (150ms..700ms after f2): 0 < alpha < 1
        val fadeAlpha = resolveBracketingPoseFrames(frames, 500L, out)
        assertTrue("Expected partial fade alpha in (0, 1), got $fadeAlpha", fadeAlpha > 0.05f && fadeAlpha < 0.95f)
        assertEquals(1, out[0])

        // Beyond 700ms -> 0f and [-1, -1]
        assertEquals(0f, resolveBracketingPoseFrames(frames, 950L, out), 1e-5f)
        assertEquals(-1, out[0])
        assertEquals(-1, out[1])
    }

    @Test
    fun `ui14 top right corner pip rect and 11 segment 3d z sorting invariants hold`() {
        val rect = FloatArray(SkeletonCoordinateMapper.PIP_RECT_ARRAY_SIZE)
        assertTrue(
            SkeletonCoordinateMapper.computeTopRightCornerPipRect(
                canvasWidth = 1080f,
                canvasHeight = 1920f,
                marginRight = 48f,
                marginTop = 144f,
                outRect = rect
            )
        )
        // Strictly anchored in top-right quadrant (never overlaps bottom deck or top-left logo)
        assertTrue("PiP left must be in right half of canvas", rect[SkeletonCoordinateMapper.PIP_LEFT] > 540f)
        assertEquals(1080f - 48f, rect[SkeletonCoordinateMapper.PIP_RIGHT], 1e-3f)
        assertEquals(144f, rect[SkeletonCoordinateMapper.PIP_TOP], 1e-3f)
        assertTrue("PiP bottom must stay in upper half of canvas", rect[SkeletonCoordinateMapper.PIP_BOTTOM] < 960f)

        // 11-segment Z-sort places farthest (largest Z) first and closest (most negative Z) last
        val depths = FloatArray(SkeletonStyleRenderer.SEGMENT_COUNT) { 0f }
        depths[SkeletonStyleRenderer.SEG_TORSO] = 0.0f
        depths[SkeletonStyleRenderer.SEG_L_FOREARM] = -0.45f // closest (criss-cross arm in front of torso)
        depths[SkeletonStyleRenderer.SEG_R_UPPER_ARM] = 0.30f // farthest (behind torso)
        val order = IntArray(SkeletonStyleRenderer.SEGMENT_COUNT)
        SkeletonStyleRenderer.sortSegmentsByDepthDescending(depths, order)
        assertEquals(SkeletonStyleRenderer.SEG_R_UPPER_ARM, order[0])
        assertEquals(SkeletonStyleRenderer.SEG_L_FOREARM, order[SkeletonStyleRenderer.SEGMENT_COUNT - 1])
    }
}
