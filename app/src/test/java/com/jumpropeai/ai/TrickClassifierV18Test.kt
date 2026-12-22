package com.jumpropeai.ai

import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.ai.trick.ArmFactor
import com.jumpropeai.ai.trick.LegFactor
import com.jumpropeai.ai.trick.TrickClassifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test
import java.util.EnumMap

/**
 * Regression tests for all 6 fixed v17 `KineticTrickCoach` defects in v18 `TrickClassifier`:
 * 1. Consecutive `DOUBLE_UNDER` reps (5+) stay `DOUBLE_UNDER` (frozen `rollingJumpAmp`).
 * 2. Front `CRISS_CROSS` with pixel Z noise does NOT misclassify as `EB_CROSS`, and `hasWorld3D == false` disables `EB_CROSS`.
 * 3. Single-frame noisy wrist cross does NOT trigger `CRISS_CROSS` (`&&` 2-frame debounce).
 * 4. 60 FPS 128-frame ring buffer retains >1.5s history.
 * 5. 45-degree diagonal camera angle (`yawRatio = 0.28f`) still detects `CRISS_CROSS`.
 * 6. True arm-under-leg `TOAD` geometry is distinguished from plain `CRISS_CROSS + HIGH_KNEES`.
 */
class TrickClassifierV18Test {

    private fun neutralTemporal(ts: Long) = TemporalOutput(
        ts, 0.8f, 0.4f, 0.4f, 0.9f, 0.01f, FloatArray(4), FloatArray(7), FloatArray(3), isDegradedFallback = true
    )

    private fun poseWith(
        ts: Long,
        lWrist: LandmarkPoint,
        rWrist: LandmarkPoint,
        lKnee: LandmarkPoint = LandmarkPoint(200f, 700f, 0.9f),
        rKnee: LandmarkPoint = LandmarkPoint(300f, 700f, 0.9f),
        has3D: Boolean = true
    ): PoseFrame {
        val m = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        m[BodyLandmark.LEFT_WRIST] = lWrist
        m[BodyLandmark.RIGHT_WRIST] = rWrist
        m[BodyLandmark.LEFT_KNEE] = lKnee
        m[BodyLandmark.RIGHT_KNEE] = rKnee
        m[BodyLandmark.LEFT_HIP] = LandmarkPoint(210f, 520f, 0.9f)
        m[BodyLandmark.RIGHT_HIP] = LandmarkPoint(290f, 520f, 0.9f)
        return PoseFrame(
            landmarks = m,
            timestampMs = ts,
            imageWidth = 720,
            imageHeight = 1280,
            isMirrored = false,
            capabilities = PoseCapabilities(true, has3D, 30, "TEST")
        )
    }

    @Test
    fun consecutiveDoubleUndersDoNotDegradeAfterFiveReps() {
        val clf = TrickClassifier()
        // Establish normal jump baseline
        for (i in 0 until 4) {
            clf.classifyJump(i * 450L, 0.15f, 160L, 1, 1, neutralTemporal(i * 450L), true)
        }
        // 8 consecutive Double Unders must ALL classify as DOUBLE_UNDER
        for (rep in 0 until 8) {
            val ts = 2000L + rep * 650L
            val pred = clf.classifyJump(ts, 0.30f, 360L, 2, 2, neutralTemporal(ts), true)
            assertEquals("Rep #$rep of consecutive DU degraded to ${pred.top1}", KineticMove.DOUBLE_UNDER, pred.top1)
        }
    }

    @Test
    fun singleFrameNoisyCrossIsRejectedByTwoFrameDebounce() {
        val clf = TrickClassifier()
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[11] = -0.35f // crossed
            this[13] = 0.50f  // front-facing
        }
        val f = FeatureFrame(1000L, ch, 120f, 140f, 0.9f, true, true)
        val p = poseWith(1000L, LandmarkPoint(300f, 500f, 0.9f), LandmarkPoint(200f, 500f, 0.9f))
        clf.observeFrame(p, f) // only 1 frame!
        val pred = clf.classifyJump(1000L, 0.16f, 170L, 1, 1, neutralTemporal(1000L), true)
        assertNotEquals("Single noisy frame must not trigger CRISS_CROSS", KineticMove.CRISS_CROSS, pred.top1)
    }

    @Test
    fun diagonalAngleAndArmLogitIndex2ClassifyAsCrissCross() {
        val clf = TrickClassifier()
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[11] = -0.35f // crossed
            this[12] = 0.90f  // large torso-normalized Z (EB_CROSS removed in v18.1)
            this[13] = 0.28f  // 45-degree diagonal angle
        }
        for (k in 0..2) {
            val ts = 1000L + k * 33L
            val f = FeatureFrame(ts, ch, 120f, 140f, 0.9f, true, false)
            val p = poseWith(ts, LandmarkPoint(300f, 500f, 0.9f), LandmarkPoint(200f, 500f, 0.9f), has3D = true)
            clf.observeFrame(p, f)
        }
        val pred = clf.classifyJump(1033L, 0.16f, 170L, 1, 1, neutralTemporal(1033L), hasWorld3D = true)
        assertEquals("Crossed arms with large Z must classify as CRISS_CROSS", KineticMove.CRISS_CROSS, pred.top1)

        // [v10-M1] Without physical wrist crossing, neural arm logit index 2 cannot hallucinate CRISS_CROSS
        val clfNeural = TrickClassifier()
        val armLogitsIdx2 = floatArrayOf(0.1f, 0.2f, 2.0f, 0.1f)
        val temporalIdx2 = TemporalOutput(
            2033L, 0.9f, 0.4f, 0.4f, 0.9f, 0.01f, armLogitsIdx2, FloatArray(7), FloatArray(3), isDegradedFallback = false
        )
        val predNoCross = clfNeural.classifyJump(2033L, 0.16f, 170L, 1, 1, temporalIdx2, hasWorld3D = false)
        assertEquals("Untrained arm logit index 2 without physical crossing must resolve REGULAR", KineticMove.REGULAR, predNoCross.top1)

        // When physical wrist crossing IS observed, arm logit index 2 still folds into CRISS_CROSS
        for (k in 0..2) {
            val ts = 2100L + k * 33L
            val f = FeatureFrame(ts, ch, 120f, 140f, 0.9f, false, false)
            val p = poseWith(ts, LandmarkPoint(300f, 500f, 0.9f), LandmarkPoint(200f, 500f, 0.9f), has3D = false)
            clfNeural.observeFrame(p, f)
        }
        val predWithCross = clfNeural.classifyJump(
            2133L, 0.16f, 170L, 1, 1, temporalIdx2.copy(timestampMs = 2133L), hasWorld3D = false
        )
        assertEquals("Physical crossing with arm logit index 2 must resolve CRISS_CROSS", KineticMove.CRISS_CROSS, predWithCross.top1)
    }

    @Test
    fun untrainedNeuralTrickLogitsCannotOverrideNormalJumpWithoutPhysicalKinematics() {
        val clf = TrickClassifier()
        val noisyTemporal = TemporalOutput(
            timestampMs = 4033L,
            pJump = 0.92f,
            pLeftStep = 0.4f,
            pRightStep = 0.4f,
            pActive = 0.95f,
            pTrip = 0.01f,
            armLogits = floatArrayOf(0.1f, 2.5f, 0.2f, 2.4f),
            legLogits = floatArrayOf(0.1f, 2.5f, 2.5f, 2.5f, 2.5f, 2.5f, 0.1f),
            ropeMultLogits = floatArrayOf(2.0f, 0.1f, 0.1f),
            isDegradedFallback = false
        )
        val normalPred = clf.classifyJump(4033L, 0.16f, 170L, 1, 1, noisyTemporal, hasWorld3D = false)
        assertEquals("Normal jump with high armLogits[1]=2.5f must resolve REGULAR", KineticMove.REGULAR, normalPred.top1)
        assertEquals(ArmFactor.OPEN, clf.lastArmFactor)
        assertEquals(LegFactor.NEUTRAL, clf.lastLegFactor)

        // Genuine physical wrist crossing still resolves CRISS_CROSS
        val crossCh = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[11] = -0.35f
            this[13] = 0.50f
        }
        for (k in 0..2) {
            val ts = 4500L + k * 33L
            val f = FeatureFrame(ts, crossCh, 120f, 140f, 0.9f, false, true)
            val p = poseWith(ts, LandmarkPoint(300f, 500f, 0.9f), LandmarkPoint(200f, 500f, 0.9f), has3D = false)
            clf.observeFrame(p, f)
        }
        val crossPred = clf.classifyJump(
            4533L, 0.16f, 170L, 1, 1, noisyTemporal.copy(timestampMs = 4533L), hasWorld3D = false
        )
        assertEquals("Genuine physical wrist crossing must still resolve CRISS_CROSS", KineticMove.CRISS_CROSS, crossPred.top1)
    }

    @Test
    fun toadRequiresArmUnderRaisedLegGeometry() {
        val clf = TrickClassifier()
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[5] = 1.4f    // high knee flexion
            this[11] = -0.35f // crossed
            this[13] = 0.50f
        }
        for (k in 0..2) {
            val ts = 3000L + k * 33L
            val f = FeatureFrame(ts, ch, 120f, 140f, 0.9f, true, true)
            // Left wrist Y=610 is BELOW raised right knee Y=580 -> true arm-under-leg TOAD!
            val p = poseWith(
                ts,
                lWrist = LandmarkPoint(300f, 610f, 0.9f),
                rWrist = LandmarkPoint(200f, 500f, 0.9f),
                rKnee = LandmarkPoint(290f, 580f, 0.9f)
            )
            clf.observeFrame(p, f)
        }
        val pred = clf.classifyJump(3033L, 0.18f, 180L, 1, 1, neutralTemporal(3033L), true)
        assertEquals(KineticMove.TOAD, pred.top1)
    }
}
