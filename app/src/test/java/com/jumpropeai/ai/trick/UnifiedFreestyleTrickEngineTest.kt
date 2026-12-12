package com.jumpropeai.ai.trick

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.KineticTrickCoach
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.audio.FluxSample
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap

class UnifiedFreestyleTrickEngineTest {

    private fun neutralTemporal(ts: Long) = TemporalOutput(
        timestampMs = ts,
        pJump = 0.9f,
        pLeftStep = 0.4f,
        pRightStep = 0.4f,
        pActive = 0.95f,
        pTrip = 0.01f,
        armLogits = FloatArray(4),
        legLogits = FloatArray(7),
        ropeMultLogits = FloatArray(3),
        isDegradedFallback = true
    )

    private fun makePose(
        tsMs: Long,
        lShoulder: LandmarkPoint = LandmarkPoint(260f, 340f, 0.95f),
        rShoulder: LandmarkPoint = LandmarkPoint(460f, 340f, 0.95f),
        lElbow: LandmarkPoint = LandmarkPoint(230f, 470f, 0.95f),
        rElbow: LandmarkPoint = LandmarkPoint(490f, 470f, 0.95f),
        lWrist: LandmarkPoint = LandmarkPoint(210f, 560f, 0.95f),
        rWrist: LandmarkPoint = LandmarkPoint(510f, 560f, 0.95f),
        lHip: LandmarkPoint = LandmarkPoint(300f, 560f, 0.95f),
        rHip: LandmarkPoint = LandmarkPoint(420f, 560f, 0.95f),
        lKnee: LandmarkPoint = LandmarkPoint(300f, 780f, 0.95f),
        rKnee: LandmarkPoint = LandmarkPoint(420f, 780f, 0.95f),
        lAnkle: LandmarkPoint = LandmarkPoint(300f, 1000f, 0.95f),
        rAnkle: LandmarkPoint = LandmarkPoint(420f, 1000f, 0.95f),
        hasWorld3D: Boolean = false
    ): PoseFrame {
        val m = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        m[BodyLandmark.NOSE] = LandmarkPoint(360f, 220f, 0.95f)
        m[BodyLandmark.LEFT_SHOULDER] = lShoulder
        m[BodyLandmark.RIGHT_SHOULDER] = rShoulder
        m[BodyLandmark.LEFT_ELBOW] = lElbow
        m[BodyLandmark.RIGHT_ELBOW] = rElbow
        m[BodyLandmark.LEFT_WRIST] = lWrist
        m[BodyLandmark.RIGHT_WRIST] = rWrist
        m[BodyLandmark.LEFT_HIP] = lHip
        m[BodyLandmark.RIGHT_HIP] = rHip
        m[BodyLandmark.LEFT_KNEE] = lKnee
        m[BodyLandmark.RIGHT_KNEE] = rKnee
        m[BodyLandmark.LEFT_ANKLE] = lAnkle
        m[BodyLandmark.RIGHT_ANKLE] = rAnkle
        return PoseFrame(
            landmarks = m,
            timestampMs = tsMs,
            imageWidth = 720,
            imageHeight = 1280,
            isMirrored = false,
            capabilities = PoseCapabilities(true, hasWorld3D, 30, "TEST_2D")
        )
    }

    @Test
    fun unifiedDoubleUnderThresholdParityBetweenClassifierAndCoach() {
        // Direct shared helper parity check across boundary flight durations
        assertEquals(
            MultFactor.SINGLE_UNDER,
            TrickClassifier.classifyMultiplicity(
                flightMs = 200L,
                jumpAmplitude = 0.14f,
                rollingJumpAmp = 0.08f,
                multiPassEvidence = 2
            )
        )
        assertEquals(
            MultFactor.DOUBLE_UNDER,
            TrickClassifier.classifyMultiplicity(
                flightMs = TrickClassifier.UNIFIED_DU_FLIGHT_MS_WITH_PASSES,
                jumpAmplitude = 0.14f,
                rollingJumpAmp = 0.08f,
                multiPassEvidence = 2
            )
        )

        val clf = TrickClassifier()
        val coach = KineticTrickCoach()

        // Warmup 3 regular single-unders on both engines
        for (i in 1..3) {
            val t = i * 450L
            clf.classifyJump(t, 0.08f, 160L, 1, 1, neutralTemporal(t), hasWorld3D = false)
            coach.processFrame(makePose(t - 160L), isAirborne = true, jumpAccepted = false, jumpAmplitude = 0f, audioHistory = emptyList(), isShuffleMode = false)
            coach.processFrame(makePose(t), isAirborne = false, jumpAccepted = true, jumpAmplitude = 0.08f, audioHistory = emptyList(), isShuffleMode = false, jumpPeakTimeMs = t)
        }

        // Now execute a 250ms flight Double-Under with 2 acoustic bursts (between old 205ms coach & 320ms classifier)
        val duPeakMs = 2200L
        val audio = (0 until 50).map { i ->
            val t = 1950L + i * 10L
            val burst = if (t == 2100L || t == 2210L) 18f else 1f
            FluxSample(t, mid = 1f, high1 = burst, high2 = burst, wideHigh = burst)
        }
        val clfPred = clf.classifyJump(duPeakMs, 0.15f, 250L, 2, 0, neutralTemporal(duPeakMs), hasWorld3D = false)

        coach.processFrame(makePose(duPeakMs - 250L), isAirborne = true, jumpAccepted = false, jumpAmplitude = 0f, audioHistory = audio, isShuffleMode = false)
        val coachRes = coach.processFrame(
            frame = makePose(duPeakMs),
            isAirborne = false,
            jumpAccepted = true,
            jumpAmplitude = 0.15f,
            audioHistory = audio,
            isShuffleMode = false,
            jumpPeakTimeMs = duPeakMs
        )

        assertEquals(KineticMove.DOUBLE_UNDER, clfPred.top1)
        assertEquals(KineticMove.DOUBLE_UNDER, coachRes.currentMove)
        assertEquals(MultFactor.DOUBLE_UNDER, clf.lastMultFactor)
    }

    @Test
    fun factorizedArmLegMultReleaseScoringProducesCompositeAndCleanLogOdds() {
        val clf = TrickClassifier()
        // Establish baseline
        for (i in 0 until 3) {
            val ts = 400L + i * 450L
            clf.classifyJump(ts, 0.10f, 160L, 1, 1, neutralTemporal(ts), hasWorld3D = false)
        }

        // Observe 2 consecutive frames of crossed arms + high knees -> DU Criss-Cross
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[11] = -0.40f // wrists crossed
            this[13] = 0.55f  // front-facing
            this[5] = 1.25f   // high knee flexion
        }
        for (k in 0..1) {
            val ts = 2100L + k * 33L
            val f = FeatureFrame(ts, ch, 220f, 240f, 0.92f, hasWorld3D = false, isFrontFacing = true)
            val p = makePose(ts, lWrist = LandmarkPoint(470f, 560f, 0.95f), rWrist = LandmarkPoint(250f, 560f, 0.95f))
            clf.observeFrame(p, f)
        }

        val pred = clf.classifyJump(2133L, 0.22f, 290L, 2, 2, neutralTemporal(2133L), hasWorld3D = false)
        assertEquals(KineticMove.DOUBLE_UNDER_CROSS, pred.top1)
        assertEquals(ArmFactor.CRISS_CROSS, clf.lastArmFactor)
        assertEquals(LegFactor.HIGH_KNEES, clf.lastLegFactor)
        assertEquals(MultFactor.DOUBLE_UNDER, clf.lastMultFactor)
        assertEquals(ReleaseFactor.HELD, clf.lastReleaseFactor)
        assertTrue(clf.getArmLogOdds(ArmFactor.CRISS_CROSS) > clf.getArmLogOdds(ArmFactor.OPEN))
        assertTrue(clf.getMultLogOdds(MultFactor.DOUBLE_UNDER) > clf.getMultLogOdds(MultFactor.SINGLE_UNDER))
    }

    @Test
    fun detects2dLiveEbBehindTheBackCrossWithoutWorld3d() {
        val clf = TrickClassifier()
        // Both wrists on LEFT side of hip midline (hipMidX = 360), narrow wrist span,
        // and right arm tucked behind hip (rShoulder=460, rElbow=405 near torso, rWrist=315 across midline with foreshortened forearm)
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[10] = 0.30f // narrow wristSpanNorm (< 0.56)
            this[11] = 0.15f // not front-crossed
            this[12] = 0.0f  // zero Z because hasWorld3D == false
            this[13] = 0.50f // front-facing
        }

        // Single frame must NOT trigger 2D EB (2-frame debounce)
        val p1 = makePose(
            tsMs = 1000L,
            lShoulder = LandmarkPoint(260f, 340f, 0.95f),
            rShoulder = LandmarkPoint(460f, 340f, 0.95f),
            lElbow = LandmarkPoint(230f, 470f, 0.95f),
            rElbow = LandmarkPoint(405f, 510f, 0.92f),
            lWrist = LandmarkPoint(255f, 560f, 0.95f),
            rWrist = LandmarkPoint(315f, 565f, 0.85f),
            hasWorld3D = false
        )
        val f1 = FeatureFrame(1000L, ch, 220f, 240f, 0.90f, hasWorld3D = false, isFrontFacing = true, wristZOffsetNorm = 0f)
        clf.observeFrame(p1, f1)
        val predSingle = clf.classifyJump(1000L, 0.14f, 170L, 1, 1, neutralTemporal(1000L), hasWorld3D = false)
        assertFalse("Single frame must not trigger 2D EB", predSingle.isEbBehindBack)

        // Second consecutive frame confirms 2D-Live EB behind-the-back cross
        val p2 = p1.copy(timestampMs = 1033L)
        val f2 = f1.copy(timestampMs = 1033L)
        clf.observeFrame(p2, f2)
        val pred2dEb = clf.classifyJump(1033L, 0.14f, 170L, 1, 1, neutralTemporal(1033L), hasWorld3D = false)

        assertTrue("2D-Live EB must set lastEbCrossDisambiguated", clf.lastEbCrossDisambiguated)
        assertTrue("2D-Live EB must set lastEbCross2dLive", clf.lastEbCross2dLive)
        assertTrue("2D-Live EB must set prediction.isEbBehindBack", pred2dEb.isEbBehindBack)
        assertEquals(ArmFactor.EB_CROSS, clf.lastArmFactor)
        assertEquals(KineticMove.CRISS_CROSS, pred2dEb.top1)
        assertNotEquals("2D-Live EB must not misclassify as SIDE_SWING", KineticMove.SIDE_SWING, pred2dEb.top1)
    }

    @Test
    fun detectsMicReleaseWhenOneWristDropsAndCadencePausesThenResumes() {
        val clf = TrickClassifier()
        // Establish steady 400ms cadence (3 jumps)
        for (i in 0 until 3) {
            val t = 400L + i * 400L
            clf.classifyJump(t, 0.12f, 160L, 1, 1, neutralTemporal(t), hasWorld3D = false)
        }
        assertFalse(clf.lastMicReleaseDetected)

        // Frame A: both wrists at handle height (hipMidY = 560)
        val chA = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[10] = 0.85f
            this[11] = 0.60f
            this[13] = 0.55f
        }
        val poseA = makePose(
            tsMs = 1500L,
            lWrist = LandmarkPoint(240f, 560f, 0.95f),
            rWrist = LandmarkPoint(480f, 560f, 0.95f)
        )
        clf.observeFrame(poseA, FeatureFrame(1500L, chA, 220f, 240f, 0.92f, hasWorld3D = false, isFrontFacing = true))

        // Frame B (+50ms): left wrist stays anchored at hip (y=562), right wrist rapidly drops & separates laterally (y=655, x=590)
        val chB = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[10] = 1.40f
            this[11] = 0.90f
            this[13] = 0.55f
        }
        val poseB = makePose(
            tsMs = 1550L,
            lWrist = LandmarkPoint(240f, 562f, 0.95f),
            rWrist = LandmarkPoint(590f, 655f, 0.95f)
        )
        clf.observeFrame(poseB, FeatureFrame(1550L, chB, 220f, 240f, 0.92f, hasWorld3D = false, isFrontFacing = true))

        // Catch jump resumes after cadence pause (gap = 680ms vs 400ms EMA -> 1.7x > 1.35x)
        val pred = clf.classifyJump(1880L, 0.13f, 175L, 0, 1, neutralTemporal(1880L), hasWorld3D = false)
        assertTrue("Expected Mic Release to be detected", clf.lastMicReleaseDetected)
        assertEquals(ReleaseFactor.MIC_RELEASE, clf.lastReleaseFactor)
        assertEquals(ReleaseFactor.MIC_RELEASE, pred.releaseFactor)
        assertTrue(clf.getReleaseLogOdds(ReleaseFactor.MIC_RELEASE) > clf.getReleaseLogOdds(ReleaseFactor.HELD))
    }
}
