package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.decoder.StandardSkipDecoder
import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.ai.trick.TrickClassifier
import com.jumpropeai.ai.KineticMove
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class KinematicTripJerkRejectionTest {

    private fun makePoseFrame(
        timestampMs: Long,
        hipY: Float = 300f,
        leftAnkleY: Float = 480f,
        rightAnkleY: Float = 480f,
        leftWristX: Float = 180f,
        rightWristX: Float = 300f,
        leftWristZ: Float = 0f,
        rightWristZ: Float = 0f,
        hipZ: Float = 0f,
        hasWorld3D: Boolean = false
    ): PoseFrame {
        val caps = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = hasWorld3D,
            maxFpsTarget = 30,
            backendName = if (hasWorld3D) "MEDIAPIPE_TEST" else "MLKIT_TEST"
        )
        val landmarks = mapOf(
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(200f, hipY - 120f, 0.95f),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(280f, hipY - 120f, 0.95f),
            BodyLandmark.LEFT_HIP to LandmarkPoint(210f, hipY, 0.95f, torsoNormalizedZ = hipZ),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(270f, hipY, 0.95f, torsoNormalizedZ = hipZ),
            BodyLandmark.LEFT_KNEE to LandmarkPoint(210f, hipY + 90f, 0.95f),
            BodyLandmark.RIGHT_KNEE to LandmarkPoint(270f, hipY + 90f, 0.95f),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(210f, leftAnkleY, 0.95f),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(270f, rightAnkleY, 0.95f),
            BodyLandmark.LEFT_HEEL to LandmarkPoint(208f, leftAnkleY + 10f, 0.95f),
            BodyLandmark.RIGHT_HEEL to LandmarkPoint(272f, rightAnkleY + 10f, 0.95f),
            BodyLandmark.LEFT_FOOT_INDEX to LandmarkPoint(214f, leftAnkleY + 16f, 0.95f),
            BodyLandmark.RIGHT_FOOT_INDEX to LandmarkPoint(266f, rightAnkleY + 16f, 0.95f),
            BodyLandmark.LEFT_WRIST to LandmarkPoint(leftWristX, hipY - 10f, 0.95f, torsoNormalizedZ = leftWristZ),
            BodyLandmark.RIGHT_WRIST to LandmarkPoint(rightWristX, hipY - 10f, 0.95f, torsoNormalizedZ = rightWristZ)
        )
        return PoseFrame(
            landmarks = landmarks,
            timestampMs = timestampMs,
            imageWidth = 480,
            imageHeight = 640,
            isMirrored = false,
            capabilities = caps
        )
    }

    private fun makeTemporal(tsMs: Long, pJump: Float, pStep: Float = 0.1f, pTrip: Float = 0.02f): TemporalOutput {
        return TemporalOutput(
            timestampMs = tsMs,
            pJump = pJump,
            pLeftStep = pStep,
            pRightStep = pStep,
            pActive = 0.95f,
            pTrip = pTrip,
            armLogits = FloatArray(4),
            legLogits = FloatArray(7),
            ropeMultLogits = FloatArray(3)
        )
    }

    @Test
    fun suddenMidAirRopeTripTriggersImmediateJerkDetectionAndZeroFalseJumps() {
        val extractor = KinematicSignalExtractor()
        val stdDecoder = StandardSkipDecoder()

        var tripTriggeredImmediately = false
        var stdJumps = 0
        var stdTrips = 0

        // Frames 0..5: standing warm-up; 6..7: rising takeoff; 8: sudden mid-air rope arrest on right ankle; 9..11: stumble
        val leftAnkles = floatArrayOf(480f, 480f, 480f, 480f, 480f, 480f, 458f, 434f, 428f, 445f, 468f, 480f)
        val rightAnkles = floatArrayOf(480f, 480f, 480f, 480f, 480f, 480f, 458f, 434f, 526f, 510f, 492f, 480f)
        val hipYs = floatArrayOf(300f, 300f, 300f, 300f, 300f, 300f, 286f, 272f, 294f, 304f, 302f, 300f)
        val neuralProbs = floatArrayOf(0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.15f, 0.60f, 0.88f, 0.40f, 0.10f, 0.05f, 0.05f)

        for (i in leftAnkles.indices) {
            val tsNs = i * KinematicSignalExtractor.NOMINAL_DT_NS
            val tsMs = tsNs / 1_000_000L
            val frame = makePoseFrame(
                timestampMs = tsMs,
                hipY = hipYs[i],
                leftAnkleY = leftAnkles[i],
                rightAnkleY = rightAnkles[i]
            )
            val feat = extractor.extract(frame, timestampNs = tsNs)
            if (i == 8) {
                tripTriggeredImmediately = feat.isTripJerkFlag && extractor.isTripDetectedByJerk
            }
            val temporal = makeTemporal(tsMs, pJump = neuralProbs[i], pStep = neuralProbs[i], pTrip = 0.05f)
            stdDecoder.processFrame(feat, temporal)?.let { ev ->
                if (ev.isTrip) stdTrips++ else stdJumps++
            }
        }

        assertTrue(
            "Expected immediate jerk-based trip detection on impact frame 8 (jerk=${extractor.ankleJerkNormPerSec3})",
            tripTriggeredImmediately
        )
        assertTrue("Expected StandardSkipDecoder to emit isTrip=true", stdTrips >= 1)
        assertEquals("StandardSkipDecoder must count 0 false jumps during a rope trip", 0, stdJumps)
    }

    @Test
    fun ordinaryWalkingStepIsRejectedWithoutCountingFalseJump() {
        val extractor = KinematicSignalExtractor()
        val stdDecoder = StandardSkipDecoder()
        val feats = ArrayList<FeatureFrame>(20)
        val temps = ArrayList<TemporalOutput>(20)

        var walkingFlagSeen = false
        var liveJumps = 0

        for (i in 0 until 20) {
            val tsNs = i * KinematicSignalExtractor.NOMINAL_DT_NS
            val tsMs = tsNs / 1_000_000L
            // Left foot lifts smoothly (480 -> 432 px = ~0.27 legScale) while right foot stays planted at 480 px and hip stays flat at 300 px
            val lift = if (i in 6..14) {
                48f * sin(PI * (i - 6).toDouble() / 8.0).toFloat()
            } else 0f
            val frame = makePoseFrame(
                timestampMs = tsMs,
                hipY = 300f,
                leftAnkleY = 480f - lift,
                rightAnkleY = 480f
            )
            val feat = extractor.extract(frame, timestampNs = tsNs)
            if (i in 9..11 && feat.isWalkingStepFlag) {
                walkingFlagSeen = true
            }
            // Simulate adversarial false neural peak during mid-stride
            val advProb = when (i) {
                9 -> 0.65f
                10 -> 0.88f
                11 -> 0.50f
                else -> 0.10f
            }
            val temporal = makeTemporal(tsMs, pJump = advProb)
            feats.add(feat)
            temps.add(temporal)
            stdDecoder.processFrame(feat, temporal)?.let { ev ->
                if (!ev.isTrip) liveJumps++
            }
        }

        assertTrue("Expected ordinary single-foot lift with flat hip to flag isWalkingStepFlag", walkingFlagSeen)
        assertEquals("StandardSkipDecoder live must count 0 false jumps on ordinary walking step", 0, liveJumps)

        val batchEvents = stdDecoder.finalizeBatch(feats, temps).count { !it.isTrip }
        assertEquals("StandardSkipDecoder batch must count 0 false jumps on ordinary walking step", 0, batchEvents)
    }

    @Test
    fun cleanSymmetricJumpAndAlternatingFootworkDoNotTriggerFalseTripOrWalk() {
        val extractor = KinematicSignalExtractor()
        val stdDecoder = StandardSkipDecoder()
        var counted = 0
        var anyTrip = false
        var anyWalk = false

        // Warm-up 6 frames, then 1 clean symmetric jump (frames 6..13)
        for (i in 0 until 18) {
            val tsNs = i * KinematicSignalExtractor.NOMINAL_DT_NS
            val tsMs = tsNs / 1_000_000L
            val lift = if (i in 6..13) 44f * sin(PI * (i - 6).toDouble() / 7.0).toFloat() else 0f
            val frame = makePoseFrame(
                timestampMs = tsMs,
                hipY = 300f - lift * 0.9f,
                leftAnkleY = 480f - lift,
                rightAnkleY = 480f - lift
            )
            val feat = extractor.extract(frame, timestampNs = tsNs)
            if (feat.isTripJerkFlag) anyTrip = true
            if (feat.isWalkingStepFlag) anyWalk = true
            val prob = when (i) {
                9 -> 0.85f
                10 -> 0.92f
                11 -> 0.55f
                else -> 0.10f
            }
            stdDecoder.processFrame(feat, makeTemporal(tsMs, pJump = prob))?.let { ev ->
                if (!ev.isTrip) counted++
            }
        }
        assertFalse("Clean two-foot jump must never trigger isTripJerkFlag", anyTrip)
        assertFalse("Clean two-foot jump must never trigger isWalkingStepFlag", anyWalk)
        assertEquals("Clean two-foot jump must still count cleanly", 1, counted)

        // Now verify clean alternating footwork does not trigger trip
        extractor.reset()
        var footworkTrips = 0
        for (i in 0 until 24) {
            val tsNs = i * KinematicSignalExtractor.NOMINAL_DT_NS
            val phase = sin(2.0 * PI * i / 8.0).toFloat()
            val frame = makePoseFrame(
                timestampMs = tsNs / 1_000_000L,
                hipY = 300f,
                leftAnkleY = 480f + 22f * phase,
                rightAnkleY = 480f - 22f * phase
            )
            val feat = extractor.extract(frame, timestampNs = tsNs)
            if (feat.isTripJerkFlag) footworkTrips++
        }
        assertEquals("Clean alternating footwork must not trigger trip flags", 0, footworkTrips)
    }

    @Test
    fun world3dWristZOffsetDisambiguatesBehindTheBackCrossFromSideSwing() {
        val extractor = KinematicSignalExtractor()
        val classifier = TrickClassifier()

        // 1. Without 3D world landmarks -> wristZOffsetNorm must stay strictly 0f
        val frame2D = makePoseFrame(
            timestampMs = 33L,
            leftWristX = 190f,
            rightWristX = 215f,
            leftWristZ = 0.80f,
            rightWristZ = -0.10f,
            hipZ = 0f,
            hasWorld3D = false
        )
        val feat2D = extractor.extract(frame2D, timestampNs = 33_000_000L)
        assertEquals(0f, feat2D.wristZOffsetNorm, 1e-6f)

        // 2. With 3D world landmarks: both wrists on left side of body (looks like 2D Side Swing!),
        //    but right wrist reaches behind the hip plane (EB behind-the-back wrap: wristZ=+0.70 vs hipZ=0.0, leftWristZ=-0.10)
        extractor.reset()
        for (i in 0 until 4) {
            val tsMs = (i + 1) * 33L
            val frame3D = makePoseFrame(
                timestampMs = tsMs,
                hipY = 270f,
                leftAnkleY = 445f,
                rightAnkleY = 445f,
                leftWristX = 165f,
                rightWristX = 190f, // both wrists on left side of hip midpoint (240px)
                leftWristZ = -0.10f,
                rightWristZ = 0.72f, // reaching behind back relative to hip plane
                hipZ = 0.0f,
                hasWorld3D = true
            )
            val feat3D = extractor.extract(frame3D, timestampNs = tsMs * 1_000_000L)
            assertTrue("Expected positive wristZOffsetNorm >= 0.30, got ${feat3D.wristZOffsetNorm}", feat3D.wristZOffsetNorm >= 0.30f)
            classifier.observeFrame(frame3D, feat3D)
        }

        val pred = classifier.classifyJump(
            jumpTimestampMs = 132L,
            jumpAmplitude = 0.25f,
            flightMs = 180L,
            audioBurstsInFlight = 1,
            visualRopePassesInFlight = 1,
            temporal = makeTemporal(132L, pJump = 0.90f),
            hasWorld3D = true
        )
        assertTrue("Expected TrickClassifier to flag EB behind-the-back disambiguation", classifier.lastEbCrossDisambiguated)
        assertEquals(
            "3D behind-the-back cross must classify as CRISS_CROSS rather than SIDE_SWING",
            KineticMove.CRISS_CROSS,
            pred.top1
        )
    }

    @Test
    fun `three quarter angle wide open basic jump with 3D wrist Z depth must stay REGULAR`() {
        val extractor = KinematicSignalExtractor()
        val classifier = TrickClassifier()

        // Mirrors bug_test_video.mp4 witness: 3/4 angle creates large wristDiffZNorm & wristZOffsetNorm,
        // while wrists remain wide apart on opposite sides of the body (wristSpanNorm ~ 2.0).
        for (i in 0 until 4) {
            val tsMs = (i + 1) * 33L
            val frame3D = makePoseFrame(
                timestampMs = tsMs,
                hipY = 270f,
                leftAnkleY = 445f,
                rightAnkleY = 445f,
                leftWristX = 160f,
                rightWristX = 320f, // wide open on opposite sides of hip midpoint (240px)
                leftWristZ = -0.25f,
                rightWristZ = 0.65f, // 3/4 camera angle depth asymmetry
                hipZ = 0.0f,
                hasWorld3D = true
            )
            val feat3D = extractor.extract(frame3D, timestampNs = tsMs * 1_000_000L)
            classifier.observeFrame(frame3D, feat3D)
        }

        val pred = classifier.classifyJump(
            jumpTimestampMs = 132L,
            jumpAmplitude = 0.22f,
            flightMs = 180L,
            audioBurstsInFlight = 1,
            visualRopePassesInFlight = 1,
            temporal = makeTemporal(132L, pJump = 0.90f),
            hasWorld3D = true
        )
        assertFalse("Wide-open 3/4 basic jump must NOT flag EB behind-the-back", classifier.lastEbCrossDisambiguated)
        assertEquals("Wide-open 3/4 basic jump must classify as REGULAR", KineticMove.REGULAR, pred.top1)
    }

    @Test
    fun guardsZeroDtAndNanLandmarksWithoutPoisoningJerkState() {
        val extractor = KinematicSignalExtractor()
        extractor.extract(makePoseFrame(100L), timestampNs = 100_000_000L)
        val fDup = extractor.extract(makePoseFrame(100L, leftAnkleY = 450f), timestampNs = 100_000_000L)
        assertTrue(fDup.ankleJerkNormPerSec3.isFinite())
        assertTrue(fDup.landingAsymmetryNorm.isFinite())
        assertEquals(0f, fDup.ankleJerkNormPerSec3, 1e-6f)

        val fNan = extractor.extract(
            makePoseFrame(133L, leftAnkleY = Float.NaN, rightAnkleY = 480f),
            timestampNs = 133_000_000L
        )
        assertTrue(fNan.ankleJerkNormPerSec3.isFinite())
        assertTrue(fNan.landingAsymmetryNorm.isFinite())
        assertTrue(fNan.channels.all { it.isFinite() })

        val fRecover = extractor.extract(makePoseFrame(166L), timestampNs = 166_000_000L)
        assertTrue(fRecover.ankleJerkNormPerSec3.isFinite())
        assertFalse(fRecover.isTripJerkFlag)
    }
}
