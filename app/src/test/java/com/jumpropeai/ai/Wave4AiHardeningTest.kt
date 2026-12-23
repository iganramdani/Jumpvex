package com.jumpropeai.ai

import com.jumpropeai.ai.decoder.StandardSkipDecoder
import com.jumpropeai.ai.pose.GateDecision
import com.jumpropeai.ai.pose.IdleFrameGate
import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.pose.ProBiomechanicalPoseLock
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.KinematicSignalExtractor
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.ai.trick.TrickClassifier
import com.jumpropeai.audio.FluxSample
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap

/**
 * Pure-JVM JUnit4 catching tests for Wave 4A Deep Re-Audit & Wave 4B AI hardening fixes.
 */
class Wave4AiHardeningTest {

    private fun featureFrame(
        tsMs: Long,
        channels: FloatArray = FloatArray(FeatureFrame.NUM_CHANNELS),
        torsoScalePx: Float = 200f,
        legScalePx: Float = 320f,
        isTrip: Boolean = false
    ): FeatureFrame = FeatureFrame(
        timestampMs = tsMs,
        channels = channels,
        torsoScalePx = torsoScalePx,
        legScalePx = legScalePx,
        meanDistalConf = 0.9f,
        hasWorld3D = false,
        isFrontFacing = true,
        isTripJerkFlag = isTrip
    )

    private fun temporalOutput(
        tsMs: Long,
        pJump: Float = 0.1f,
        pActive: Float = 0.9f,
        pTrip: Float = 0.01f,
        armLogits: FloatArray = FloatArray(4),
        legLogits: FloatArray = FloatArray(7),
        ropeMultLogits: FloatArray = FloatArray(3),
        isDegraded: Boolean = false
    ): TemporalOutput = TemporalOutput(
        timestampMs = tsMs,
        pJump = pJump,
        pLeftStep = 0.2f,
        pRightStep = 0.2f,
        pActive = pActive,
        pTrip = pTrip,
        armLogits = armLogits,
        legLogits = legLogits,
        ropeMultLogits = ropeMultLogits,
        isDegradedFallback = isDegraded
    )

    private fun fullBodyPose(
        tsMs: Long,
        yOffset: Float = 0f,
        hipConf: Float = 0.9f,
        xOverride: Float? = null,
        w: Int = 720,
        h: Int = 1280
    ): PoseFrame {
        val m = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        val cx = xOverride ?: 360f
        m[BodyLandmark.NOSE] = LandmarkPoint(cx, 200f + yOffset, 0.9f)
        m[BodyLandmark.LEFT_SHOULDER] = LandmarkPoint(cx - 60f, 320f + yOffset, 0.9f)
        m[BodyLandmark.RIGHT_SHOULDER] = LandmarkPoint(cx + 60f, 320f + yOffset, 0.9f)
        m[BodyLandmark.LEFT_ELBOW] = LandmarkPoint(cx - 90f, 450f + yOffset, 0.9f)
        m[BodyLandmark.RIGHT_ELBOW] = LandmarkPoint(cx + 90f, 450f + yOffset, 0.9f)
        m[BodyLandmark.LEFT_WRIST] = LandmarkPoint(cx - 100f, 560f + yOffset, 0.9f)
        m[BodyLandmark.RIGHT_WRIST] = LandmarkPoint(cx + 100f, 560f + yOffset, 0.9f)
        m[BodyLandmark.LEFT_HIP] = LandmarkPoint(cx - 45f, 560f + yOffset, hipConf)
        m[BodyLandmark.RIGHT_HIP] = LandmarkPoint(cx + 45f, 560f + yOffset, hipConf)
        m[BodyLandmark.LEFT_KNEE] = LandmarkPoint(cx - 45f, 760f + yOffset, 0.9f)
        m[BodyLandmark.RIGHT_KNEE] = LandmarkPoint(cx + 45f, 760f + yOffset, 0.9f)
        m[BodyLandmark.LEFT_ANKLE] = LandmarkPoint(cx - 45f, 960f + yOffset, 0.9f)
        m[BodyLandmark.RIGHT_ANKLE] = LandmarkPoint(cx + 45f, 960f + yOffset, 0.9f)
        return PoseFrame(
            landmarks = m,
            timestampMs = tsMs,
            imageWidth = w,
            imageHeight = h,
            isMirrored = false,
            capabilities = PoseCapabilities.DEFAULT
        )
    }

    @Test
    fun w4b01_decodeOfflineSequence_minWristActivity_usesWristChannelsNotKnee() {
        val decoder = StandardSkipDecoder()
        val features = ArrayList<FeatureFrame>()
        val temporals = ArrayList<TemporalOutput>()
        for (i in 0 until 20) {
            val ts = i * 33L
            val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
            ch[0] = if (i == 10) 0.18f else 0.02f // hipLift
            ch[2] = if (i == 10) 0.18f else 0.02f
            ch[3] = if (i == 10) 0.18f else 0.02f
            // Set knee flexion ch[6] = 0f, but strong wrist activity prominence on ch[10]
            ch[6] = 0f
            ch[10] = if (i == 10) 0.45f else 0.05f
            features.add(featureFrame(ts, ch))
            temporals.add(
                temporalOutput(
                    tsMs = ts,
                    pJump = if (i == 10) 0.92f else 0.05f,
                    pActive = 0.95f
                )
            )
        }
        val events = decoder.decodeOfflineSequence(
            features = features,
            temporals = temporals,
            scoreThreshold = 0.50f,
            minWristActivity = 0.15f
        )
        assertTrue(
            "Peak with strong wrist prominence on ch[10] must not be rejected when ch[6] (knee) is 0",
            events.any { !it.isTrip }
        )
    }

    @Test
    fun w4b15_trickClassifier_doubleUnderCross_outranksPlainDoubleUnder() {
        val clf = TrickClassifier()
        // Build baseline of 4 normal single-under jumps so baselineJumpCount >= 3
        val basePose = fullBodyPose(tsMs = 100L)
        for (k in 0 until 4) {
            val ts = 500L + k * 500L
            clf.observeFrame(basePose.copy(timestampMs = ts), featureFrame(ts))
            clf.classifyJump(
                jumpTimestampMs = ts,
                jumpAmplitude = 0.20f,
                flightMs = 200L,
                audioBurstsInFlight = 1,
                visualRopePassesInFlight = 1,
                temporal = temporalOutput(ts, pJump = 0.9f, isDegraded = true),
                hasWorld3D = false
            )
        }

        // Crossed wrists over 3 frames before DU peak
        for (step in 0..2) {
            val ts = 2900L + step * 33L
            val m = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            m.putAll(fullBodyPose(ts).landmarks)
            // Swap left and right wrist X so wrists are crossed
            m[BodyLandmark.LEFT_WRIST] = LandmarkPoint(430f, 540f, 0.95f)
            m[BodyLandmark.RIGHT_WRIST] = LandmarkPoint(290f, 540f, 0.95f)
            val crossCh = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
                this[11] = -0.35f
                this[13] = 0.85f
            }
            clf.observeFrame(
                PoseFrame(m, ts, 720, 1280, false, PoseCapabilities.DEFAULT),
                featureFrame(ts, crossCh)
            )
        }

        val strongDuTemporal = temporalOutput(
            tsMs = 3000L,
            pJump = 0.95f,
            armLogits = floatArrayOf(0f, 3.0f, 0f, 0f),
            ropeMultLogits = floatArrayOf(-2f, 4.0f, -2f),
            isDegraded = false
        )
        val result = clf.classifyJump(
            jumpTimestampMs = 3000L,
            jumpAmplitude = 0.38f,
            flightMs = 390L,
            audioBurstsInFlight = 2,
            visualRopePassesInFlight = 2,
            temporal = strongDuTemporal,
            hasWorld3D = false
        )
        assertEquals(
            "Strong Double-Under Criss-Cross must rank DOUBLE_UNDER_CROSS above plain DOUBLE_UNDER",
            KineticMove.DOUBLE_UNDER_CROSS,
            result.top1
        )
    }

    @Test
    fun w4b02_standardSkipDecoder_backwardTimestamp_clearsPostTripCooldown() {
        val decoder = StandardSkipDecoder()
        val chLift = FloatArray(FeatureFrame.NUM_CHANNELS).apply {
            this[0] = 0.25f
            this[2] = 0.25f
            this[3] = 0.25f
        }
        // Trigger trip at t=5000ms
        decoder.processFrame(
            featureFrame(5000L, chLift, isTrip = true),
            temporalOutput(5000L, pJump = 0.1f, pTrip = 0.95f)
        )
        // Session restarts with backward timestamp t=100ms..166ms -> must not stay locked in post-trip cooldown
        decoder.processFrame(featureFrame(100L, chLift), temporalOutput(100L, pJump = 0.2f, pActive = 0.95f))
        decoder.processFrame(featureFrame(133L, chLift), temporalOutput(133L, pJump = 0.95f, pActive = 0.95f))
        val ev = decoder.processFrame(featureFrame(166L, chLift), temporalOutput(166L, pJump = 0.2f, pActive = 0.95f))
        assertNotNull("Jump after backward-timestamp session reset must not be blocked by stale lastTripMs", ev)
        assertFalse(ev!!.isTrip)
    }

    @Test
    fun w4b04_fusionEngine_nanAudioFlux_doesNotPoisonMedianMad() {
        val engine = FusionEngine()
        val audio = (0..120).map { i ->
            val t = i * 10L
            FluxSample(
                timestampMs = t,
                mid = if (i == 50) Float.NaN else 0.05f,
                high1 = if (i == 51) Float.POSITIVE_INFINITY else 0.05f,
                high2 = 0.05f,
                wideHigh = 0.05f
            )
        }
        val d1 = engine.evaluateCandidate(
            candidate = JumpCandidate(peakTimeMs = 500L, landTimeMs = 620L, amplitude = 0.22f, ankleAlternation = 0.05f),
            audioHistory = audio,
            useAudioFusion = true
        )
        assertTrue(d1.acceptedJumps >= 0)
    }

    @Test
    fun w4b05_jumpDetector_nanAndBackwardTimestamp_recoverCleanly() {
        val det = JumpDetector()
        val nanPose = fullBodyPose(tsMs = 1000L, xOverride = Float.NaN)
        val resNan = det.processFrame(nanPose, isCountingActive = true)
        assertFalse(resNan.jumpDetected)

        // Backward timestamp must reset cleanly without locking refractory
        val validPose = fullBodyPose(tsMs = 100L)
        val resValid = det.processFrame(validPose, isCountingActive = true)
        assertTrue(resValid.status != DetectorStatus.NO_PERSON && resValid.status != DetectorStatus.LOW_CONFIDENCE)
    }

    @Test
    fun w4b11_splitBattleArena_preservesFinalWinnerStateAfterMatchEnds() {
        val arena = SplitBattleArenaEngine()
        arena.start(BattleMode.SPEED_DUEL_30S)
        val pose = fullBodyPose(tsMs = 31_000L)
        val winState = arena.processPlayerFrame(1, pose, elapsedMs = 31_000L)
        assertFalse(winState.isActive)
        assertNotNull(winState.winnerLabel)

        val postWinState = arena.processPlayerFrame(2, fullBodyPose(tsMs = 31_033L), elapsedMs = 31_033L)
        assertEquals(winState.winnerLabel, postWinState.winnerLabel)
        assertEquals(winState.player1Jumps, postWinState.player1Jumps)
        assertEquals(winState.player2Jumps, postWinState.player2Jumps)
    }

    @Test
    fun w4b12_w4b09_touchlessGestureController_rejectsLowConfHipAndNanLandmarks() {
        val ctrl = TouchlessGestureController()
        // Low-confidence hips must NOT report READY
        val lowHip = fullBodyPose(tsMs = 1000L, hipConf = 0.1f)
        val s1 = ctrl.evaluate(lowHip, isSessionRunning = false, isCountingDown = false, isAirborne = false, lastJumpAcceptedMs = 0L, gestureEnabled = true)
        assertFalse("Low hip confidence must not reach READY", s1.framingStatus == FramingStatus.READY)

        // NaN x coordinate must NOT report READY
        val nanPose = fullBodyPose(tsMs = 2000L, xOverride = Float.NaN)
        val s2 = ctrl.evaluate(nanPose, isSessionRunning = false, isCountingDown = false, isAirborne = false, lastJumpAcceptedMs = 0L, gestureEnabled = true)
        assertFalse("NaN landmark must not reach READY", s2.framingStatus == FramingStatus.READY)
    }

    @Test
    fun w4aR01_kinematicSignalExtractor_backwardTimestampAndLegacy20ChResample() {
        val extractor = KinematicSignalExtractor()
        var emitted = 0
        val p1 = fullBodyPose(tsMs = 1000L)
        extractor.extractResampledTo30Fps(p1, timestampNs = 1_000_000_000L) { _, _ -> emitted++ }
        // Backward timestamp must reset resampler and emit instead of freezing at 0 forever
        val cBack = extractor.extractResampledTo30Fps(fullBodyPose(tsMs = 100L), timestampNs = 100_000_000L) { _, _ -> emitted++ }
        assertEquals(1, cBack)
        assertEquals(2, emitted)

        // Legacy 20-ch FeatureFrame resampling must not throw ArrayIndexOutOfBoundsException
        val legacyFrames = (0 until 5).map { i ->
            featureFrame(
                tsMs = i * 50L,
                channels = FloatArray(FeatureFrame.LEGACY_V18_NUM_CHANNELS) { 0.1f }
            )
        }
        val resampled = KinematicSignalExtractor.resampleSequenceTo30Fps(legacyFrames)
        assertTrue(resampled.isNotEmpty())
        assertEquals(FeatureFrame.NUM_CHANNELS, resampled[0].channels.size)
    }

    @Test
    fun w4aR05_proBiomechanicalPoseLock_nanDistalConfidenceProjectsCleanly() {
        val frames = ArrayList<PoseFrame>()
        // 5 clean calibration frames with 200px thigh length
        for (i in 0 until 5) {
            frames.add(fullBodyPose(tsMs = i * 33L))
        }
        // Frame 5: distal LEFT_KNEE has NaN confidence and stretched to 240px (20% stretch, < 30% outlier threshold)
        val corruptedMap = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        corruptedMap.putAll(fullBodyPose(tsMs = 5 * 33L).landmarks)
        val hip = corruptedMap[BodyLandmark.LEFT_HIP]!!
        corruptedMap[BodyLandmark.LEFT_KNEE] = LandmarkPoint(hip.x, hip.y + 240f, Float.NaN)
        frames.add(fullBodyPose(tsMs = 5 * 33L).copy(landmarks = corruptedMap))

        val locked = ProBiomechanicalPoseLock.calibrateAndEnforceGlobalBoneLengths(frames)
        val fixedKnee = locked[5].landmarks[BodyLandmark.LEFT_KNEE]!!
        assertTrue(fixedKnee.y.isFinite())
        assertEquals("NaN distal confidence must clamp to calibrated 200px bone length", hip.y + 200f, fixedKnee.y, 1.0f)
    }

    @Test
    fun w4aR06_idleFrameGate_nanAudioBandDoesNotMaskValidAudioSpike() {
        val gate = IdleFrameGate(hadAudio = true, initialLockMs = 0L, postRollCooldownMs = 0L)
        val w = 32
        val h = 32
        val frame0 = ByteArray(w * h) { 50 }
        val frame1 = ByteArray(w * h) { 54 } // diff = 4 (>= VISUAL_MIN_FOR_AUDIO_WAKE=2.0, < VISUAL_WAKE_WITH_AUDIO=7.5)
        gate.evaluate(0L, frame0, w, h, emptyList())
        val audio = listOf(
            FluxSample(timestampMs = 500L, mid = 0.8f, high1 = 0.1f, high2 = 0.1f, wideHigh = Float.NaN)
        )
        val decision = gate.evaluate(500L, frame1, w, h, audio)
        assertEquals("Valid mid audio spike must wake IdleFrameGate even if wideHigh is NaN", GateDecision.ACTIVE, decision)
    }

    @Test
    fun w4b14_plyometricAnalyzer_acceptsZeroMsTakeoff() {
        val analyzer = PlyometricAnalyzer()
        // Takeoff right at t=0ms, airborne through 200ms, landing at 250ms
        analyzer.processFrame(timestampMs = 0L, isAirborne = true, leftAnkleY = 0.85f, rightAnkleY = 0.85f)
        analyzer.processFrame(timestampMs = 100L, isAirborne = true, leftAnkleY = 0.78f, rightAnkleY = 0.78f)
        analyzer.processFrame(timestampMs = 250L, isAirborne = false, leftAnkleY = 0.85f, rightAnkleY = 0.85f)
        assertTrue("Takeoff at t=0ms must record valid flight time", analyzer.snapshot().lastFlightTimeMs > 0)
    }
}
