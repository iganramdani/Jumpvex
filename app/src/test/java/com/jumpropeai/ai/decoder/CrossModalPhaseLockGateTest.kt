package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.IjrcSpeedSprintEngine
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.PhysicalScaleCalibrator
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.audio.FluxSample
import org.junit.Assert.assertEquals
import org.junit.Test
import java.util.EnumMap
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class CrossModalPhaseLockGateTest {

    private fun lockCalibrator(
        headToAnklePx: Float = 400f,
        pitchDeg: Double = 0.0,
        athleteHeightMm: Float = 1700f
    ): PhysicalScaleCalibrator {
        val calibrator = PhysicalScaleCalibrator()
        val rad = Math.toRadians(pitchDeg)
        calibrator.updateGravity(0f, (9.81 * cos(rad)).toFloat(), (9.81 * sin(rad)).toFloat())
        val startNs = 1_000_000_000L
        for (i in 0..30) {
            calibrator.observeStandingFrame(
                noseY = 100f,
                ankleMidY = 100f + headToAnklePx,
                imageHeightPx = 640,
                timestampNs = startNs + i * 33_333_333L,
                athleteHeightMm = athleteHeightMm
            )
        }
        return calibrator
    }

    private fun makeFeature(
        tsMs: Long,
        hipLiftPx: Float,
        leftAnkleLiftPx: Float,
        rightAnkleLiftPx: Float,
        torsoScalePx: Float = 120f,
        legScalePx: Float = 180f,
        whipFlux: Float = 0f,
        audioMadZ: Float = 0f,
        wristSpanNorm: Float = 1.0f,
        wristCrossXNorm: Float = 1.0f
    ): FeatureFrame {
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
        ch[0] = hipLiftPx / torsoScalePx
        ch[1] = hipLiftPx / torsoScalePx
        ch[2] = leftAnkleLiftPx / legScalePx
        ch[3] = rightAnkleLiftPx / legScalePx
        ch[4] = (rightAnkleLiftPx - leftAnkleLiftPx) / legScalePx
        ch[10] = wristSpanNorm
        ch[11] = wristCrossXNorm
        ch[13] = 0.8f
        ch[14] = torsoScalePx / 640f
        ch[15] = 0.95f
        ch[16] = whipFlux
        ch[17] = audioMadZ
        ch[18] = if (whipFlux > 1f) 1.5f else 0.1f
        return FeatureFrame(
            timestampMs = tsMs,
            channels = ch,
            torsoScalePx = torsoScalePx,
            legScalePx = legScalePx,
            meanDistalConf = 0.95f,
            hasWorld3D = true,
            isFrontFacing = true
        )
    }

    private fun makeTemporal(
        tsMs: Long,
        pJump: Float,
        pLeft: Float = pJump,
        pRight: Float = pJump,
        pActive: Float = 0.95f
    ): TemporalOutput {
        return TemporalOutput(
            timestampMs = tsMs,
            pJump = pJump,
            pLeftStep = pLeft,
            pRightStep = pRight,
            pActive = pActive,
            pTrip = 0.02f,
            armLogits = FloatArray(4),
            legLogits = FloatArray(7),
            ropeMultLogits = FloatArray(3)
        )
    }

    @Test
    fun standingRopeTwirlWithStrongAudioWhipAndWristCrossProducesZeroFalseJumps() {
        val calibrator = lockCalibrator(headToAnklePx = 400f, pitchDeg = 0.0) // ~3.70 mm/px
        val stdDecoder = StandardSkipDecoder(calibrator)
        val ijrcDecoder = IjrcSprintDecoder(targetDurationMs = 0L, scaleCalibrator = calibrator)

        val feats = ArrayList<FeatureFrame>(30)
        val temps = ArrayList<TemporalOutput>(30)
        var stdLiveJumps = 0
        var ijrcLiveSteps = 0

        for (i in 0 until 30) {
            val tsMs = i * 33L
            val isBurst = (i % 6 == 2)
            // Vertical lift stays <= 2.5 px (9.25 mm < 15.0 mm) while arms twirl & rope whips audio
            val tinyJitterPx = if (isBurst) 2.5f else 0.5f
            val feat = makeFeature(
                tsMs = tsMs,
                hipLiftPx = tinyJitterPx,
                leftAnkleLiftPx = tinyJitterPx,
                rightAnkleLiftPx = tinyJitterPx,
                whipFlux = if (isBurst) 2.0f else 0.1f,
                audioMadZ = if (isBurst) 3.5f else 0.0f,
                wristSpanNorm = 0.45f,
                wristCrossXNorm = -0.35f
            )
            val prob = if (isBurst) 0.90f else 0.15f
            val temp = makeTemporal(
                tsMs = tsMs,
                pJump = prob,
                pLeft = if ((i / 6) % 2 == 0) prob else 0.10f,
                pRight = if ((i / 6) % 2 == 1) prob else 0.10f
            )
            feats.add(feat)
            temps.add(temp)
            stdDecoder.processFrame(feat, temp)?.let { if (!it.isTrip) stdLiveJumps++ }
            ijrcDecoder.processFrame(feat, temp)?.let { if (!it.isTrip) ijrcLiveSteps++ }
        }

        assertEquals("StandardSkipDecoder live must emit 0 false jumps on standing rope twirl", 0, stdLiveJumps)
        assertEquals("IjrcSprintDecoder live must emit 0 false steps on standing rope twirl", 0, ijrcLiveSteps)
        assertEquals(
            "StandardSkipDecoder batch must emit 0 false jumps on standing rope twirl",
            0,
            stdDecoder.finalizeBatch(feats, temps).count { !it.isTrip }
        )
        assertEquals(
            "IjrcSprintDecoder batch must emit 0 false steps on standing rope twirl",
            0,
            ijrcDecoder.finalizeBatch(feats, temps).count { !it.isTrip }
        )
    }

    @Test
    fun clappingOrTripAudioBurstWithoutAnkleLiftIsRejectedAcrossAllDecoders() {
        val calibrator = lockCalibrator(headToAnklePx = 400f, pitchDeg = 0.0)
        val stdDecoder = StandardSkipDecoder(calibrator)
        val ijrcDecoder = IjrcSprintDecoder(targetDurationMs = 0L, scaleCalibrator = calibrator)

        var stdJumps = 0
        var ijrcSteps = 0
        for (i in 0 until 24) {
            val tsMs = i * 33L
            val isClap = (i % 5 == 2)
            // 1.35 px jitter = ~5.0 mm (< 15 mm) with massive 4.0 MAD clapping burst
            val feat = makeFeature(
                tsMs = tsMs,
                hipLiftPx = 1.35f,
                leftAnkleLiftPx = 1.35f,
                rightAnkleLiftPx = 1.35f,
                whipFlux = if (isClap) 3.2f else 0.05f,
                audioMadZ = if (isClap) 4.0f else 0.0f
            )
            val temp = makeTemporal(tsMs, pJump = if (isClap) 0.85f else 0.10f)
            stdDecoder.processFrame(feat, temp)?.let { if (!it.isTrip) stdJumps++ }
            ijrcDecoder.processFrame(feat, temp)?.let { if (!it.isTrip) ijrcSteps++ }
        }
        assertEquals("Clapping with stationary feet must count 0 in StandardSkipDecoder", 0, stdJumps)
        assertEquals("Clapping with stationary feet must count 0 in IjrcSprintDecoder", 0, ijrcSteps)

        // Verify IjrcSpeedSprintEngine also rejects audio-only bursts with < 15 mm ankle lift
        val poses = ArrayList<PoseFrame>(90)
        for (i in 0 until 90) {
            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            map[BodyLandmark.LEFT_SHOULDER] = LandmarkPoint(410f, 420f, 0.98f)
            map[BodyLandmark.RIGHT_SHOULDER] = LandmarkPoint(420f, 425f, 0.95f)
            map[BodyLandmark.LEFT_HIP] = LandmarkPoint(340f, 560f, 0.98f)
            map[BodyLandmark.RIGHT_HIP] = LandmarkPoint(350f, 565f, 0.95f)
            map[BodyLandmark.LEFT_KNEE] = LandmarkPoint(370f, 740f, 0.96f)
            map[BodyLandmark.RIGHT_KNEE] = LandmarkPoint(370f, 740f, 0.96f)
            // Tiny 1.5 px jitter (~3.5 mm < 15 mm)
            val jitter = if (i % 2 == 0) 0.75f else -0.75f
            map[BodyLandmark.LEFT_ANKLE] = LandmarkPoint(355f, 920f + jitter, 0.94f)
            map[BodyLandmark.RIGHT_ANKLE] = LandmarkPoint(355f, 920f - jitter, 0.94f)
            poses.add(PoseFrame(map, i * 33L, 720, 1280, false))
        }
        val audio = List(600) { idx ->
            val burst = (idx % 30 == 10)
            FluxSample(
                timestampMs = idx * 5L,
                mid = if (burst) 3.0f else 0.05f,
                high1 = if (burst) 2.5f else 0.05f,
                high2 = if (burst) 3.0f else 0.05f,
                wideHigh = if (burst) 3.5f else 0.05f,
                bass = 0.05f,
                tonalBuzzer = 0.05f
            )
        }
        val summary = IjrcSpeedSprintEngine().analyzeOfflineSession(
            poseFrames = poses,
            audioFlux200Hz = audio,
            forceCompetitionMode = true,
            scaleCalibrator = lockCalibrator(headToAnklePx = 820f, pitchDeg = 0.0)
        )
        assertEquals("IjrcSpeedSprintEngine must count 0 steps when ankle lift < 15 mm", 0, summary.totalAlternatingSteps)
    }

    @Test
    fun enforces100msPhysicalRefractoryCeilingAt600Spm() {
        val calibrator = lockCalibrator(headToAnklePx = 400f, pitchDeg = 0.0)

        fun runPeakPair(spacingMs: Long): Int {
            val decoder = IjrcSprintDecoder(targetDurationMs = 0L, scaleCalibrator = calibrator)
            // Peak 1 at t=1000ms, Peak 2 at t=1000ms+spacingMs, both with strong 12px (~44mm >= 15mm) ankle lift
            val seq = listOf(
                Triple(970L, 0.1f, 0.6f),
                Triple(1000L, 0.92f, 0.6f),
                Triple(1020L, 0.1f, 0.6f),
                Triple(1000L + spacingMs - 15L, 0.1f, -0.6f),
                Triple(1000L + spacingMs, 0.92f, -0.6f),
                Triple(1000L + spacingMs + 20L, 0.1f, -0.6f)
            )
            var count = 0
            for ((ts, prob, bias) in seq) {
                val liftPx = if (prob > 0.5f) 12.0f else 2.0f
                val feat = makeFeature(
                    tsMs = ts,
                    hipLiftPx = liftPx * 0.5f,
                    leftAnkleLiftPx = if (bias < 0f) liftPx else 0f,
                    rightAnkleLiftPx = if (bias >= 0f) liftPx else 0f,
                    whipFlux = if (prob > 0.5f) 2.5f else 0.1f,
                    audioMadZ = if (prob > 0.5f) 3.0f else 0.0f
                ).also {
                    it.channels[4] = bias
                    it.channels[7] = bias
                }
                val temp = makeTemporal(
                    tsMs = ts,
                    pJump = prob,
                    pLeft = if (bias < 0f) prob else 0.1f,
                    pRight = if (bias >= 0f) prob else 0.1f
                )
                decoder.processFrame(feat, temp)?.let { if (!it.isTrip) count++ }
            }
            return count
        }

        assertEquals("96ms spacing (625 SPM > 600 SPM ceiling) must reject second pulse", 1, runPeakPair(96L))
        assertEquals("105ms spacing (571 SPM <= 600 SPM ceiling) must accept both pulses", 2, runPeakPair(105L))
    }

    @Test
    fun pitchCompensatedCalibratedLiftEnforces15MmThresholdAccurately() {
        // 30-degree camera pitch -> 1/cos(30) = 1.1547x factor; headToAnklePx=400 -> mmPerPixel = 3.6975 * 1.1547 = 4.2695 mm/px
        val calibrator = lockCalibrator(headToAnklePx = 400f, pitchDeg = 30.0)

        fun countSingleJump(rawLiftPx: Float): Int {
            val decoder = StandardSkipDecoder(calibrator)
            val probs = floatArrayOf(0.10f, 0.55f, 0.90f, 0.45f, 0.10f)
            var jumps = 0
            for (i in probs.indices) {
                val tsMs = i * 33L
                val lift = if (i in 1..3) rawLiftPx else 0f
                val feat = makeFeature(
                    tsMs = tsMs,
                    hipLiftPx = lift,
                    leftAnkleLiftPx = lift,
                    rightAnkleLiftPx = lift,
                    whipFlux = 1.8f,
                    audioMadZ = 2.5f
                )
                val temp = makeTemporal(tsMs, pJump = probs[i])
                decoder.processFrame(feat, temp)?.let { if (!it.isTrip) jumps++ }
            }
            return jumps
        }

        // 2.9 px * 4.2695 = 12.38 mm (< 15.0 mm) -> must reject
        assertEquals("1.24 cm compensated lift (< 1.5 cm) must be rejected", 0, countSingleJump(2.9f))
        // 3.6 px uncompensated = 13.31 mm (< 15 mm), but 30-deg pitch compensated = 15.37 mm (>= 15.0 mm) -> must accept!
        assertEquals("1.54 cm pitch-compensated lift (>= 1.5 cm) must be accepted", 1, countSingleJump(3.6f))
    }
}
