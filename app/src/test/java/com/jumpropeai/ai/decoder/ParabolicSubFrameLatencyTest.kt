package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.audio.FluxSample
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class ParabolicSubFrameLatencyTest {

    private fun makeJumpFeature(tsMs: Long, liftScale: Float = 0.25f): FeatureFrame {
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
        ch[0] = liftScale
        ch[2] = liftScale
        ch[3] = liftScale
        ch[17] = 2.0f
        ch[18] = 1.4f
        return FeatureFrame(
            timestampMs = tsMs,
            channels = ch,
            torsoScalePx = 120f,
            legScalePx = 180f,
            meanDistalConf = 0.95f,
            hasWorld3D = true,
            isFrontFacing = true
        )
    }

    private fun makeTemporal(tsMs: Long, pJump: Float): TemporalOutput {
        return TemporalOutput(
            timestampMs = tsMs,
            pJump = pJump,
            pLeftStep = pJump,
            pRightStep = pJump,
            pActive = 1.0f,
            pTrip = 0.01f,
            armLogits = FloatArray(4),
            legLogits = FloatArray(7),
            ropeMultLogits = FloatArray(3)
        )
    }

    @Test
    fun refinesAsymmetric30FpsPeakTimestampsSubFrameInStandardAndIjrcDecoders() {
        // Asymmetric 30 FPS curve around t=1000 ms: (0.30, 0.90, 0.70)
        // delta = 0.5 * (0.30 - 0.70) / (0.30 - 1.80 + 0.70) = -0.20 / -0.80 = +0.25 frame
        // Expected sub-frame timestamp: 1000 + 0.25 * 33.3333 = 1008.3333 ms
        val ts = longArrayOf(933L, 967L, 1000L, 1033L, 1067L)
        val probs = floatArrayOf(0.10f, 0.30f, 0.90f, 0.70f, 0.10f)

        val stdDecoder = StandardSkipDecoder()
        val stdEvents = ArrayList<DecodedEvent>()
        for (i in ts.indices) {
            val ev = stdDecoder.processFrame(makeJumpFeature(ts[i]), makeTemporal(ts[i], probs[i]))
            if (ev != null) stdEvents.add(ev)
        }
        assertEquals(1, stdEvents.size)
        val stdSubMs = stdEvents[0].subFrameTimestampMs
        assertTrue(
            "StandardSkipDecoder must shift subFrameTimestampMs into (1006..1012) ms, got $stdSubMs",
            stdSubMs in 1006.0..1012.0
        )
        assertEquals(1008.33, stdSubMs, 0.5)

        val ijrcDecoder = IjrcSprintDecoder(targetDurationMs = 0L)
        var ijrcEv: DecodedEvent? = null
        // Feed asymmetric step probabilities (no audio/opt boosts so neuralStep dominates cleanly)
        for (i in ts.indices) {
            val f = makeJumpFeature(ts[i]).also {
                it.channels[17] = 0f
                it.channels[18] = 0f
            }
            val ev = ijrcDecoder.processFrame(f, makeTemporal(ts[i], probs[i]))
            if (ev != null) ijrcEv = ev
        }
        assertNotNull("IjrcSprintDecoder must emit decoded step event", ijrcEv)
        val ijrcSubMs = ijrcEv!!.subFrameTimestampMs
        assertTrue(
            "IjrcSprintDecoder must shift subFrameTimestampMs into (1006..1012) ms, got $ijrcSubMs",
            ijrcSubMs in 1006.0..1012.0
        )
    }

    @Test
    fun recoversSubMillisecondRopeToLandingLatencyFrom200HzAudioAnd30FpsAnkleValley() {
        // True physical event:
        // Rope passes beneath feet at t_rope = 1012.5 ms (exact midpoint between 1010ms & 1015ms @ 200Hz)
        // Athlete lands at ankle Y peak (valley) at t_land = 1040.0 ms (between 30 FPS frames 1033ms & 1067ms)
        val poses = ArrayList<PoseFrame>()
        val trueLandMs = 1040.0
        for (k in 0..45) {
            val tMs = 500L + k * 33L // 500 .. 1985 ms (includes frame 1028ms -> 1061ms -> wait: pick clean grid)
            val dt = tMs.toDouble() - trueLandMs
            // Smooth parabolic landing trajectory in image Y (higher Y = closer to floor)
            val ankleY = (500.0 - 0.015 * dt * dt).toFloat().coerceAtLeast(380f)
            poses.add(
                PoseFrame(
                    landmarks = mapOf(
                        BodyLandmark.LEFT_ANKLE to LandmarkPoint(200f, ankleY, 0.95f),
                        BodyLandmark.RIGHT_ANKLE to LandmarkPoint(240f, ankleY, 0.95f)
                    ),
                    timestampMs = tMs,
                    imageWidth = 480,
                    imageHeight = 640,
                    isMirrored = false
                )
            )
        }

        val flux200Hz = ArrayList<FluxSample>()
        val trueRopeMs = 1012.5
        for (j in 0..400) {
            val tMs = j * 5L
            val dt = tMs.toDouble() - trueRopeMs
            val e = (2.0 - 0.03 * dt * dt).toFloat().coerceAtLeast(0f)
            flux200Hz.add(
                FluxSample(
                    timestampMs = tMs,
                    mid = 0.1f,
                    high1 = 0.1f,
                    high2 = e,
                    wideHigh = e,
                    whooshHigh = e,
                    coincidentJumpEnergy = e
                )
            )
        }

        val summary = RopeToLandingEstimator.computeLatencies(
            poses = poses,
            audioFlux200Hz = flux200Hz,
            jumpTimestampsMs = listOf(1025.0)
        )
        assertEquals("Expected 1 valid rope-to-landing pair", 1, summary.validPairs)
        val expectedMs = (trueLandMs - trueRopeMs).toFloat() // 27.5 ms
        assertTrue(
            "Expected latency within ±3.0 ms of $expectedMs ms, got ${summary.meanLatencyMs} ms",
            abs(summary.meanLatencyMs - expectedMs) <= 3.0f
        )
        assertEquals(summary.meanLatencyMs, summary.medianLatencyMs, 1e-4f)
    }

    @Test
    fun guardsMissingAudioAndFlatPlateauWithoutNaNOrCrash() {
        val poses = listOf(
            PoseFrame(emptyMap(), 1000L, 480, 640, false),
            PoseFrame(emptyMap(), 1033L, 480, 640, false),
            PoseFrame(emptyMap(), 1067L, 480, 640, false)
        )
        val summary = RopeToLandingEstimator.computeLatencies(
            poses = poses,
            audioFlux200Hz = emptyList(),
            jumpTimestampsMs = listOf(1033.0)
        )
        assertEquals(0, summary.validPairs)
        assertTrue(summary.meanLatencyMs.isNaN())
        assertTrue(summary.medianLatencyMs.isNaN())
        assertEquals(0, summary.perJumpLatencyMs.size)
    }
}
