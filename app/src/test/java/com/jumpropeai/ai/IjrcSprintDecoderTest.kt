package com.jumpropeai.ai

import com.jumpropeai.ai.decoder.IjrcSprintDecoder
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit tests for AI Engine v18 `IjrcSprintDecoder`:
 * - 30s & 180s buzzer windows (removing v17's hardcoded 30s-only limit)
 * - 500+ SPM burst cadence (`95 ms` alternating refractory)
 * - 40-75 ms whip-vs-slap acoustic doublet clustering (preventing double-counting)
 * - Degraded-audio SNR < 6 dB flagging (`AUDIO_DEGRADED_NYQUIST_RISK`)
 * - Explicit right-foot parity attribution + trip reset
 */
class IjrcSprintDecoderTest {

    private fun syntheticFrame(tsMs: Long, audioZ: Float, rightBias: Float, optE: Float = 1.5f): Pair<FeatureFrame, TemporalOutput> {
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
        ch[4] = rightBias
        ch[7] = rightBias
        ch[17] = audioZ
        ch[18] = optE
        val f = FeatureFrame(tsMs, ch, 120f, 140f, 0.9f, true, true)
        val pRight = if (rightBias >= 0f) 0.85f else 0.10f
        val pLeft = if (rightBias < 0f) 0.85f else 0.10f
        val t = TemporalOutput(tsMs, 0.8f, pLeft, pRight, 0.95f, 0.02f, FloatArray(4), FloatArray(7), FloatArray(3))
        return f to t
    }

    @Test
    fun supports180sEnduranceAnd520SpmBurstsWithoutRefractoryClipping() {
        val decoder = IjrcSprintDecoder(targetDurationMs = 180_000L)
        decoder.lockBuzzerStart(1_000L)
        // Simulate 10 alternating steps at 115 ms spacing (~521 SPM) well past 30s (at t = 90s)
        var t = 90_000L
        var counted = 0
        for (step in 0 until 10) {
            val bias = if (step % 2 == 0) 0.6f else -0.6f
            // Rising -> Peak -> Falling 3-frame pulse
            val (f0, o0) = syntheticFrame(t - 20L, 0.2f, bias, 0.2f)
            val (f1, o1) = syntheticFrame(t, 2.8f, bias, 2.2f)
            val (f2, o2) = syntheticFrame(t + 20L, 0.1f, bias, 0.1f)
            if (decoder.processFrame(f0, o0.copy(pLeftStep = 0.1f, pRightStep = 0.1f)) != null) counted++
            if (decoder.processFrame(f1, o1) != null) counted++
            if (decoder.processFrame(f2, o2.copy(pLeftStep = 0.1f, pRightStep = 0.1f)) != null) counted++
            t += 115L
        }
        assertEquals("Should count all 10 elite 521 SPM steps at t=90s without clipping", 10, counted)
        assertEquals("Right-foot judge score should be exactly 5", 5, decoder.rightFootCount)
    }

    @Test
    fun clustersWhipAndSlapDoubletsWithin75ms() {
        val decoder = IjrcSprintDecoder(targetDurationMs = 30_000L)
        // First step at t=1000 ms, then an acoustic doublet 55 ms later at t=1055 ms
        val seq = listOf(
            syntheticFrame(980L, 0.1f, 0.6f, 0.1f).let { it.first to it.second.copy(pRightStep = 0.1f) },
            syntheticFrame(1000L, 3.0f, 0.6f, 2.0f),
            syntheticFrame(1020L, 0.1f, 0.6f, 0.1f).let { it.first to it.second.copy(pRightStep = 0.1f) },
            syntheticFrame(1055L, 2.8f, 0.6f, 1.8f),
            syntheticFrame(1075L, 0.1f, 0.6f, 0.1f).let { it.first to it.second.copy(pRightStep = 0.1f) }
        )
        var events = 0
        for ((f, o) in seq) {
            if (decoder.processFrame(f, o) != null) events++
        }
        assertEquals("Whip+slap doublet 55ms apart must merge into 1 step", 1, events)
    }

    @Test
    fun flagsDegradedAudioWhenAmbientSnrBelow6Db() {
        val decoder = IjrcSprintDecoder(targetDurationMs = 30_000L)
        decoder.updateAmbientSnr(3.2f)
        assertTrue(decoder.audioDegradedNyquistRisk)
        decoder.updateAmbientSnr(11.5f)
        assertFalse(decoder.audioDegradedNyquistRisk)
    }
}
