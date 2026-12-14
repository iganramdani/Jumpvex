package com.jumpropeai.ui

import com.jumpropeai.ui.shared.SkeletonStyleRenderer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Deterministic unit tests for Broadcast Sports HUD kinetic curves
 * (Landing Shockwave progress & Jump/Trick Scorebug spring-pop scale).
 */
class BroadcastHudEffectsTest {

    @Test
    fun landingShockwaveProgressIsInactiveOutsideWindow() {
        assertEquals(-1f, SkeletonStyleRenderer.computeLandingShockwaveProgress(-1L), 1e-6f)
        assertEquals(
            -1f,
            SkeletonStyleRenderer.computeLandingShockwaveProgress(
                SkeletonStyleRenderer.LANDING_WAVE_DURATION_MS + 1L
            ),
            1e-6f
        )
    }

    @Test
    fun landingShockwaveProgressIsMonotonicCubicEaseOut() {
        val p0 = SkeletonStyleRenderer.computeLandingShockwaveProgress(0L)
        val pHalf = SkeletonStyleRenderer.computeLandingShockwaveProgress(
            SkeletonStyleRenderer.LANDING_WAVE_DURATION_MS / 2L
        )
        val pEnd = SkeletonStyleRenderer.computeLandingShockwaveProgress(
            SkeletonStyleRenderer.LANDING_WAVE_DURATION_MS
        )

        assertEquals(0f, p0, 1e-5f)
        assertTrue("Expected cubic ease-out midpoint > 0.75, got $pHalf", pHalf > 0.75f && pHalf < 0.95f)
        assertEquals(1f, pEnd, 1e-5f)
    }

    @Test
    fun broadcastPopScalePeaksSmoothlyAndSettlesToUnity() {
        val atNegative = SkeletonStyleRenderer.computeBroadcastPopScale(-10L)
        val atZero = SkeletonStyleRenderer.computeBroadcastPopScale(0L)
        val atEarlyPeak = SkeletonStyleRenderer.computeBroadcastPopScale(65L)
        val atLateDecay = SkeletonStyleRenderer.computeBroadcastPopScale(180L)
        val atEnd = SkeletonStyleRenderer.computeBroadcastPopScale(
            SkeletonStyleRenderer.BROADCAST_POP_DURATION_MS
        )

        assertEquals(1f, atNegative, 1e-5f)
        assertEquals(1f, atZero, 1e-5f)
        assertTrue("Expected visible spring overshoot (> 1.06), got $atEarlyPeak", atEarlyPeak > 1.06f)
        assertTrue("Expected bounded overshoot (<= 1.22), got $atEarlyPeak", atEarlyPeak <= 1.22f)
        assertTrue("Expected decay after peak ($atLateDecay < $atEarlyPeak)", atLateDecay < atEarlyPeak)
        assertEquals(1f, atEnd, 1e-5f)
    }
}
