package com.jumpropeai.system

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Ui02ThermalAndFormCoachTest {

    @Test
    fun `thermal governor throttles secondary canvas to 10-15 Hz on MODERATE-SEVERE while locking AI grid at 33_3ms`() {
        val cool = ThermalTier.COOL
        val warm = ThermalTier.WARM
        val hot = ThermalTier.HOT

        // AI temporal grid MUST remain locked at 33.3 ms across all thermal tiers (zero dynamic AI frame-skipping)
        assertEquals(33.333f, cool.aiInferenceGridMs, 0.05f)
        assertEquals(33.333f, warm.aiInferenceGridMs, 0.05f)
        assertEquals(33.333f, hot.aiInferenceGridMs, 0.05f)

        // Secondary canvas throttled to 10-15 Hz on WARM (MODERATE) and HOT (SEVERE)
        assertTrue("WARM secondary render Hz must be in 10..15", warm.secondaryRenderHz in 10..15)
        assertTrue("HOT secondary render Hz must be in 10..15", hot.secondaryRenderHz in 10..15)

        // Gate check: at WARM (15 Hz -> ~66ms), 33ms delta is skipped, 70ms delta renders
        assertFalse(warm.shouldRenderSecondaryCanvas(nowMs = 1_033L, lastRenderMs = 1_000L))
        assertTrue(warm.shouldRenderSecondaryCanvas(nowMs = 1_070L, lastRenderMs = 1_000L))
    }

    @Test
    fun `audio form coach enforces 15-20s cooldown and triggers on bilateral asymmetry`() {
        val coach = AudioFormCoach(cooldownMs = 18_000L)

        // Healthy symmetry -> no cue
        assertNull(coach.evaluate(nowMs = 1_000L, ankleAsymmetryPct = 4f, wristAsymmetryPct = 5f))

        // High wrist asymmetry -> emits cue
        val firstCue = coach.evaluate(nowMs = 2_000L, ankleAsymmetryPct = 4f, wristAsymmetryPct = 24f)
        assertNotNull(firstCue)

        // Within 18s cooldown -> suppressed (no TTS spam)
        assertNull(coach.evaluate(nowMs = 10_000L, ankleAsymmetryPct = 28f, wristAsymmetryPct = 25f))
        assertNull(coach.evaluate(nowMs = 19_999L, ankleAsymmetryPct = 28f, wristAsymmetryPct = 25f))

        // After cooldown expires -> emits ankle asymmetry cue
        val secondCue = coach.evaluate(nowMs = 20_500L, ankleAsymmetryPct = 28f, wristAsymmetryPct = 5f)
        assertNotNull(secondCue)

        // NaN guard
        assertNull(coach.evaluate(nowMs = 50_000L, ankleAsymmetryPct = Float.NaN, wristAsymmetryPct = Float.NaN))
    }
}
