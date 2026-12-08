package com.jumpropeai.camera

import org.junit.Assert.*
import org.junit.Test

class Camera2PolicyTest {
    @Test fun legacyAlwaysFallsBackToAutoAe() {
        val result = Camera2Policy.choose(2, true, true, intArrayOf(30, 30, 60, 60), -6, 6, 1, 3, 1_000_000L, 30_000_000L)
        assertNull(result.fps)
        assertNull(result.evSteps)
    }

    @Test fun missingExactSixtyFallsBackToSupportedRange() {
        val result = Camera2Policy.choose(1, true, false, intArrayOf(24, 30, 30, 30), -6, 6, 1, 3, null, null)
        assertEquals(30, result.fps?.first)
        assertEquals(30, result.fps?.second)
    }

    @Test fun invalidExposureRangeKeepsAutoAe() {
        val result = Camera2Policy.choose(1, false, true, intArrayOf(30, 30), 4, -4, 1, 3, null, null)
        assertNull(result.evSteps)
        assertNull(result.shutterNs)
    }

    @Test fun lowLightShutterIsClampedToOneHundredthSecond() {
        val result = Camera2Policy.choose(1, false, true, intArrayOf(30, 30), -6, 6, 1, 3, 1_000_000L, 30_000_000L)
        assertTrue(result.shutterNs == null || result.shutterNs!! <= 10_000_000L)
        assertEquals(-6, result.evSteps)
    }

    @Test fun exactSixtyIsUsedForSprint() {
        val result = Camera2Policy.choose(1, true, false, intArrayOf(30, 30, 60, 60), -6, 6, 1, 3, null, null)
        assertEquals(60, result.fps?.first)
        assertEquals(60, result.fps?.second)
    }
}
