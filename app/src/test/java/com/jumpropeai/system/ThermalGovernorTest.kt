package com.jumpropeai.system

import org.junit.Assert.*
import org.junit.Test

class ThermalGovernorTest {
    @Test fun thermalTierReducesOnlySecondaryRenderCadence() {
        assertEquals(33.333f, ThermalTier.WARM.aiInferenceGridMs, .001f)
        assertEquals(33.333f, ThermalTier.HOT.aiInferenceGridMs, .001f)
        assertFalse(ThermalTier.WARM.shouldRenderSecondaryCanvas(33, 1))
        assertTrue(ThermalTier.WARM.shouldRenderSecondaryCanvas(68, 1))
        assertFalse(ThermalTier.HOT.shouldRenderSecondaryCanvas(68, 1))
        assertTrue(ThermalTier.HOT.shouldRenderSecondaryCanvas(101, 1))
    }
}
