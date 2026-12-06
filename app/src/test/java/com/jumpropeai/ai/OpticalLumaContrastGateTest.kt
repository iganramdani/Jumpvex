package com.jumpropeai.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OpticalLumaContrastGateTest {

    @Test
    fun flagsLowLightDarkRoiAsUncertainAndBlocksFalsePasses() {
        val tracker = OpticalRopeTracker()
        val w = OpticalRopeTracker.ROI_W
        val h = OpticalRopeTracker.ROI_H
        val darkBg = ByteArray(w * h) { 13 }
        val darkNoise = ByteArray(w * h) { 13 }
        for (r in 10..12) {
            for (c in 0 until w) {
                darkNoise[r * w + c] = 35
            }
        }

        tracker.processSubToeLumaRoi(darkBg, timestampMs = 0L, isAirborne = false)
        val sig = tracker.processSubToeLumaRoi(darkNoise, timestampMs = 200L, isAirborne = true)

        assertTrue("50-lux dark ROI must be marked optical-uncertain", sig.isOpticalUncertain)
        assertFalse("Uncertain low-luma ROI must not confirm a rope pass", sig.ropePassConfirmed)
        assertEquals("Uncertain ROI must zero out horizontalMotionEnergy", 0f, sig.horizontalMotionEnergy, 1e-6f)
        assertEquals(0, sig.verifiedPassCount)
    }

    @Test
    fun flagsOverexposedGlareAndLowEdgeContrastAsUncertain() {
        val tracker = OpticalRopeTracker()
        val w = OpticalRopeTracker.ROI_W
        val h = OpticalRopeTracker.ROI_H

        // 1. Overexposed glare (meanLuma > 242)
        val glareBg = ByteArray(w * h) { 246.toByte() }
        val glareDiff = ByteArray(w * h) { 249.toByte() }
        for (r in 10..12) {
            for (c in 0 until w) {
                glareDiff[r * w + c] = 225.toByte()
            }
        }
        tracker.processSubToeLumaRoi(glareBg, timestampMs = 0L, isAirborne = false)
        val glareSig = tracker.processSubToeLumaRoi(glareDiff, timestampMs = 200L, isAirborne = true)
        assertTrue("Overexposed glare ROI must be marked optical-uncertain", glareSig.isOpticalUncertain)
        assertFalse(glareSig.ropePassConfirmed)
        assertEquals(0f, glareSig.horizontalMotionEnergy, 1e-6f)

        // 2. Normal mid-luma (110) but smeared low edge contrast (< 2.5)
        tracker.reset()
        val midBg = ByteArray(w * h) { 110.toByte() }
        val blurryDiff = ByteArray(w * h) { 110.toByte() }
        val ramp = intArrayOf(112, 115, 118, 121, 125, 128, 125, 121, 118, 115, 112)
        for (i in ramp.indices) {
            val r = 6 + i
            for (c in 0 until w) {
                blurryDiff[r * w + c] = ramp[i].toByte()
            }
        }
        tracker.processSubToeLumaRoi(midBg, timestampMs = 0L, isAirborne = false)
        val blurrySig = tracker.processSubToeLumaRoi(blurryDiff, timestampMs = 200L, isAirborne = true)
        assertTrue("Mid-luma smeared ROI with edgeContrast < 2.5 must be uncertain", blurrySig.isOpticalUncertain)
        assertTrue("Expected edgeContrast < 2.5, got ${blurrySig.roiEdgeContrast}", blurrySig.roiEdgeContrast < OpticalRopeTracker.MIN_VALID_EDGE_CONTRAST)
        assertFalse(blurrySig.ropePassConfirmed)
        assertEquals(0f, blurrySig.horizontalMotionEnergy, 1e-6f)
    }

    @Test
    fun confirmsWellLitHighContrastCablePassAsCertain() {
        val tracker = OpticalRopeTracker()
        val w = OpticalRopeTracker.ROI_W
        val h = OpticalRopeTracker.ROI_H
        val bg = ByteArray(w * h) { 80.toByte() }
        val cable = ByteArray(w * h) { 80.toByte() }
        for (r in 10..12) {
            for (c in 0 until w) {
                cable[r * w + c] = 220.toByte()
            }
        }

        tracker.processSubToeLumaRoi(bg, timestampMs = 0L, isAirborne = false)
        val sig = tracker.processSubToeLumaRoi(cable, timestampMs = 200L, isAirborne = true)

        assertFalse("High-contrast well-lit ROI must not be uncertain", sig.isOpticalUncertain)
        assertTrue("Expected roiMeanLuma in valid range, got ${sig.roiMeanLuma}", sig.roiMeanLuma in 22f..242f)
        assertTrue("Expected roiEdgeContrast >= 2.5, got ${sig.roiEdgeContrast}", sig.roiEdgeContrast >= OpticalRopeTracker.MIN_VALID_EDGE_CONTRAST)
        assertTrue("Well-lit crisp cable must be confirmed", sig.ropePassConfirmed)
        assertEquals(1, sig.verifiedPassCount)
    }
}
