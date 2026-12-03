package com.jumpropeai.ai.signal

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class PhysicalScaleCalibratorTest {

    @Test
    fun gravityPitchCompensatesVerticalProjectionAndClampsExtremeTilt() {
        val calibrator = PhysicalScaleCalibrator()

        // Upright phone (0 deg tilt): gx=0, gy=9.81, gz=0 -> 1/cos(0) = 1.0
        calibrator.updateGravity(0f, 9.81f, 0f)
        assertEquals(1.0f, calibrator.pitchCompensationFactor, 1e-3f)

        // Tilted 30 degrees back: gy = g*cos(30), gz = g*sin(30) -> 1/cos(30) ≈ 1.1547
        val rad30 = Math.toRadians(30.0)
        calibrator.updateGravity(0f, (9.81 * cos(rad30)).toFloat(), (9.81 * sin(rad30)).toFloat())
        assertEquals(1.1547f, calibrator.pitchCompensationFactor, 1e-2f)

        // Extreme 85 degree tilt must clamp at 45 deg (<= 1.415f) to prevent explosion
        val rad85 = Math.toRadians(85.0)
        calibrator.updateGravity(0f, (9.81 * cos(rad85)).toFloat(), (9.81 * sin(rad85)).toFloat())
        assertTrue(calibrator.pitchCompensationFactor <= 1.42f)
        assertTrue(calibrator.pitchCompensationFactor.isFinite())
    }

    @Test
    fun locksPixelToMmScaleAfterOneSecondStandingCalibration() {
        val calibrator = PhysicalScaleCalibrator()
        calibrator.updateGravity(0f, 9.81f, 0f)

        // Athlete 1700 mm tall -> nose-to-ankle ≈ 1700 * 0.87 = 1479 mm
        // Standing noseY = 120 px, ankleMidY = 520 px -> headToAnklePx = 400 px (in 640px frame = 62.5%)
        val startNs = 1_000_000_000L
        for (i in 0..30) {
            calibrator.observeStandingFrame(
                noseY = 120f,
                ankleMidY = 520f,
                imageHeightPx = 640,
                timestampNs = startNs + i * 33_333_333L,
                athleteHeightMm = 1700f
            )
        }

        assertTrue("Calibrator should lock after 1s of standing frames", calibrator.isLocked)
        assertNull("62.5% body height should not trigger framing warning", calibrator.framingWarning)
        // 1479 mm / 400 px = 3.6975 mm/px -> 100 px jump = ~369.75 mm
        assertEquals(369.75f, calibrator.pixelsToMm(100f), 1.0f)
    }

    @Test
    fun triggersFramingWarningWhenBodyBoundingBoxBelow35Percent() {
        val calibrator = PhysicalScaleCalibrator()
        // noseY = 300, ankleMidY = 500 -> 200 px / 640 px = 31.25% (< 35%)
        calibrator.observeStandingFrame(
            noseY = 300f,
            ankleMidY = 500f,
            imageHeightPx = 640,
            timestampNs = 1_000_000_000L
        )
        assertEquals(
            PhysicalScaleCalibrator.FRAMING_WARNING_TEXT,
            calibrator.framingWarning
        )
        assertFalse(calibrator.isLocked)
    }
}
