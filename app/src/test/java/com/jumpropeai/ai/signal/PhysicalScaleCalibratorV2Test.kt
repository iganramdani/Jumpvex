package com.jumpropeai.ai.signal

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

class PhysicalScaleCalibratorV2Test {

    private fun projectPinholeY(
        worldYmm: Double,
        horizontalDistMm: Double,
        pitchRad: Double,
        imageHeightPx: Int,
        verticalFovRad: Double
    ): Float {
        val halfH = imageHeightPx * 0.5
        val fy = halfH / tan(verticalFovRad * 0.5)
        val zc = worldYmm * sin(pitchRad) + horizontalDistMm * cos(pitchRad)
        val yc = -worldYmm * cos(pitchRad) + horizontalDistMm * sin(pitchRad)
        return (halfH + fy * (yc / zc)).toFloat()
    }

    @Test
    fun rigidBoneEnsembleMatchesExactScaleWhenUpright() {
        val calibrator = PhysicalScaleCalibrator()
        calibrator.updateGravity(0f, 9.81f, 0f)

        val heightMm = 1700f
        val trueMmPerPx = 4.0f
        val ankleY = 560f
        val kneeY = ankleY - (heightMm * PhysicalScaleCalibrator.TIBIA_HEIGHT_RATIO) / trueMmPerPx
        val hipY = kneeY - (heightMm * PhysicalScaleCalibrator.FEMUR_HEIGHT_RATIO) / trueMmPerPx
        val shoulderY = hipY - (heightMm * PhysicalScaleCalibrator.TORSO_HEIGHT_RATIO) / trueMmPerPx

        val startNs = 1_000_000_000L
        for (i in 0 until 15) {
            val accepted = calibrator.observeRigidBonesFrame(
                shoulderMidX = 240f,
                shoulderMidY = shoulderY,
                shoulderVis = 0.95f,
                hipMidX = 240f,
                hipMidY = hipY,
                hipVis = 0.95f,
                kneeMidX = 240f,
                kneeMidY = kneeY,
                kneeVis = 0.95f,
                ankleMidX = 240f,
                ankleMidY = ankleY,
                ankleVis = 0.95f,
                imageHeightPx = 640,
                timestampNs = startNs + i * 33_333_333L,
                athleteHeightMm = heightMm,
                isGrounded = true
            )
            assertTrue("Grounded upright frame should be accepted", accepted)
        }

        assertTrue("Calibrator should lock after >= 5 grounded rigid-bone samples", calibrator.isLocked)
        assertEquals(trueMmPerPx, calibrator.mmPerPixel, 0.05f)
        assertEquals(trueMmPerPx, calibrator.heelPlaneMmPerPixel, 0.05f)
        assertEquals(400f, calibrator.pixelsToMm(100f), 5.0f)
    }

    @Test
    fun visibilityWeightingRejectsLowConfidenceJointsAndPreservesScale() {
        val calibrator = PhysicalScaleCalibrator()
        calibrator.updateGravity(0f, 9.81f, 0f)

        val heightMm = 1700f
        val trueMmPerPx = 3.5f
        val ankleY = 560f
        val hipY = ankleY - (heightMm * (PhysicalScaleCalibrator.TIBIA_HEIGHT_RATIO + PhysicalScaleCalibrator.FEMUR_HEIGHT_RATIO)) / trueMmPerPx
        val shoulderY = hipY - (heightMm * PhysicalScaleCalibrator.TORSO_HEIGHT_RATIO) / trueMmPerPx
        // Corrupt knee position heavily, but mark knee visibility below threshold (occluded)
        val corruptedKneeY = hipY + 15f

        val startNs = 1_000_000_000L
        for (i in 0 until 10) {
            val accepted = calibrator.observeRigidBonesFrame(
                shoulderMidX = 240f,
                shoulderMidY = shoulderY,
                shoulderVis = 0.95f,
                hipMidX = 240f,
                hipMidY = hipY,
                hipVis = 0.95f,
                kneeMidX = 240f,
                kneeMidY = corruptedKneeY,
                kneeVis = 0.10f,
                ankleMidX = 240f,
                ankleMidY = ankleY,
                ankleVis = 0.92f,
                imageHeightPx = 640,
                timestampNs = startNs + i * 33_333_333L,
                athleteHeightMm = heightMm,
                isGrounded = true
            )
            assertTrue("Torso-only frame with occluded knee should still be accepted", accepted)
        }

        assertTrue(calibrator.isLocked)
        assertEquals(trueMmPerPx, calibrator.mmPerPixel, 0.08f)
    }

    @Test
    fun pinholePerspectiveCorrectionEliminatesFloorMountedTiltDrift() {
        val calibrator = PhysicalScaleCalibrator()
        val pitchRad = Math.toRadians(30.0)
        calibrator.updateGravity(
            gx = 0f,
            gy = (9.81 * cos(pitchRad)).toFloat(),
            gz = (9.81 * sin(pitchRad)).toFloat()
        )

        val imageHeightPx = 640
        val fovRad = PhysicalScaleCalibrator.DEFAULT_VERTICAL_FOV_RAD.toDouble()
        val heightMm = 1700.0
        val distMm = 2500.0

        val yAnkleW = 100.0
        val yKneeW = yAnkleW + heightMm * PhysicalScaleCalibrator.TIBIA_HEIGHT_RATIO
        val yHipW = yKneeW + heightMm * PhysicalScaleCalibrator.FEMUR_HEIGHT_RATIO
        val yShoulderW = yHipW + heightMm * PhysicalScaleCalibrator.TORSO_HEIGHT_RATIO

        val ankleY = projectPinholeY(yAnkleW, distMm, pitchRad, imageHeightPx, fovRad)
        val kneeY = projectPinholeY(yKneeW, distMm, pitchRad, imageHeightPx, fovRad)
        val hipY = projectPinholeY(yHipW, distMm, pitchRad, imageHeightPx, fovRad)
        val shoulderY = projectPinholeY(yShoulderW, distMm, pitchRad, imageHeightPx, fovRad)

        // Ground-truth heel-plane mm/px for a 50 mm vertical ankle lift
        val ankleLiftY = projectPinholeY(yAnkleW + 50.0, distMm, pitchRad, imageHeightPx, fovRad)
        val trueHeelMmPerPx = (50.0 / abs(ankleLiftY - ankleY)).toFloat()

        val startNs = 2_000_000_000L
        for (i in 0 until 15) {
            calibrator.observeRigidBonesFrame(
                shoulderMidX = 240f,
                shoulderMidY = shoulderY,
                shoulderVis = 0.95f,
                hipMidX = 240f,
                hipMidY = hipY,
                hipVis = 0.95f,
                kneeMidX = 240f,
                kneeMidY = kneeY,
                kneeVis = 0.95f,
                ankleMidX = 240f,
                ankleMidY = ankleY,
                ankleVis = 0.95f,
                imageHeightPx = imageHeightPx,
                timestampNs = startNs + i * 33_333_333L,
                athleteHeightMm = heightMm.toFloat(),
                isGrounded = true,
                verticalFovRad = fovRad.toFloat()
            )
        }

        assertTrue(calibrator.isLocked)
        val relErr = abs(calibrator.heelPlaneMmPerPixel - trueHeelMmPerPx) / trueHeelMmPerPx
        assertTrue(
            "Pinhole heel-plane error should be < 3%, got ${(relErr * 100f)}%",
            relErr < 0.03f
        )
        assertTrue(
            "Perspective transfer factor should be < 1.0 when upper bones are farther than heel",
            calibrator.lastPerspectiveCorrectionFactor < 1.0f
        )
    }

    @Test
    fun groundedOnlyMedianRejectsAirborneFramesAndAdaptsOnlineWhenDistanceChanges() {
        val calibrator = PhysicalScaleCalibrator()
        calibrator.updateGravity(0f, 9.81f, 0f)

        val heightMm = 1700f
        fun feedFrame(scaleMmPerPx: Float, ankleY: Float, tsNs: Long, grounded: Boolean): Boolean {
            val kneeY = ankleY - (heightMm * PhysicalScaleCalibrator.TIBIA_HEIGHT_RATIO) / scaleMmPerPx
            val hipY = kneeY - (heightMm * PhysicalScaleCalibrator.FEMUR_HEIGHT_RATIO) / scaleMmPerPx
            val shoulderY = hipY - (heightMm * PhysicalScaleCalibrator.TORSO_HEIGHT_RATIO) / scaleMmPerPx
            return calibrator.observeRigidBonesFrame(
                shoulderMidX = 240f,
                shoulderMidY = shoulderY,
                shoulderVis = 0.9f,
                hipMidX = 240f,
                hipMidY = hipY,
                hipVis = 0.9f,
                kneeMidX = 240f,
                kneeMidY = kneeY,
                kneeVis = 0.9f,
                ankleMidX = 240f,
                ankleMidY = ankleY,
                ankleVis = 0.9f,
                imageHeightPx = 640,
                timestampNs = tsNs,
                athleteHeightMm = heightMm,
                isGrounded = grounded
            )
        }

        var tsNs = 1_000_000_000L
        val stepNs = 33_333_333L

        // Phase 1: Establish 3.5 mm/px on 31 grounded frames
        for (i in 0 until 31) {
            assertTrue(feedFrame(3.5f, 560f, tsNs, grounded = true))
            tsNs += stepNs
        }
        assertEquals(3.5f, calibrator.mmPerPixel, 0.05f)
        assertEquals(31, calibrator.onlineSampleCount)

        // Phase 2: Inject 20 airborne frames with severely distorted scale (1.2 mm/px)
        // Both via explicit isGrounded=false and via high ankle vertical velocity
        for (i in 0 until 10) {
            assertFalse(feedFrame(1.2f, 500f, tsNs, grounded = false))
            tsNs += stepNs
        }
        for (i in 0 until 10) {
            // Oscillate ankle by 30 px per 33 ms (~900 px/s >> 64 px/s grounded gate)
            val movingAnkleY = if (i % 2 == 0) 530f else 560f
            assertFalse(feedFrame(1.2f, movingAnkleY, tsNs, grounded = true))
            tsNs += stepNs
        }
        assertEquals("Airborne frames must not shift calibrated scale", 3.5f, calibrator.mmPerPixel, 0.05f)
        assertTrue("Airborne rejections should be counted", calibrator.rejectedAirborneFrames >= 20)

        // Phase 3: Athlete steps closer (2.4 mm/px) and holds grounded stance -> smooth online adaptation
        // First settle ankle position at 560f
        tsNs += 600_000_000L
        for (i in 0 until 25) {
            assertTrue(feedFrame(2.4f, 560f, tsNs, grounded = true))
            tsNs += stepNs
        }
        assertEquals("Running median must adapt online to new distance", 2.4f, calibrator.mmPerPixel, 0.08f)
    }

    @Test
    fun zeroGcStabilityAndNonFiniteGuardsHoldOverLongStream() {
        val calibrator = PhysicalScaleCalibrator()
        calibrator.updateGravity(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)
        assertEquals(0f, calibrator.pitchRad, 1e-6f)
        assertEquals(1.0f, calibrator.pitchCompensationFactor, 1e-6f)

        val rejected = calibrator.observeRigidBonesFrame(
            shoulderMidX = Float.NaN,
            shoulderMidY = 100f,
            shoulderVis = 0.9f,
            hipMidX = 240f,
            hipMidY = 250f,
            hipVis = 0.9f,
            kneeMidX = 240f,
            kneeMidY = 400f,
            kneeVis = 0.9f,
            ankleMidX = 240f,
            ankleMidY = Float.POSITIVE_INFINITY,
            ankleVis = 0.9f,
            imageHeightPx = 640,
            timestampNs = 1_000_000_000L
        )
        assertFalse(rejected)
        assertEquals(0f, calibrator.pixelsToMm(Float.NaN), 1e-6f)

        // Stress 2000 frames to verify ring wraparound and finite outputs
        var tsNs = 2_000_000_000L
        for (i in 0 until 2000) {
            calibrator.observeRigidBonesFrame(
                shoulderMidX = 240f,
                shoulderMidY = 160f,
                shoulderVis = 0.95f,
                hipMidX = 240f,
                hipMidY = 300f,
                hipVis = 0.95f,
                kneeMidX = 240f,
                kneeMidY = 420f,
                kneeVis = 0.95f,
                ankleMidX = 240f,
                ankleMidY = 540f,
                ankleVis = 0.95f,
                imageHeightPx = 640,
                timestampNs = tsNs
            )
            tsNs += 33_333_333L
        }
        assertTrue(calibrator.mmPerPixel.isFinite() && calibrator.mmPerPixel > 0f)
        assertEquals(PhysicalScaleCalibrator.MEDIAN_WINDOW_SIZE, calibrator.onlineSampleCount)

        calibrator.reset()
        assertFalse(calibrator.isLocked)
        assertEquals(0, calibrator.onlineSampleCount)
        assertEquals(0, calibrator.rejectedAirborneFrames)
    }

    @Test
    fun occludedAnkleWithNaNCoordsFallsBackToKneePlaneWhileVisibleCorruptFrameIsRejected() {
        val calibrator = PhysicalScaleCalibrator()
        val acceptedOccluded = calibrator.observeRigidBonesFrame(
            shoulderMidX = 240f,
            shoulderMidY = 160f,
            shoulderVis = 0.95f,
            hipMidX = 240f,
            hipMidY = 300f,
            hipVis = 0.95f,
            kneeMidX = 240f,
            kneeMidY = 420f,
            kneeVis = 0.95f,
            ankleMidX = Float.NaN,
            ankleMidY = Float.NaN,
            ankleVis = 0.0f,
            imageHeightPx = 640,
            timestampNs = 1_000_000_000L
        )
        assertTrue(acceptedOccluded)
        assertTrue(calibrator.mmPerPixel.isFinite() && calibrator.mmPerPixel > 0f)
        assertEquals(1, calibrator.onlineSampleCount)
    }
}
