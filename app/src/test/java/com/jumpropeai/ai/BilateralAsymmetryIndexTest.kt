package com.jumpropeai.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class BilateralAsymmetryIndexTest {

    @Test
    fun reportsNearZeroAsymmetryAndBalancedForSymmetricAnklesAndWrists() {
        val plyo = PlyometricAnalyzer()
        var t = 0L
        repeat(5) {
            // Grounded frame
            plyo.processFrame(
                timestampMs = t,
                isAirborne = false,
                leftAnkleY = 0.80f,
                rightAnkleY = 0.80f,
                leftWristY = 0.55f,
                rightWristY = 0.55f,
                leftWristX = 0.30f,
                rightWristX = 0.70f
            )
            t += 120L
            // Airborne peak + full wrist circle
            for (step in 0..5) {
                val theta = (step / 5.0) * 2.0 * PI
                val lift = 0.08f * sin(step / 5.0 * PI).toFloat()
                val wxL = 0.30f + 0.06f * cos(theta).toFloat()
                val wyL = 0.55f + 0.06f * sin(theta).toFloat()
                val wxR = 0.70f + 0.06f * cos(theta).toFloat()
                val wyR = 0.55f + 0.06f * sin(theta).toFloat()
                plyo.processFrame(
                    timestampMs = t + step * 33L,
                    isAirborne = true,
                    leftAnkleY = 0.80f - lift,
                    rightAnkleY = 0.80f - lift,
                    leftWristY = wyL,
                    rightWristY = wyR,
                    leftWristX = wxL,
                    rightWristX = wxR
                )
            }
            t += 200L
            // Landing frame
            plyo.processFrame(
                timestampMs = t,
                isAirborne = false,
                leftAnkleY = 0.80f,
                rightAnkleY = 0.80f,
                leftWristY = 0.55f,
                rightWristY = 0.55f,
                leftWristX = 0.30f,
                rightWristX = 0.70f
            )
            t += 40L
        }

        val snap = plyo.snapshot()
        assertTrue("Symmetric jumps must yield < 2% asymmetry, got ${snap.bilateralAsymmetryIndexPct}", snap.bilateralAsymmetryIndexPct < 2.0f)
        assertTrue(snap.anklePeakAsymmetryPct < 2.0f)
        assertTrue(snap.wristAmplitudeAsymmetryPct < 2.0f)
        assertEquals("Balanced", snap.dominantSide)
    }

    @Test
    fun detectsLeftDominantFatigueAsymmetryWhenLeftAnkleAndWristDoubleRight() {
        val plyo = PlyometricAnalyzer()
        var t = 0L
        repeat(4) {
            plyo.processFrame(
                timestampMs = t,
                isAirborne = false,
                leftAnkleY = 0.80f,
                rightAnkleY = 0.80f,
                leftWristY = 0.55f,
                rightWristY = 0.55f,
                leftWristX = 0.30f,
                rightWristX = 0.70f
            )
            t += 120L
            // Left ankle lifts 0.12 vs Right ankle 0.06 (50% asymmetry)
            // Left wrist span 0.16 vs Right wrist span 0.08 (50% asymmetry)
            val steps = 6
            for (s in 0..steps) {
                val u = s.toDouble() / steps
                val lLift = (0.12 * sin(u * PI)).toFloat()
                val rLift = (0.06 * sin(u * PI)).toFloat()
                val theta = u * 2.0 * PI
                plyo.processFrame(
                    timestampMs = t + s * 33L,
                    isAirborne = true,
                    leftAnkleY = 0.80f - lLift,
                    rightAnkleY = 0.80f - rLift,
                    leftWristY = 0.55f + 0.08f * sin(theta).toFloat(),
                    rightWristY = 0.55f + 0.04f * sin(theta).toFloat(),
                    leftWristX = 0.30f + 0.08f * cos(theta).toFloat(),
                    rightWristX = 0.70f + 0.04f * cos(theta).toFloat()
                )
            }
            t += 220L
            plyo.processFrame(
                timestampMs = t,
                isAirborne = false,
                leftAnkleY = 0.80f,
                rightAnkleY = 0.80f,
                leftWristY = 0.55f,
                rightWristY = 0.55f,
                leftWristX = 0.30f,
                rightWristX = 0.70f
            )
            t += 40L
        }

        val snap = plyo.snapshot()
        assertEquals(50.0f, snap.anklePeakAsymmetryPct, 3.0f)
        assertEquals(50.0f, snap.wristAmplitudeAsymmetryPct, 4.0f)
        assertTrue(
            "Expected bilateral asymmetry in [45..55]%, got ${snap.bilateralAsymmetryIndexPct}",
            snap.bilateralAsymmetryIndexPct in 45.0f..55.0f
        )
        assertEquals("Left", snap.dominantSide)
    }

    @Test
    fun guardsNaNAndZeroLiftInputsWithoutNaNPropagation() {
        val plyo = PlyometricAnalyzer()
        plyo.processPoseFrame(
            timestampMs = 0L,
            isAirborne = false,
            poseFrame = PoseFrame(emptyMap(), 0L, 0, 0, false)
        )
        plyo.processFrame(
            timestampMs = 100L,
            isAirborne = true,
            leftAnkleY = Float.NaN,
            rightAnkleY = Float.POSITIVE_INFINITY,
            leftWristY = Float.NaN,
            rightWristY = 0.5f,
            leftWristX = Float.NaN,
            rightWristX = 0.5f
        )
        val snap = plyo.processFrame(
            timestampMs = 300L,
            isAirborne = false,
            leftAnkleY = 0.8f,
            rightAnkleY = 0.8f
        )
        assertTrue(snap.anklePeakAsymmetryPct.isFinite())
        assertTrue(snap.wristAmplitudeAsymmetryPct.isFinite())
        assertTrue(snap.bilateralAsymmetryIndexPct.isFinite())
        assertEquals("Balanced", snap.dominantSide)
    }
}
