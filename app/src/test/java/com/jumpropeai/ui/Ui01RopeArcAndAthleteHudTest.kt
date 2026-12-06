package com.jumpropeai.ui

import com.jumpropeai.ui.shared.AthleteHudMetrics
import com.jumpropeai.ui.shared.RopeArcProjection
import com.jumpropeai.ui.shared.RopePhaseKalmanSolver
import com.jumpropeai.ui.shared.SkeletonStyleRenderer
import com.jumpropeai.video.StudioPrecisionTier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI

class Ui01RopeArcAndAthleteHudTest {

    @Test
    fun `rope phase kalman solver advances continuously and guards invalid dt or NaN`() {
        val solver = RopePhaseKalmanSolver()
        solver.updateFromSpm(180f) // 3 rev/s -> omega = 6*PI rad/s

        // Guard dt <= 0 and NaN
        val initialTheta = solver.thetaRad
        solver.predict(0f)
        solver.predict(-0.033f)
        solver.predict(Float.NaN)
        assertEquals(initialTheta, solver.thetaRad, 1e-6f)

        // Advance 1/6 second (half revolution at 3 rev/s -> +PI rad)
        repeat(5) { solver.predict(1f / 30f) }
        assertTrue("theta must stay in [0, 2*PI)", solver.thetaRad in 0f..(2f * PI.toFloat()))
        assertTrue("omega must be positive", solver.omegaRadPerSec > 10f)
    }

    @Test
    fun `catenary 3d projection endpoints match wrists and stay finite across Front Side Top`() {
        val segments = SkeletonStyleRenderer.ROPE_ARC_SEGMENTS
        val outX = FloatArray(segments + 1)
        val outY = FloatArray(segments + 1)
        val outZ = FloatArray(segments + 1)

        for (proj in RopeArcProjection.entries) {
            SkeletonStyleRenderer.computeRopeCatenary3D(
                leftWristX = 0.3f,
                leftWristY = 0.5f,
                rightWristX = 0.7f,
                rightWristY = 0.5f,
                thetaRad = (PI / 2.0).toFloat(),
                ropeLengthNorm = 0.45f,
                projection = proj,
                outX = outX,
                outY = outY,
                outZ = outZ
            )
            assertEquals(0.3f, outX[0], 1e-4f)
            assertEquals(0.5f, outY[0], 1e-4f)
            assertEquals(0.7f, outX[segments], 1e-4f)
            assertEquals(0.5f, outY[segments], 1e-4f)
            for (i in 0..segments) {
                assertTrue("outX[$i] finite", outX[i].isFinite())
                assertTrue("outY[$i] finite", outY[i].isFinite())
                assertTrue("outZ[$i] finite", outZ[i].isFinite())
            }
        }
    }

    @Test
    fun `athlete hud metrics computes pace projection rhythm percent and rope-to-landing`() {
        val empty = AthleteHudMetrics.compute(
            jumpCount = 0,
            elapsedMs = 0L,
            targetDurationMs = 30_000L,
            recentIntervalsMs = floatArrayOf(),
            ropeToLandingMs = null
        )
        assertNull(empty.onPaceForLabel)
        assertEquals(0, empty.rhythmPercent)
        assertEquals("--", empty.ropeToLandingLabel)

        val steady = AthleteHudMetrics.compute(
            jumpCount = 45,
            elapsedMs = 15_000L,
            targetDurationMs = 30_000L,
            recentIntervalsMs = floatArrayOf(333f, 333f, 334f, 333f),
            ropeToLandingMs = 24.4f
        )
        assertEquals("ON PACE FOR 90", steady.onPaceForLabel)
        assertTrue("steady rhythm should be >= 95%", steady.rhythmPercent >= 95)
        assertEquals("24 ms", steady.ropeToLandingLabel)
    }

    @Test
    fun `video studio precision modes use athlete-friendly labels`() {
        assertEquals("Quick Scan (Battery Saver)", StudioPrecisionTier.FAST_HYBRID.label)
        assertEquals("Pro Precision (Ref Mode)", StudioPrecisionTier.HEAVY_VAR.label)
        assertNotNull(StudioPrecisionTier.FAST_HYBRID.badge)
        assertNotNull(StudioPrecisionTier.HEAVY_VAR.badge)
    }
}
