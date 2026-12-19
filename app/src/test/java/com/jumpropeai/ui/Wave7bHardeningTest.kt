package com.jumpropeai.ui

import androidx.compose.ui.graphics.Color
import com.jumpropeai.ui.components.CameraBindingGuard
import com.jumpropeai.ui.theme.DangerSoft
import com.jumpropeai.ui.theme.DeepMidnight
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.pow

/**
 * Pure-JVM JUnit4 catching tests for Wave 7B (JumpRopeScreen, Theme WCAG AA, and CameraPreview sync unbind).
 */
class Wave7bHardeningTest {

    private fun relativeLuminance(c: Color): Double {
        fun linearize(channel: Float): Double {
            val v = channel.toDouble()
            return if (v <= 0.03928) v / 12.92 else ((v + 0.055) / 1.055).pow(2.4)
        }
        return 0.2126 * linearize(c.red) +
            0.7152 * linearize(c.green) +
            0.0722 * linearize(c.blue)
    }

    private fun contrastRatio(a: Color, b: Color): Double {
        val la = relativeLuminance(a)
        val lb = relativeLuminance(b)
        val hi = maxOf(la, lb)
        val lo = minOf(la, lb)
        return (hi + 0.05) / (lo + 0.05)
    }

    @Test
    fun w7b07_safeUnitFraction_guardsNanInfinityAndBounds() {
        assertEquals(0f, safeUnitFraction(Float.NaN), 1e-6f)
        assertEquals(0f, safeUnitFraction(Float.POSITIVE_INFINITY), 1e-6f)
        assertEquals(0f, safeUnitFraction(Float.NEGATIVE_INFINITY), 1e-6f)
        assertEquals(0f, safeUnitFraction(-0.5f), 1e-6f)
        assertEquals(1f, safeUnitFraction(2.5f), 1e-6f)
        assertEquals(0.42f, safeUnitFraction(0.42f), 1e-6f)
    }

    @Test
    fun w7b04_themeErrorOnErrorContrast_meetsWcagAa() {
        val ratio = contrastRatio(DangerSoft, DeepMidnight)
        assertTrue("DangerSoft on DeepMidnight contrast ($ratio) must meet WCAG AA >= 4.5:1", ratio >= 4.5)
    }

    @Test
    fun w7b01_cameraBindingGuard_syncDeactivateInvalidatesInFlightToken() {
        val guard = CameraBindingGuard()
        val bindToken = guard.next()
        assertTrue(guard.isCurrent(bindToken))

        // Simulates synchronous DisposableEffect(!isCameraActive) advancing generation before dialog binds
        val deactivateToken = guard.next()
        assertFalse("In-flight bind token must be invalidated when camera deactivates", guard.isCurrent(bindToken))
        assertTrue(guard.isCurrent(deactivateToken))

        guard.dispose()
        assertFalse(guard.isCurrent(deactivateToken))
    }
}
