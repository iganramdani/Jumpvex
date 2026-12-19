package com.jumpropeai.ui

import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.ui.components.computeLast7DaysBars
import com.jumpropeai.ui.components.formatMillis
import com.jumpropeai.workout.WorkoutModeType
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Pure-JVM JUnit4 catching tests for Wave 7C (History 7-day Long overflow & WorkoutModals duration formatting).
 */
class Wave7cHardeningTest {

    @Test
    fun w7c13_formatMillis_clampsNegativeAndFormatsZeroAndPositive() {
        assertEquals("00:00", formatMillis(-65_000L))
        assertEquals("00:00", formatMillis(-1L))
        assertEquals("00:00", formatMillis(0L))
        assertEquals("01:05", formatMillis(65_000L))
        assertEquals("10:00", formatMillis(600_000L))
    }

    @Test
    fun w7c12_computeLast7DaysBars_preventsIntOverflowAndIgnoresNegativeCounts() {
        val now = System.currentTimeMillis()
        val hugeSessions = listOf(
            WorkoutSession(
                id = "s1",
                timestampMillis = now,
                modeLabel = "Freestyle",
                modeType = WorkoutModeType.FREE,
                jumpCount = Int.MAX_VALUE - 5,
                durationMs = 60_000L,
                averageRpm = 120,
                peakRpm = 140,
                estimatedCalories = 50.0,
                bestStreak = 100
            ),
            WorkoutSession(
                id = "s2",
                timestampMillis = now,
                modeLabel = "Freestyle",
                modeType = WorkoutModeType.FREE,
                jumpCount = 100,
                durationMs = 60_000L,
                averageRpm = 120,
                peakRpm = 140,
                estimatedCalories = 50.0,
                bestStreak = 100
            ),
            WorkoutSession(
                id = "s3",
                timestampMillis = now,
                modeLabel = "Freestyle",
                modeType = WorkoutModeType.FREE,
                jumpCount = -50,
                durationMs = 60_000L,
                averageRpm = 0,
                peakRpm = 0,
                estimatedCalories = 0.0,
                bestStreak = 0
            )
        )
        val bars = computeLast7DaysBars(hugeSessions)
        assertEquals(7, bars.size)
        val today = bars.last()
        assertEquals(Int.MAX_VALUE.toLong() + 95L, today.jumps)
    }
}
