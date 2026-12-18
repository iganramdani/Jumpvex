package com.jumpropeai.data

import com.jumpropeai.workout.WorkoutModeType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class WorkoutHistoryRepositoryTest {

    private fun sampleSession(
        id: String = "s1",
        timestampMillis: Long = 0L,
        modeLabel: String = "Free \"Mode\"\nLine2",
        calories: Double = 42.5,
        ropeTypeLabel: String = "Speed \"Pro\" Cable",
        moveBreakdown: Map<String, Int> = mapOf("Double \"Under\"" to 12)
    ): WorkoutSession = WorkoutSession(
        id = id,
        timestampMillis = timestampMillis,
        modeLabel = modeLabel,
        modeType = WorkoutModeType.FREE,
        jumpCount = 120,
        durationMs = 30_000L,
        averageRpm = 140,
        peakRpm = 165,
        estimatedCalories = calories,
        bestStreak = 80,
        ropeTypeLabel = ropeTypeLabel,
        moveBreakdown = moveBreakdown
    )

    @Test
    fun sanitizeFiniteHelpers_replaceNanAndInfinityWithZero() {
        assertEquals(0.0, WorkoutHistoryRepository.sanitizeFiniteDouble(Double.NaN), 0.0)
        assertEquals(0.0, WorkoutHistoryRepository.sanitizeFiniteDouble(Double.POSITIVE_INFINITY), 0.0)
        assertEquals(0.0, WorkoutHistoryRepository.sanitizeFiniteDouble(Double.NEGATIVE_INFINITY), 0.0)
        assertEquals(12.5, WorkoutHistoryRepository.sanitizeFiniteDouble(12.5), 1e-9)

        assertEquals(0f, WorkoutHistoryRepository.sanitizeFiniteFloat(Float.NaN), 0f)
        assertEquals(0f, WorkoutHistoryRepository.sanitizeFiniteFloat(Float.POSITIVE_INFINITY), 0f)
        assertEquals(3.25f, WorkoutHistoryRepository.sanitizeFiniteFloat(3.25f), 1e-6f)
    }

    @Test
    fun computeStats_ignoresNanCalories_withoutPoisoningLifetimeTotal() {
        val sessions = listOf(
            sampleSession(id = "ok", calories = 50.0),
            sampleSession(id = "bad", calories = Double.NaN),
            sampleSession(id = "inf", calories = Double.POSITIVE_INFINITY)
        )
        val stats = WorkoutHistoryRepository.computeStats(sessions)
        assertTrue("totalCalories must remain finite, got ${stats.totalCalories}", stats.totalCalories.isFinite())
        assertEquals(50.0, stats.totalCalories, 1e-6)
        assertEquals(360, stats.totalJumps)
    }

    @Test
    fun formatBackupCsv_usesUtcTimezoneAndEscapesQuotesAndNewlines() {
        val csv = WorkoutHistoryRepository.formatBackupCsv(
            listOf(sampleSession(timestampMillis = 0L, calories = Double.NaN))
        )
        val lines = csv.trimEnd('\n').split('\n')
        assertEquals("Header + 1 single-line data row expected (newlines must be sanitized)", 2, lines.size)
        val row = lines[1]
        assertTrue("Epoch 0 must format as UTC 1970-01-01 00:00:00, got: $row", row.startsWith("1970-01-01 00:00:00,"))
        assertTrue("NaN calories must serialize as 0.0, got: $row", row.contains(",0.0,"))
        assertTrue("Quotes in ropeTypeLabel must be escaped, got: $row", row.contains("\"Speed 'Pro' Cable\""))
        assertTrue("Quotes in tricks must be escaped, got: $row", row.contains("\"Double 'Under':12\""))
        assertFalse("Raw unescaped newline must not split CSV row", row.contains('\r'))
    }
}
