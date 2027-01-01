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

    @Test
    fun p1_11_oneTimeMigrationMarkerPreventsZombieResurrectionWhenStoreEmptied() {
        val tempDir = java.nio.file.Files.createTempDirectory("jvx_p1_11_hist").toFile()
        try {
            val legacyJsonFile = java.io.File(tempDir, "workout_history.json")
            legacyJsonFile.writeText("[{\"id\":\"legacy-1\"}]")
            val legacySession = sampleSession(id = "legacy-1", timestampMillis = 1_700_000_000_000L)

            var migrated = false
            var migrateCallCount = 0
            val rows = LinkedHashMap<String, WorkoutSession>()
            val fakeStore = object : WorkoutSessionStore {
                override fun isLegacyJsonMigrated(): Boolean = migrated
                override fun migrateIfEmpty(legacySessions: List<WorkoutSession>) {
                    migrateCallCount++
                    if (!migrated) {
                        if (rows.isEmpty()) {
                            for (s in legacySessions) rows[s.id] = s
                        }
                        migrated = true
                    }
                }
                override fun loadAllSessions(limit: Int): List<WorkoutSession> =
                    rows.values.sortedByDescending { it.timestampMillis }.take(limit)
                override fun upsertSession(session: WorkoutSession) {
                    rows[session.id] = session
                }
                override fun deleteSession(sessionId: String) {
                    rows.remove(sessionId)
                }
                override fun clearAll() {
                    rows.clear()
                }
            }

            var jsonReadCount = 0
            val reader: (java.io.File) -> List<WorkoutSession>? = { f ->
                if (f == legacyJsonFile && f.exists()) {
                    jsonReadCount++
                    listOf(legacySession)
                } else {
                    null
                }
            }

            // First cold start: migrates legacy JSON once into store
            val repo1 = WorkoutHistoryRepository(legacyJsonFile, fakeStore, asyncJsonSync = false, legacyJsonReaderOverride = reader)
            val initial = repo1.loadSessions()
            assertEquals(1, initial.size)
            assertEquals("legacy-1", initial[0].id)
            assertEquals(1, migrateCallCount)
            assertEquals(1, jsonReadCount)

            // User deletes the last session, while stale workout_history.json remains on disk
            val afterDelete = repo1.deleteSession("legacy-1")
            assertTrue(afterDelete.isEmpty())
            assertTrue(legacyJsonFile.exists())

            // Second cold start: migration marker prevents zombie resurrection and skips legacy JSON read
            val repo2 = WorkoutHistoryRepository(legacyJsonFile, fakeStore, asyncJsonSync = false, legacyJsonReaderOverride = reader)
            val reloaded = repo2.loadSessions()
            assertTrue("Deleted session must NOT resurrect from stale legacy JSON", reloaded.isEmpty())
            assertEquals(1, migrateCallCount)
            assertEquals(1, jsonReadCount)
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
