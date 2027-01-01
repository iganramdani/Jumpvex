package com.jumpropeai.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.jumpropeai.workout.WorkoutModeType
import org.json.JSONObject

/**
 * Jumpvex v5.0 — Zero-Bloat Native Android SQLite WAL Store (0 KB extra APK size!).
 *
 * Stores unlimited workout sessions with O(log N) indexed timestamp queries, WAL crash resilience,
 * plyometric lab metrics, camera rPPG recovery scores, and 365-day heatmap aggregations.
 */
class WorkoutSqliteStore(context: Context) : SQLiteOpenHelper(
    context,
    DB_NAME,
    null,
    DB_VERSION
), WorkoutSessionStore {
    companion object {
        private const val DB_NAME = "jumpvex_telemetry.db"
        private const val DB_VERSION = 3
        private const val TABLE_SESSIONS = "workout_sessions"
        private const val TABLE_META = "history_meta"
        private const val META_KEY_LEGACY_JSON_MIGRATED = "legacy_json_migrated"
    }

    override fun onConfigure(db: SQLiteDatabase) {
        super.onConfigure(db)
        db.enableWriteAheadLogging()
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $TABLE_SESSIONS (
                id TEXT PRIMARY KEY,
                timestamp_ms INTEGER NOT NULL,
                mode_label TEXT NOT NULL,
                mode_type TEXT NOT NULL,
                jump_count INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                average_rpm INTEGER NOT NULL,
                peak_rpm INTEGER NOT NULL,
                calories REAL NOT NULL,
                best_streak INTEGER NOT NULL,
                trips INTEGER NOT NULL DEFAULT 0,
                form_score INTEGER NOT NULL DEFAULT 0,
                beat_sync_score INTEGER NOT NULL DEFAULT 0,
                detected_bpm INTEGER NOT NULL DEFAULT 0,
                combo_count INTEGER NOT NULL DEFAULT 0,
                rope_type TEXT NOT NULL DEFAULT 'Speed Cable',
                moves_json TEXT NOT NULL DEFAULT '{}',
                avg_height_cm REAL NOT NULL DEFAULT 0,
                avg_gct_ms INTEGER NOT NULL DEFAULT 0,
                avg_rsi REAL NOT NULL DEFAULT 0,
                post_bpm INTEGER NOT NULL DEFAULT 0,
                hrr60_drop INTEGER NOT NULL DEFAULT 0,
                top_trip_cause TEXT NOT NULL DEFAULT '',
                session_source TEXT NOT NULL DEFAULT 'LIVE_CAMERA'
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_sessions_ts ON $TABLE_SESSIONS(timestamp_ms DESC)")
        ensureMetaTable(db)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            db.beginTransaction()
            try {
                db.execSQL(
                    "ALTER TABLE $TABLE_SESSIONS ADD COLUMN session_source TEXT NOT NULL DEFAULT 'LIVE_CAMERA'"
                )
                db.execSQL(
                    """
                    UPDATE $TABLE_SESSIONS
                    SET session_source = CASE
                        WHEN LOWER(mode_label) LIKE 'video •%' THEN 'VIDEO_STUDIO'
                        WHEN LOWER(mode_label) LIKE '%pocket%' OR LOWER(mode_label) LIKE '%audio%' THEN 'NON_CAMERA'
                        ELSE 'LIVE_CAMERA'
                    END
                    """.trimIndent()
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
        }
        if (oldVersion < 3) {
            ensureMetaTable(db)
        }
    }

    private fun ensureMetaTable(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $TABLE_META (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """.trimIndent()
        )
    }

    private fun isLegacyJsonMigratedLocked(db: SQLiteDatabase): Boolean {
        ensureMetaTable(db)
        return db.rawQuery(
            "SELECT value FROM $TABLE_META WHERE key = ? LIMIT 1",
            arrayOf(META_KEY_LEGACY_JSON_MIGRATED)
        ).use { c ->
            c.moveToFirst() && c.getString(0) == "1"
        }
    }

    private fun markLegacyJsonMigratedLocked(db: SQLiteDatabase) {
        ensureMetaTable(db)
        val cv = ContentValues().apply {
            put("key", META_KEY_LEGACY_JSON_MIGRATED)
            put("value", "1")
        }
        db.insertWithOnConflict(TABLE_META, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    override fun isLegacyJsonMigrated(): Boolean {
        val db = writableDatabase
        return isLegacyJsonMigratedLocked(db)
    }

    override fun upsertSession(session: WorkoutSession) {
        val db = writableDatabase
        val movesJson = JSONObject().apply {
            for ((k, v) in session.moveBreakdown) {
                if (v > 0) put(k, v)
            }
        }.toString()
        val cv = ContentValues().apply {
            put("id", session.id)
            put("timestamp_ms", session.timestampMillis)
            put("mode_label", session.modeLabel)
            put("mode_type", session.modeType.name)
            put("jump_count", session.jumpCount)
            put("duration_ms", session.durationMs)
            put("average_rpm", session.averageRpm)
            put("peak_rpm", session.peakRpm)
            put("calories", WorkoutHistoryRepository.sanitizeFiniteDouble(session.estimatedCalories))
            put("best_streak", session.bestStreak)
            put("trips", session.trips)
            put("form_score", session.formScore)
            put("beat_sync_score", session.beatSyncScore)
            put("detected_bpm", session.detectedBpm)
            put("combo_count", session.comboCount)
            put("rope_type", session.ropeTypeLabel)
            put("moves_json", movesJson)
            put("avg_height_cm", WorkoutHistoryRepository.sanitizeFiniteFloat(session.avgJumpHeightCm))
            put("avg_gct_ms", session.avgGctMs)
            put("avg_rsi", WorkoutHistoryRepository.sanitizeFiniteFloat(session.avgRsi))
            put("post_bpm", session.postWorkoutBpm)
            put("hrr60_drop", session.hrr60DropBpm)
            put("top_trip_cause", session.topTripCause)
            put("session_source", session.sessionSource.name)
        }
        db.insertWithOnConflict(TABLE_SESSIONS, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    override fun deleteSession(sessionId: String) {
        writableDatabase.delete(TABLE_SESSIONS, "id = ?", arrayOf(sessionId))
    }

    override fun clearAll() {
        writableDatabase.delete(TABLE_SESSIONS, null, null)
    }

    override fun loadAllSessions(limit: Int): List<WorkoutSession> {
        val safeLimit = limit.coerceIn(1, 5_000)
        val out = ArrayList<WorkoutSession>()
        val db = readableDatabase
        db.rawQuery(
            "SELECT * FROM $TABLE_SESSIONS ORDER BY timestamp_ms DESC LIMIT ?",
            arrayOf(safeLimit.toString())
        ).use { c ->
            val sourceColIdx = c.getColumnIndex("session_source")
            while (c.moveToNext()) {
                val modeType = runCatching {
                    WorkoutModeType.valueOf(c.getString(c.getColumnIndexOrThrow("mode_type")))
                }.getOrDefault(WorkoutModeType.FREE)

                val modeLabel = c.getString(c.getColumnIndexOrThrow("mode_label"))
                val sessionSource = if (sourceColIdx >= 0 && !c.isNull(sourceColIdx)) {
                    runCatching { SessionSource.valueOf(c.getString(sourceColIdx)) }
                        .getOrElse { SessionSource.inferFromModeLabel(modeLabel) }
                } else {
                    SessionSource.inferFromModeLabel(modeLabel)
                }

                val movesMap = LinkedHashMap<String, Int>()
                runCatching {
                    val obj = JSONObject(c.getString(c.getColumnIndexOrThrow("moves_json")))
                    val keys = obj.keys()
                    while (keys.hasNext()) {
                        val k = keys.next()
                        val v = obj.optInt(k, 0)
                        if (v > 0) movesMap[k] = v
                    }
                }

                out.add(
                    WorkoutSession(
                        id = c.getString(c.getColumnIndexOrThrow("id")),
                        timestampMillis = c.getLong(c.getColumnIndexOrThrow("timestamp_ms")),
                        modeLabel = modeLabel,
                        modeType = modeType,
                        jumpCount = c.getInt(c.getColumnIndexOrThrow("jump_count")),
                        durationMs = c.getLong(c.getColumnIndexOrThrow("duration_ms")),
                        averageRpm = c.getInt(c.getColumnIndexOrThrow("average_rpm")),
                        peakRpm = c.getInt(c.getColumnIndexOrThrow("peak_rpm")),
                        estimatedCalories = c.getDouble(c.getColumnIndexOrThrow("calories")),
                        bestStreak = c.getInt(c.getColumnIndexOrThrow("best_streak")),
                        trips = c.getInt(c.getColumnIndexOrThrow("trips")),
                        formScore = c.getInt(c.getColumnIndexOrThrow("form_score")),
                        beatSyncScore = c.getInt(c.getColumnIndexOrThrow("beat_sync_score")),
                        detectedBpm = c.getInt(c.getColumnIndexOrThrow("detected_bpm")),
                        comboCount = c.getInt(c.getColumnIndexOrThrow("combo_count")),
                        ropeTypeLabel = c.getString(c.getColumnIndexOrThrow("rope_type")),
                        moveBreakdown = movesMap,
                        avgJumpHeightCm = c.getFloat(c.getColumnIndexOrThrow("avg_height_cm")),
                        avgGctMs = c.getInt(c.getColumnIndexOrThrow("avg_gct_ms")),
                        avgRsi = c.getFloat(c.getColumnIndexOrThrow("avg_rsi")),
                        postWorkoutBpm = c.getInt(c.getColumnIndexOrThrow("post_bpm")),
                        hrr60DropBpm = c.getInt(c.getColumnIndexOrThrow("hrr60_drop")),
                        topTripCause = c.getString(c.getColumnIndexOrThrow("top_trip_cause")),
                        sessionSource = sessionSource
                    )
                )
            }
        }
        return out
    }

    /**
     * One-time transparent migration from legacy JSON history into WAL SQLite.
     * Records a permanent marker in `history_meta` so clearing/deleting the last session
     * can never resurrect stale rows from `workout_history.json` on next cold start.
     */
    override fun migrateIfEmpty(legacySessions: List<WorkoutSession>) {
        val db = writableDatabase
        db.beginTransaction()
        try {
            if (!isLegacyJsonMigratedLocked(db)) {
                val count = db.rawQuery("SELECT COUNT(*) FROM $TABLE_SESSIONS", null).use { c ->
                    if (c.moveToFirst()) c.getInt(0) else 0
                }
                if (count == 0 && legacySessions.isNotEmpty()) {
                    for (s in legacySessions) upsertSession(s)
                }
                markLegacyJsonMigratedLocked(db)
                db.setTransactionSuccessful()
            }
        } finally {
            db.endTransaction()
        }
    }
}
