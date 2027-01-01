package com.jumpropeai.data

import android.app.Activity
import android.content.ClipData
import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import com.jumpropeai.workout.WorkoutModeType
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

internal interface WorkoutSessionStore {
    fun isLegacyJsonMigrated(): Boolean
    fun migrateIfEmpty(legacySessions: List<WorkoutSession>)
    fun loadAllSessions(limit: Int = 5_000): List<WorkoutSession>
    fun upsertSession(session: WorkoutSession)
    fun deleteSession(sessionId: String)
    fun clearAll()
}

/**
 * Crash-safe, thread-safe local persistence for rich workout sessions (up to 5,000 sessions / ~13+ years).
 *
 * Uses atomic write-temp-then-rename (`workout_history.json.tmp` -> `workout_history.json`) plus automatic
 * `.bak` recovery so unexpected battery loss or process termination NEVER corrupts athlete history.
 */
class WorkoutHistoryRepository internal constructor(
    private val storageFile: File,
    private val sessionStore: WorkoutSessionStore?,
    private val asyncJsonSync: Boolean = true,
    private val legacyJsonReaderOverride: ((File) -> List<WorkoutSession>?)? = null
) {
    constructor(
        storageFile: File,
        sqliteStore: WorkoutSqliteStore? = null
    ) : this(
        storageFile = storageFile,
        sessionStore = sqliteStore,
        asyncJsonSync = true,
        legacyJsonReaderOverride = null
    )

    private val lock = Any()
    private val jsonWriteLock = Any()
    private val pendingJsonSnapshot = AtomicReference<List<WorkoutSession>?>(null)
    private var memoryCache: List<WorkoutSession>? = null

    private val tempFile: File
        get() = File(storageFile.parentFile, "${storageFile.name}.tmp")
    private val backupFile: File
        get() = File(storageFile.parentFile, "${storageFile.name}.bak")

    private fun readLegacyFile(file: File): List<WorkoutSession>? =
        legacyJsonReaderOverride?.invoke(file) ?: readFromFileOrNull(file)

    fun loadSessions(): List<WorkoutSession> = synchronized(lock) {
        memoryCache?.let { return it }
        val store = sessionStore
        val loaded = if (store != null) {
            runCatching {
                if (!store.isLegacyJsonMigrated()) {
                    val jsonLoaded = readLegacyFile(storageFile)
                        ?: readLegacyFile(backupFile)
                        ?: emptyList()
                    store.migrateIfEmpty(jsonLoaded)
                }
                store.loadAllSessions(MAX_SESSIONS)
            }.getOrElse {
                readLegacyFile(storageFile)
                    ?: readLegacyFile(backupFile)
                    ?: emptyList()
            }
        } else {
            readLegacyFile(storageFile)
                ?: readLegacyFile(backupFile)
                ?: emptyList()
        }
        memoryCache = loaded
        loaded
    }

    fun saveSession(session: WorkoutSession): List<WorkoutSession> = upsertSession(session)

    fun upsertSession(session: WorkoutSession): List<WorkoutSession> {
        val updated = synchronized(lock) {
            val existing = loadSessions().filterNot { it.id == session.id }
            val next = (listOf(session) + existing)
                .sortedByDescending { it.timestampMillis }
                .take(MAX_SESSIONS)
            memoryCache = next
            runCatching { sessionStore?.upsertSession(session) }
            pendingJsonSnapshot.set(next)
            next
        }
        dispatchJsonSync()
        return updated
    }

    fun deleteSession(sessionId: String): List<WorkoutSession> {
        val updated = synchronized(lock) {
            val next = loadSessions().filterNot { it.id == sessionId }
            memoryCache = next
            runCatching { sessionStore?.deleteSession(sessionId) }
            pendingJsonSnapshot.set(next)
            next
        }
        dispatchJsonSync()
        return updated
    }

    fun clearAll(): List<WorkoutSession> {
        synchronized(lock) {
            memoryCache = emptyList()
            runCatching { sessionStore?.clearAll() }
            pendingJsonSnapshot.set(emptyList())
        }
        dispatchJsonSync()
        return emptyList()
    }

    private fun dispatchJsonSync() {
        if (!asyncJsonSync) return
        runCatching {
            jsonSyncExecutor.execute {
                val latest = pendingJsonSnapshot.getAndSet(null) ?: return@execute
                synchronized(jsonWriteLock) {
                    writeSessionsAtomically(latest)
                }
            }
        }
    }

    fun exportBackupCsvAndShare(context: Context): Boolean {
        val sessions = loadSessions()
        if (sessions.isEmpty()) return false
        return runCatching {
            val outDir = File(context.cacheDir, "shared_cards").apply { mkdirs() }
            val stamp = SimpleDateFormat("yyyyMMdd_HHmm", Locale.US).format(Date())
            val outFile = File(outDir, "Jumpvex_History_Backup_$stamp.csv")
            outFile.writeText(formatBackupCsv(sessions))

            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                outFile
            )
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "text/csv"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "Jumpvex Workout History Backup (${sessions.size} Sessions)")
                clipData = ClipData.newRawUri(null, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                if (context !is Activity) {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            }
            val chooser = Intent.createChooser(intent, "Export Workout History Backup").apply {
                if (context !is Activity) {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            }
            context.startActivity(chooser)
            true
        }.getOrDefault(false)
    }

    private fun readFromFileOrNull(file: File): List<WorkoutSession>? {
        if (!file.exists()) return null
        return try {
            val content = file.readText()
            if (content.isBlank()) return emptyList()
            val array = JSONArray(content)
            buildList {
                for (i in 0 until array.length()) {
                    runCatching {
                        val obj = array.getJSONObject(i)
                        // Legacy removed mode names (e.g. IJRU_SPEED_30S, IJRU_ENDURANCE_180S) safely fall back to FREE.
                        val modeType = parseWorkoutModeType(obj.optString("modeType", WorkoutModeType.FREE.name))

                        val movesMap = LinkedHashMap<String, Int>()
                        obj.optJSONObject("moveBreakdown")?.let { mb ->
                            val keys = mb.keys()
                            while (keys.hasNext()) {
                                val k = keys.next()
                                val v = mb.optInt(k, 0)
                                if (v > 0) movesMap[k] = v
                            }
                        }

                        val modeLabel = obj.optString("modeLabel", modeType.label)
                        val sessionSource = obj.optString("sessionSource", "").takeIf { it.isNotBlank() }?.let { raw ->
                            runCatching { SessionSource.valueOf(raw) }.getOrNull()
                        } ?: SessionSource.inferFromModeLabel(modeLabel)

                        WorkoutSession(
                            id = obj.getString("id"),
                            timestampMillis = obj.getLong("timestampMillis"),
                            modeLabel = modeLabel,
                            modeType = modeType,
                            jumpCount = obj.getInt("jumpCount"),
                            durationMs = obj.getLong("durationMs"),
                            averageRpm = obj.optInt("averageRpm", 0),
                            peakRpm = obj.optInt("peakRpm", 0),
                            estimatedCalories = sanitizeFiniteDouble(obj.optDouble("estimatedCalories", 0.0)),
                            bestStreak = obj.optInt("bestStreak", 0),
                            trips = obj.optInt("trips", 0),
                            formScore = obj.optInt("formScore", 0),
                            beatSyncScore = obj.optInt("beatSyncScore", 0),
                            detectedBpm = obj.optInt("detectedBpm", 0),
                            comboCount = obj.optInt("comboCount", 0),
                            ropeTypeLabel = obj.optString("ropeTypeLabel", "Speed Cable"),
                            moveBreakdown = movesMap,
                            avgJumpHeightCm = sanitizeFiniteFloat(obj.optDouble("avgJumpHeightCm", 0.0).toFloat()),
                            avgGctMs = obj.optInt("avgGctMs", 0),
                            avgRsi = sanitizeFiniteFloat(obj.optDouble("avgRsi", 0.0).toFloat()),
                            postWorkoutBpm = obj.optInt("postWorkoutBpm", 0),
                            hrr60DropBpm = obj.optInt("hrr60DropBpm", 0),
                            topTripCause = obj.optString("topTripCause", ""),
                            sessionSource = sessionSource
                        )
                    }.getOrNull()?.let { add(it) }
                }
            }.sortedByDescending { it.timestampMillis }
        } catch (_: Exception) {
            null
        }
    }

    private fun writeSessionsAtomically(sessions: List<WorkoutSession>) {
        try {
            storageFile.parentFile?.mkdirs()
            val array = JSONArray()
            for (s in sessions) {
                val movesObj = JSONObject()
                for ((k, v) in s.moveBreakdown) {
                    if (v > 0) movesObj.put(k, v)
                }
                val obj = JSONObject().apply {
                    put("id", s.id)
                    put("timestampMillis", s.timestampMillis)
                    put("modeLabel", s.modeLabel)
                    put("modeType", s.modeType.name)
                    put("jumpCount", s.jumpCount)
                    put("durationMs", s.durationMs)
                    put("averageRpm", s.averageRpm)
                    put("peakRpm", s.peakRpm)
                    put("estimatedCalories", sanitizeFiniteDouble(s.estimatedCalories))
                    put("bestStreak", s.bestStreak)
                    put("trips", s.trips)
                    put("formScore", s.formScore)
                    put("beatSyncScore", s.beatSyncScore)
                    put("detectedBpm", s.detectedBpm)
                    put("comboCount", s.comboCount)
                    put("ropeTypeLabel", s.ropeTypeLabel)
                    put("avgJumpHeightCm", if (s.avgJumpHeightCm.isFinite()) s.avgJumpHeightCm.toDouble() else 0.0)
                    put("avgGctMs", s.avgGctMs)
                    put("avgRsi", if (s.avgRsi.isFinite()) s.avgRsi.toDouble() else 0.0)
                    put("postWorkoutBpm", s.postWorkoutBpm)
                    put("hrr60DropBpm", s.hrr60DropBpm)
                    put("topTripCause", s.topTripCause)
                    put("sessionSource", s.sessionSource.name)
                    if (movesObj.length() > 0) {
                        put("moveBreakdown", movesObj)
                    }
                }
                array.put(obj)
            }
            val serialized = array.toString()
            FileOutputStream(tempFile).use { out ->
                out.write(serialized.toByteArray(Charsets.UTF_8))
                out.flush()
                runCatching { out.fd.sync() }
            }
            if (storageFile.exists()) {
                runCatching { storageFile.copyTo(backupFile, overwrite = true) }
            }
            if (!tempFile.renameTo(storageFile)) {
                tempFile.copyTo(storageFile, overwrite = true)
            }
        } catch (_: Exception) {
            // Preserve existing files if storage is full
        } finally {
            if (tempFile.exists()) {
                runCatching { tempFile.delete() }
            }
        }
    }

    companion object {
        private const val MAX_SESSIONS = 5_000
        private val jsonSyncExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "jumpvex-history-json").apply { isDaemon = true }
        }

        internal fun sanitizeFiniteDouble(value: Double): Double =
            if (value.isFinite()) value else 0.0

        internal fun sanitizeFiniteFloat(value: Float): Float =
            if (value.isFinite()) value else 0f

        internal fun sanitizeCsvField(raw: String): String =
            raw.replace('"', '\'').replace('\r', ' ').replace('\n', ' ')

        internal fun formatBackupCsv(sessions: List<WorkoutSession>): String {
            val sb = StringBuilder(4096)
            sb.append("date_utc,mode,jumps,duration_sec,avg_rpm,peak_rpm,calories_kcal,best_streak,trips,form_score,beat_sync_pct,bpm,combos,rope_type,tricks\n")
            val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).apply {
                timeZone = TimeZone.getTimeZone("UTC")
            }
            for (s in sessions) {
                val tricksStr = s.moveBreakdown.entries.joinToString(";") { "${it.key}:${it.value}" }
                sb.append(fmt.format(Date(s.timestampMillis))).append(',')
                    .append('"').append(sanitizeCsvField(s.modeLabel)).append('"').append(',')
                    .append(s.jumpCount).append(',')
                    .append(s.durationMs / 1000L).append(',')
                    .append(s.averageRpm).append(',')
                    .append(s.peakRpm).append(',')
                    .append(String.format(Locale.US, "%.1f", sanitizeFiniteDouble(s.estimatedCalories))).append(',')
                    .append(s.bestStreak).append(',')
                    .append(s.trips).append(',')
                    .append(s.formScore).append(',')
                    .append(s.beatSyncScore).append(',')
                    .append(s.detectedBpm).append(',')
                    .append(s.comboCount).append(',')
                    .append('"').append(sanitizeCsvField(s.ropeTypeLabel)).append('"').append(',')
                    .append('"').append(sanitizeCsvField(tricksStr)).append('"').append('\n')
            }
            return sb.toString()
        }

        internal fun parseWorkoutModeType(raw: String?): WorkoutModeType {
            val name = raw?.trim()
            if (name.isNullOrEmpty()) return WorkoutModeType.FREE
            return runCatching { WorkoutModeType.valueOf(name) }
                .getOrDefault(WorkoutModeType.FREE)
        }

        private fun calendarDayKey(cal: Calendar): Int =
            cal.get(Calendar.YEAR) * 1_000 + cal.get(Calendar.DAY_OF_YEAR)

        fun computeStats(sessions: List<WorkoutSession>): CumulativeStats =
            computeStatsAt(sessions, System.currentTimeMillis(), TimeZone.getDefault())

        internal fun computeStatsAt(
            sessions: List<WorkoutSession>,
            nowMs: Long,
            timeZone: TimeZone = TimeZone.getDefault()
        ): CumulativeStats {
            if (sessions.isEmpty()) return CumulativeStats()

            val todayCal = Calendar.getInstance(timeZone).apply {
                timeInMillis = nowMs
                set(Calendar.HOUR_OF_DAY, 0)
                set(Calendar.MINUTE, 0)
                set(Calendar.SECOND, 0)
                set(Calendar.MILLISECOND, 0)
            }
            val todayKey = calendarDayKey(todayCal)
            val sessionCal = Calendar.getInstance(timeZone)

            var todayJumps = 0
            var best30s = 0
            var totalDoubleUnders = 0
            val activeDayKeys = HashSet<Int>()

            for (s in sessions) {
                sessionCal.timeInMillis = s.timestampMillis
                val sessionDayKey = calendarDayKey(sessionCal)
                if (sessionDayKey == todayKey) {
                    todayJumps += s.jumpCount
                }
                if (s.durationMs in 25_000L..35_000L) {
                    if (s.jumpCount > best30s) best30s = s.jumpCount
                }
                totalDoubleUnders += (s.moveBreakdown["Double Under"] ?: 0) +
                    (s.moveBreakdown["DOUBLE_UNDER"] ?: 0) +
                    (s.moveBreakdown["Triple Under"] ?: 0) * 2

                activeDayKeys.add(sessionDayKey)
            }

            // Compute consecutive day streak (active today OR yesterday keeps streak alive; DST-safe)
            var dayStreak = 0
            val cursor = (todayCal.clone() as Calendar)
            if (!activeDayKeys.contains(calendarDayKey(cursor))) {
                cursor.add(Calendar.DAY_OF_YEAR, -1)
            }
            while (activeDayKeys.contains(calendarDayKey(cursor))) {
                dayStreak++
                cursor.add(Calendar.DAY_OF_YEAR, -1)
            }

            return CumulativeStats(
                totalSessions = sessions.size,
                totalJumps = sessions.sumOf { it.jumpCount },
                totalDurationMs = sessions.sumOf { it.durationMs },
                totalCalories = sessions.sumOf { sanitizeFiniteDouble(it.estimatedCalories) },
                allTimeBestStreak = sessions.maxOf { it.bestStreak },
                activeDayStreak = dayStreak,
                todayJumps = todayJumps,
                highestSingleSessionJumps = sessions.maxOf { it.jumpCount },
                fastestPeakRpm = sessions.maxOf { it.peakRpm },
                bestFormScore = sessions.maxOf { it.formScore },
                best30sSprintJumps = best30s,
                totalDoubleUnders = totalDoubleUnders,
                gearWearRopeRevs = sessions.sumOf { it.jumpCount } + totalDoubleUnders
            )
        }
    }
}
