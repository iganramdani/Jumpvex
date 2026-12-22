package com.jumpropeai.debug

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.jumpropeai.BuildConfig
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import kotlinx.coroutines.Dispatchers
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.roundToLong

data class PerfStats(
    val liveFps: Int = 0,
    val aiProcessUs: Int = 0,
    val usedHeapMb: Int = 0,
    val loggedRows: Int = 0,
    val lastSavedLogPath: String? = null
)

/**
 * Zero-GC Unlimited Diagnostic Telemetry Logger for Jumpvex (v14).
 *
 * - Pure integer fixed-point formatting (`appendFixed`) eliminates 11x `String.format` allocations per frame.
 * - Background IO chunk flushing eliminates Main-Thread disk write jank during live workouts.
 * - Automatic stale temp-file pruning prevents `cacheDir/shared_cards` bloat.
 */
class SessionDiagnosticLogger {

    companion object {
        private const val FLUSH_EVERY_ROWS = 60
        private const val RELATIVE_LOG_DIR = "Documents/Jumpvex/DebugLogs"
        private const val STALE_CACHE_MAX_AGE_MS = 24L * 60L * 60L * 1000L
        private const val HEADER =
            "ts_ms,fps,ai_us,heap_mb,jumps,airborne,move,form_score,bpm,sync_pct," +
                "sh_ratio,ank_sep,ank_dy,kn_asym,vlx_vrx,hip_vx,hip_std,l_pitch,r_pitch,v_yaw_l,v_yaw_r," +
                "neural_prob,rope_vis,clean_whip,pose_ms"

        private const val IO_THREAD_NAME = "JumpvexDiagLog"
        private val sharedIoExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, IO_THREAD_NAME).apply { isDaemon = true }
        }

        internal fun uniqueZipEntryName(rawName: String, usedNames: MutableSet<String>): String {
            if (usedNames.add(rawName)) return rawName
            val dot = rawName.lastIndexOf('.')
            val base = if (dot > 0) rawName.substring(0, dot) else rawName
            val ext = if (dot > 0) rawName.substring(dot) else ""
            var suffix = 1
            while (true) {
                val candidate = "${base}_${suffix}${ext}"
                if (usedNames.add(candidate)) return candidate
                suffix++
            }
        }

        fun pruneStaleSharedCache(context: Context) {
            runCatching {
                val shareDir = File(context.cacheDir, "shared_cards")
                if (!shareDir.exists()) return
                val cutoff = System.currentTimeMillis() - STALE_CACHE_MAX_AGE_MS
                shareDir.listFiles()?.forEach { f ->
                    if (f.isFile && f.lastModified() < cutoff) {
                        runCatching { f.delete() }
                    }
                }
            }
        }

        /**
         * Persists a full crash/error diagnostic log (device info, ABI, app version, stage, filename,
         * and full stack trace) to `Documents/Jumpvex/DebugLogs/Jumpvex_Error_<timestamp>.log` and Logcat.
         */
        fun saveErrorLog(
            context: Context,
            stage: String,
            fileName: String,
            throwable: Throwable
        ): String? {
            android.util.Log.e("JumpvexDiagnostics", "[$stage] Failed on $fileName", throwable)
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val logName = "Jumpvex_Error_${stage}_${stamp}.log"
            val payload = buildString {
                appendLine("=== Jumpvex Full Error Diagnostic Log ===")
                appendLine("Timestamp: ${SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(Date())}")
                appendLine("App Version: ${BuildConfig.VERSION_NAME} (code=${BuildConfig.VERSION_CODE}, debug=${BuildConfig.DEBUG})")
                appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE}, API ${Build.VERSION.SDK_INT})")
                appendLine("ABIs: ${Build.SUPPORTED_ABIS.joinToString(", ")}")
                appendLine("Stage: $stage")
                appendLine("Target File: $fileName")
                appendLine("Exception: ${throwable.javaClass.name}: ${throwable.message}")
                appendLine()
                appendLine("--- Full Stack Trace ---")
                appendLine(throwable.stackTraceToString())
            }
            return runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val values = ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, logName)
                        put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, RELATIVE_LOG_DIR)
                    }
                    val uri = context.contentResolver.insert(MediaStore.Files.getContentUri("external"), values)
                    val outStream = if (uri != null) context.contentResolver.openOutputStream(uri) else null
                    if (outStream != null) {
                        outStream.use { it.write(payload.toByteArray(Charsets.UTF_8)) }
                        return@runCatching "$RELATIVE_LOG_DIR/$logName"
                    }
                }
                val dir = File(context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "DebugLogs").apply { mkdirs() }
                val outFile = File(dir, logName)
                outFile.writeText(payload, Charsets.UTF_8)
                outFile.absolutePath
            }.getOrNull()
        }

        /**
         * Shares a single CSV log directly or bundles multiple batch CSV logs into a single
         * timestamped `.zip` archive in `cacheDir/shared_cards` for 1-tap sharing!
         */
        fun shareLogsOrBatchZip(context: Context, files: List<File>): Boolean {
            val valid = files.filter { it.exists() && it.length() > 0L }.distinctBy { it.absolutePath }
            if (valid.isEmpty()) return false
            return runCatching {
                if (valid.size == 1) {
                    shareSingleFile(context, valid[0], "text/csv", "Jumpvex Telemetry Log (${Build.MODEL})")
                } else {
                    val outDir = File(context.cacheDir, "shared_cards").apply { mkdirs() }
                    val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                    val zipFile = File(outDir, "Jumpvex_BatchLogs_${valid.size}videos_${stamp}.zip")
                    java.util.zip.ZipOutputStream(FileOutputStream(zipFile)).use { zos ->
                        val buf = ByteArray(8192)
                        val usedNames = HashSet<String>(valid.size)
                        for (f in valid) {
                            zos.putNextEntry(java.util.zip.ZipEntry(uniqueZipEntryName(f.name, usedNames)))
                            FileInputStream(f).use { fis ->
                                var n: Int
                                while (fis.read(buf).also { n = it } > 0) {
                                    zos.write(buf, 0, n)
                                }
                            }
                            zos.closeEntry()
                        }
                    }
                    shareSingleFile(
                        context,
                        zipFile,
                        "application/zip",
                        "Jumpvex Batch Telemetry Logs (${valid.size} videos)"
                    )
                }
                true
            }.getOrDefault(false)
        }

        private fun shareSingleFile(context: Context, file: File, mimeType: String, subject: String) {
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                file
            )
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = mimeType
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, subject)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            val chooser = Intent.createChooser(intent, subject).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(chooser)
        }
    }

    private val fileLock = Any()
    private val bufferLock = Any()
    private val chunkBuffer = StringBuilder(8192)
    private var activeCacheFile: File? = null
    private var activeFileName: String = ""
    @Volatile
    private var rowCount = 0
    private var bufferedRows = 0
    private var alreadyAutoSaved = false

    fun startSession(
        context: Context,
        modeLabel: String,
        sensorLabel: String,
        filePrefix: String = "Live"
    ) {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val safePrefix = filePrefix
            .replace(Regex("[^A-Za-z0-9_-]"), "_")
            .take(36)
            .ifBlank { "Session" }
        val fileName = "Jumpvex_${safePrefix}_${stamp}.csv"

        val outDir = File(context.cacheDir, "shared_cards").apply { mkdirs() }
        val file = File(outDir, fileName)

        synchronized(bufferLock) {
            chunkBuffer.setLength(0)
            rowCount = 0
            bufferedRows = 0
            alreadyAutoSaved = false
            activeFileName = fileName
            activeCacheFile = file
        }

        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
        val headerBlock = buildString {
            append("# Jumpvex Diagnostic Log (v18.1 Hybrid Pose)\n")
            append("# App: v${BuildConfig.VERSION_NAME} (code ${BuildConfig.VERSION_CODE})\n")
            append("# Device: ${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE}, SDK ${Build.VERSION.SDK_INT})\n")
            append("# RustCore: nativeLoaded=${JumpvexNativeBridge.isAvailable()}\n")
            append("# Mode: $modeLabel | Sensor: $sensorLabel | Started: $ts\n")
            append(HEADER).append('\n')
        }
        val appCtx = context.applicationContext
        sharedIoExecutor.execute {
            synchronized(fileLock) {
                runCatching { file.writeText(headerBlock) }
            }
            pruneStaleSharedCache(appCtx)
        }
    }

    fun recordFrame(
        tsMs: Long,
        fps: Int,
        aiUs: Int,
        heapMb: Int,
        jumps: Int,
        isAirborne: Boolean,
        moveName: String,
        formScore: Int,
        bpm: Int,
        syncPct: Int,
        shRatio: Float,
        ankSep: Float,
        ankDy: Float,
        knAsym: Float,
        vLxTimesVRx: Float,
        hipVx: Float,
        hipStd: Float,
        lPitch: Float,
        rPitch: Float,
        vYawL: Float,
        vYawR: Float,
        neuralProb: Float = 0f,
        ropeVisEnergy: Float = 0f,
        cleanWhipEnergy: Float = 0f,
        poseMs: Float = 0f
    ) {
        var fileToFlush: File? = null
        var payloadToFlush: String? = null
        synchronized(bufferLock) {
            chunkBuffer.append(tsMs).append(',')
                .append(fps).append(',')
                .append(aiUs).append(',')
                .append(heapMb).append(',')
                .append(jumps).append(',')
                .append(if (isAirborne) 1 else 0).append(',')
                .append(moveName).append(',')
                .append(formScore).append(',')
                .append(bpm).append(',')
                .append(syncPct).append(',')
            appendFixed2(chunkBuffer, shRatio).append(',')
            appendFixed2(chunkBuffer, ankSep).append(',')
            appendFixed2(chunkBuffer, ankDy).append(',')
            appendFixed2(chunkBuffer, knAsym).append(',')
            appendFixed2(chunkBuffer, vLxTimesVRx).append(',')
            appendFixed2(chunkBuffer, hipVx).append(',')
            appendFixed3(chunkBuffer, hipStd).append(',')
            appendFixed2(chunkBuffer, lPitch).append(',')
            appendFixed2(chunkBuffer, rPitch).append(',')
            appendFixed2(chunkBuffer, vYawL).append(',')
            appendFixed2(chunkBuffer, vYawR).append(',')
            appendFixed2(chunkBuffer, neuralProb).append(',')
            appendFixed2(chunkBuffer, ropeVisEnergy).append(',')
            appendFixed2(chunkBuffer, cleanWhipEnergy).append(',')
            appendFixed2(chunkBuffer, poseMs).append('\n')

            rowCount++
            bufferedRows++
            alreadyAutoSaved = false

            if (bufferedRows >= FLUSH_EVERY_ROWS) {
                val file = activeCacheFile
                if (file != null && chunkBuffer.isNotEmpty()) {
                    fileToFlush = file
                    payloadToFlush = chunkBuffer.toString()
                    chunkBuffer.setLength(0)
                    bufferedRows = 0
                }
            }
        }
        val flushFile = fileToFlush
        val flushPayload = payloadToFlush
        if (flushFile != null && flushPayload != null) {
            sharedIoExecutor.execute {
                synchronized(fileLock) {
                    runCatching {
                        FileOutputStream(flushFile, true).use { fos ->
                            fos.write(flushPayload.toByteArray(Charsets.UTF_8))
                        }
                    }
                }
            }
        }
    }

    fun loggedRowCount(): Int = rowCount

    /**
     * Appends the final authoritative session summary (including active-window RPM, trips,
     * Visual Rope Passes, neural confidence, and v18.1 Pose Backend / GPU Fallback / Idle-Skip /
     * Realtime-Factor telemetry) before flushing.
     */
    fun recordFinalSummary(
        activeEngine: String,
        finalJumps: Int,
        avgRpm: Int,
        peakRpm: Int,
        rightFootJudgeScore: Int = 0,
        buzzerWindowLabel: String = "None",
        trips: Int = 0,
        visualRopePasses: Int = 0,
        neuralConfPct: Int = 0,
        poseBackend: String = "",
        gpuFallbackReason: String? = null,
        sourceFps: Float = 0f,
        poseStrided: Boolean = false,
        totalDecodedFrames: Int = 0,
        pass0SkippedFrames: Int = 0,
        poseInferredFrames: Int = 0,
        meanPoseMs: Float = 0f,
        wallTimeMs: Long = 0L,
        realtimeFactor: Float = 0f
    ) {
        synchronized(bufferLock) {
            chunkBuffer.append("# Final Summary: Engine=").append(activeEngine)
                .append(" | FinalJumps=").append(finalJumps)
                .append(" | AvgRPM=").append(avgRpm)
                .append(" | PeakRPM=").append(peakRpm)
                .append(" | RightFootJudge=").append(rightFootJudgeScore)
                .append(" | Buzzer=").append(buzzerWindowLabel)
                .append(" | Trips=").append(trips)
                .append(" | VisRopePasses=").append(visualRopePasses)
                .append(" | NeuralConf=").append(neuralConfPct).append("%")
            if (poseBackend.isNotBlank()) {
                chunkBuffer.append(" | PoseBackend=").append(poseBackend)
            }
            if (!gpuFallbackReason.isNullOrBlank()) {
                chunkBuffer.append(" | GpuFallback=").append(gpuFallbackReason)
            }
            if (totalDecodedFrames > 0 || wallTimeMs > 0L) {
                chunkBuffer.append(" | SrcFPS=")
                appendFixed2(chunkBuffer, sourceFps)
                chunkBuffer.append(" | Strided=").append(poseStrided)
                    .append(" | Decoded=").append(totalDecodedFrames)
                    .append(" | IdleSkipped=").append(pass0SkippedFrames)
                    .append(" | PoseInferred=").append(poseInferredFrames)
                    .append(" | MeanPoseMs=")
                appendFixed2(chunkBuffer, meanPoseMs)
                chunkBuffer.append(" | WallMs=").append(wallTimeMs)
                    .append(" | RealtimeFactor=")
                appendFixed2(chunkBuffer, realtimeFactor)
            }
            chunkBuffer.append('\n')
            bufferedRows++
            alreadyAutoSaved = false
        }
    }

    private fun drainPendingAsyncWrites() {
        if (Thread.currentThread().name == IO_THREAD_NAME) return
        runCatching {
            sharedIoExecutor.submit { }.get()
        }
    }

    private fun flushChunkSync() {
        // Drain any queued header/chunk tasks on sharedIoExecutor first so FIFO write order is preserved.
        drainPendingAsyncWrites()
        var file: File? = null
        var pending: String? = null
        synchronized(bufferLock) {
            file = activeCacheFile
            if (file != null && chunkBuffer.isNotEmpty()) {
                pending = chunkBuffer.toString()
                chunkBuffer.setLength(0)
                bufferedRows = 0
            }
        }
        val targetFile = file ?: return
        val payload = pending ?: return
        synchronized(fileLock) {
            runCatching {
                FileOutputStream(targetFile, true).use { fos ->
                    fos.write(payload.toByteArray(Charsets.UTF_8))
                }
            }
        }
    }

    fun autoSaveToDebugFolder(context: Context): String? {
        if (rowCount == 0) return null
        flushChunkSync()
        val file: File
        val fileName: String
        synchronized(bufferLock) {
            file = activeCacheFile ?: return null
            fileName = activeFileName
            if (alreadyAutoSaved) return "$RELATIVE_LOG_DIR/$fileName"
        }
        val savedPath = synchronized(fileLock) {
            if (!file.exists()) return null
            saveFileToDebugFolder(context, file, fileName)
        }
        if (savedPath != null) {
            synchronized(bufferLock) {
                if (activeCacheFile == file && activeFileName == fileName) {
                    alreadyAutoSaved = true
                }
            }
        }
        return savedPath
    }

    fun activeLogFile(): File? = synchronized(bufferLock) { activeCacheFile }?.takeIf { it.exists() }

    /**
     * Flushes any pending in-memory rows and reads at most the last [maxLines] / [maxBytes]
     * from [activeCacheFile] on [Dispatchers.IO] without allocating per-frame log buffers.
     */
    suspend fun flushAndReadTailLines(
        maxLines: Int = 5_000,
        maxBytes: Int = 1_048_576
    ): List<String> = kotlinx.coroutines.withContext(Dispatchers.IO) {
        flushChunkSync()
        val file = synchronized(bufferLock) { activeCacheFile } ?: return@withContext emptyList()
        synchronized(fileLock) {
            if (!file.exists()) return@withContext emptyList()
            runCatching {
                val len = file.length()
                if (len <= 0L) return@runCatching emptyList<String>()
                val readLen = minOf(len, maxBytes.toLong()).toInt()
                val startOffset = len - readLen
                val bytes = ByteArray(readLen)
                java.io.RandomAccessFile(file, "r").use { raf ->
                    raf.seek(startOffset)
                    raf.readFully(bytes)
                }
                val text = String(bytes, Charsets.UTF_8)
                val allLines = text.split('\n').let { lines ->
                    if (startOffset > 0L && lines.size > 1) lines.drop(1) else lines
                }.filter { it.isNotEmpty() }
                if (allLines.size > maxLines) allLines.takeLast(maxLines) else allLines
            }.getOrDefault(emptyList())
        }
    }

    fun exportToFile(context: Context): File? {
        if (rowCount == 0) return null
        flushChunkSync()
        autoSaveToDebugFolder(context)
        return synchronized(bufferLock) { activeCacheFile }?.takeIf { it.exists() }
    }

    fun shareLogFile(context: Context, file: File) {
        shareLogsOrBatchZip(context, listOf(file))
    }

    private fun saveFileToDebugFolder(context: Context, sourceFile: File, fileName: String): String? {
        return runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
                    put(MediaStore.MediaColumns.MIME_TYPE, "text/csv")
                    put(MediaStore.MediaColumns.RELATIVE_PATH, RELATIVE_LOG_DIR)
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
                val resolver = context.contentResolver
                val collection = MediaStore.Files.getContentUri("external")
                val uri = resolver.insert(collection, values) ?: return null
                val outStream = resolver.openOutputStream(uri)
                if (outStream == null) {
                    runCatching { resolver.delete(uri, null, null) }
                    return null
                }
                try {
                    outStream.use { out ->
                        FileInputStream(sourceFile).use { input ->
                            input.copyTo(out)
                        }
                    }
                } catch (_: Exception) {
                    runCatching { resolver.delete(uri, null, null) }
                    return null
                }
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                "$RELATIVE_LOG_DIR/$fileName"
            } else {
                val dir = File(
                    context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS),
                    "Jumpvex/DebugLogs"
                ).apply { mkdirs() }
                val dest = File(dir, fileName)
                sourceFile.copyTo(dest, overwrite = true)
                dest.absolutePath
            }
        }.getOrNull()
    }

    private fun appendFixed2(sb: StringBuilder, v: Float): StringBuilder {
        val scaledF = v * 100f
        if (!scaledF.isFinite()) return sb.append("0.00")
        val scaled = scaledF.roundToLong().coerceIn(Long.MIN_VALUE + 1L, Long.MAX_VALUE)
        if (scaled < 0L) sb.append('-')
        val a = abs(scaled)
        val whole = a / 100L
        val frac = a % 100L
        sb.append(whole).append('.')
        if (frac < 10L) sb.append('0')
        return sb.append(frac)
    }

    private fun appendFixed3(sb: StringBuilder, v: Float): StringBuilder {
        val scaledF = v * 1000f
        if (!scaledF.isFinite()) return sb.append("0.000")
        val scaled = scaledF.roundToLong().coerceIn(Long.MIN_VALUE + 1L, Long.MAX_VALUE)
        if (scaled < 0L) sb.append('-')
        val a = abs(scaled)
        val whole = a / 1000L
        val frac = a % 1000L
        sb.append(whole).append('.')
        if (frac < 100L) sb.append('0')
        if (frac < 10L) sb.append('0')
        return sb.append(frac)
    }
}
