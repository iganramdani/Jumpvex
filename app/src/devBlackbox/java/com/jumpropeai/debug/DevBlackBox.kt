package com.jumpropeai.debug

import android.app.ActivityManager
import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Debug
import android.os.Environment
import android.os.StrictMode
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.jumpropeai.BuildConfig
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Pure-JVM testable bounded non-blocking JSONL queue & file rotator.
 * Guarantees caller threads (Main/Camera/ONNX) never block on disk I/O or lock contention.
 */
internal class BlackBoxQueueWriter(
    private val logDir: File,
    private val maxFileBytes: Long = DEFAULT_MAX_FILE_BYTES,
    private val maxSessionFiles: Int = DEFAULT_MAX_SESSION_FILES,
    queueCapacity: Int = DEFAULT_QUEUE_CAPACITY,
    private val flushIntervalMs: Long = DEFAULT_FLUSH_INTERVAL_MS
) {
    private data class Record(val line: String, val urgentFlush: Boolean)

    private val queue = ArrayBlockingQueue<Record>(queueCapacity)
    private val ringLock = Any()
    private val recentLines = ArrayDeque<String>(RING_CAPACITY)
    private val droppedCounter = AtomicLong(0L)
    private val running = AtomicBoolean(false)
    private val fileLock = Any()

    @Volatile
    private var activeFile: File? = null
    private var activeStream: BufferedOutputStream? = null
    @Volatile
    private var activeBytes: Long = 0L
    private var nextOpenRetryAtMs: Long = 0L
    private var workerThread: Thread? = null

    fun start(sessionStamp: String? = null) {
        if (!running.compareAndSet(false, true)) return
        val initialStamp = sessionStamp ?: formatStamp()
        val t = Thread({ drainLoop(initialStamp) }, "JumpvexBlackBoxIO").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
        workerThread = t
        t.start()
    }

    fun offerLine(jsonLine: String, urgentFlush: Boolean = false): Boolean {
        synchronized(ringLock) {
            if (recentLines.size >= RING_CAPACITY) recentLines.removeFirst()
            recentLines.addLast(jsonLine)
        }
        val accepted = queue.offer(Record(jsonLine, urgentFlush))
        if (!accepted) {
            droppedCounter.incrementAndGet()
        }
        return accepted
    }

    fun writeDirectAndFlush(jsonLine: String) {
        synchronized(ringLock) {
            if (recentLines.size >= RING_CAPACITY) recentLines.removeFirst()
            recentLines.addLast(jsonLine)
        }
        synchronized(fileLock) {
            runCatching {
                drainPendingLocked()
                writeBytesLocked(jsonLine)
                activeStream?.flush()
            }
        }
    }

    fun flushBlocking() {
        synchronized(fileLock) {
            runCatching {
                drainPendingLocked()
                activeStream?.flush()
            }
        }
    }

    fun stopAndFlush() {
        running.set(false)
        workerThread?.interrupt()
        flushBlocking()
        synchronized(fileLock) {
            runCatching { activeStream?.close() }
            activeStream = null
        }
    }

    fun droppedCount(): Long = droppedCounter.get()

    fun queueSize(): Int = queue.size

    fun currentBytes(): Long = activeBytes

    fun currentFile(): File? = activeFile

    fun snapshotRecentLines(maxLines: Int = RING_CAPACITY): List<String> = synchronized(ringLock) {
        val count = maxLines.coerceIn(1, RING_CAPACITY)
        if (recentLines.size <= count) recentLines.toList()
        else recentLines.toList().takeLast(count)
    }

    private fun drainLoop(initialStamp: String) {
        synchronized(fileLock) {
            runCatching {
                logDir.mkdirs()
                pruneOldSessions()
                openNewFileLocked(initialStamp)
            }
        }
        var lastFlushMs = System.currentTimeMillis()
        while (running.get() || queue.isNotEmpty()) {
            val rec = try {
                queue.poll(250L, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                if (!running.get()) break else null
            }
            val nowMs = System.currentTimeMillis()
            if (rec != null) {
                synchronized(fileLock) {
                    runCatching {
                        writeBytesLocked(rec.line)
                        var urgent = rec.urgentFlush
                        var batch = 0
                        while (batch < 64) {
                            val next = queue.poll() ?: break
                            writeBytesLocked(next.line)
                            if (next.urgentFlush) urgent = true
                            batch++
                        }
                        if (urgent || (nowMs - lastFlushMs) >= flushIntervalMs) {
                            activeStream?.flush()
                            lastFlushMs = nowMs
                        }
                    }
                }
            } else if ((nowMs - lastFlushMs) >= flushIntervalMs) {
                synchronized(fileLock) {
                    runCatching { activeStream?.flush() }
                }
                lastFlushMs = nowMs
            }
        }
        flushBlocking()
    }

    private fun drainPendingLocked() {
        while (true) {
            val next = queue.poll() ?: break
            writeBytesLocked(next.line)
        }
    }

    private fun writeBytesLocked(line: String) {
        if (activeStream == null) {
            openNewFileLocked(formatStamp())
        }
        if (activeStream == null) return
        val bytes = (line + "\n").toByteArray(Charsets.UTF_8)
        if (activeBytes + bytes.size > maxFileBytes && activeBytes > 0L) {
            runCatching { activeStream?.flush(); activeStream?.close() }
            activeStream = null
            pruneOldSessions()
            openNewFileLocked(formatStamp())
        }
        val targetStream = activeStream ?: return
        try {
            targetStream.write(bytes)
            activeBytes += bytes.size
        } catch (t: Throwable) {
            runCatching { targetStream.close() }
            activeStream = null
            nextOpenRetryAtMs = System.currentTimeMillis() + OPEN_FAILURE_BACKOFF_MS
            throw t
        }
    }

    private fun openNewFileLocked(stamp: String) {
        val nowMs = System.currentTimeMillis()
        if (nowMs < nextOpenRetryAtMs) return
        val opened = runCatching {
            logDir.mkdirs()
            var candidate = File(logDir, "blackbox_${stamp}.jsonl")
            var idx = 1
            while (candidate.exists()) {
                candidate = File(logDir, "blackbox_${stamp}_${idx}.jsonl")
                idx++
            }
            val stream = BufferedOutputStream(FileOutputStream(candidate, true), 16_384)
            activeStream = stream
            activeFile = candidate
            activeBytes = candidate.length()
            nextOpenRetryAtMs = 0L
            pruneOldSessions()
        }
        if (opened.isFailure) {
            nextOpenRetryAtMs = nowMs + OPEN_FAILURE_BACKOFF_MS
        }
    }

    internal fun pruneOldSessions() {
        val files = logDir.listFiles { f -> f.isFile && f.name.startsWith("blackbox_") && f.name.endsWith(".jsonl") }
            ?.sortedBy { it.lastModified() }
            ?: return
        val excess = files.size - maxSessionFiles
        if (excess > 0) {
            for (i in 0 until excess) {
                if (files[i] != activeFile) {
                    runCatching { files[i].delete() }
                }
            }
        }
    }

    companion object {
        const val DEFAULT_MAX_FILE_BYTES = 5L * 1024L * 1024L
        const val DEFAULT_MAX_SESSION_FILES = 5
        const val DEFAULT_QUEUE_CAPACITY = 4096
        const val DEFAULT_FLUSH_INTERVAL_MS = 1000L
        const val RING_CAPACITY = 500
        private const val OPEN_FAILURE_BACKOFF_MS = 5_000L

        private fun formatStamp(): String =
            SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
    }
}

/**
 * [SIG-13] Dev-only Active Advance Black-Box Flight Recorder (compiled ONLY in `devRelease` and `debug`).
 *
 * - Non-blocking `ArrayBlockingQueue.offer()` hot path (Zero ANR / zero lock contention).
 * - Internal append-only `.jsonl` in `files/blackbox/` with 5 MB x 5 session auto-rotation.
 * - Android 11+/12+ (`API 30+`) `ApplicationExitInfo` (`prev_exit`) + Global `UncaughtExceptionHandler`.
 * - 1-Tap Export to `Documents/Jumpvex/DebugLogs/` (`MediaStore`), Android Share Sheet, or Copy Last 100.
 */
object DevBlackBox {
    const val isEnabled: Boolean = true

    private const val RELATIVE_EXPORT_DIR = "Documents/Jumpvex/DebugLogs"
    private const val PUBLIC_SYNC_MIN_INTERVAL_MS = 2_000L
    private val initialized = AtomicBoolean(false)
    @Volatile
    private var appContext: Context? = null
    @Volatile
    private var writer: BlackBoxQueueWriter? = null
    private var lastHeartbeatWallMs = AtomicLong(0L)
    private val lastPublicSyncWallMs = AtomicLong(0L)
    private val publicSyncScheduled = AtomicBoolean(false)
    private val publicSyncPending = AtomicBoolean(false)
    private val publicSyncLock = Any()
    private var activePublicUri: Uri? = null
    private var activePublicSourceName: String? = null
    private val publicSyncExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "JumpvexBlackBoxSync").apply { isDaemon = true }
    }

    fun init(context: Context) {
        if (!initialized.compareAndSet(false, true)) return
        val appCtx = context.applicationContext
        appContext = appCtx
        val dir = File(appCtx.filesDir, "blackbox")
        val w = BlackBoxQueueWriter(logDir = dir)
        writer = w
        w.start()

        // Non-crashing StrictMode log-only guard in dev builds to spot accidental Main-Thread disk I/O
        runCatching {
            StrictMode.setThreadPolicy(
                StrictMode.ThreadPolicy.Builder()
                    .detectDiskReads()
                    .detectDiskWrites()
                    .penaltyLog()
                    .build()
            )
        }

        val rt = Runtime.getRuntime()
        val heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
        val nativeMb = (Debug.getNativeHeapAllocatedSize() / (1024L * 1024L)).toInt()
        log(
            pipe = "SYS",
            event = "session_start",
            details = mapOf(
                "versionName" to BuildConfig.VERSION_NAME,
                "versionCode" to BuildConfig.VERSION_CODE,
                "buildType" to BuildConfig.BUILD_TYPE,
                "device" to "${Build.MANUFACTURER} ${Build.MODEL}",
                "android" to Build.VERSION.RELEASE,
                "sdkInt" to Build.VERSION.SDK_INT,
                "abis" to Build.SUPPORTED_ABIS.joinToString(","),
                "heapMb" to heapMb,
                "nativeMb" to nativeMb
            ),
            urgentFlush = true
        )

        installCrashHandler()
        capturePreviousProcessExitAsync(appCtx)
    }

    private fun installCrashHandler() {
        val prevHandler = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            runCatching {
                val rt = Runtime.getRuntime()
                val heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
                val nativeMb = (Debug.getNativeHeapAllocatedSize() / (1024L * 1024L)).toInt()
                val line = formatJsonLine(
                    tsMs = System.currentTimeMillis(),
                    pipe = "CRASH",
                    event = "uncaught_exception",
                    details = mapOf(
                        "thread" to thread.name,
                        "exception" to throwable.javaClass.name,
                        "message" to (throwable.message ?: ""),
                        "heapMb" to heapMb,
                        "nativeMb" to nativeMb,
                        "dropped" to droppedCount(),
                        "trace" to throwable.stackTraceToString().take(4096)
                    )
                )
                // Flush directly to private blackbox file only; avoid blocking MediaStore IPC on crashing thread.
                writer?.writeDirectAndFlush(line)
            }
            prevHandler?.uncaughtException(thread, throwable)
        }
    }

    private fun capturePreviousProcessExitAsync(appCtx: Context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return
        Thread({
            runCatching {
                val am = appCtx.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return@runCatching
                val reasons = am.getHistoricalProcessExitReasons(appCtx.packageName, 0, 3)
                for (info in reasons) {
                    val traceSnippet = runCatching {
                        info.traceInputStream?.bufferedReader(Charsets.UTF_8)?.use { reader ->
                            val buf = CharArray(2048)
                            val n = reader.read(buf)
                            if (n > 0) String(buf, 0, n) else ""
                        } ?: ""
                    }.getOrDefault("")
                    log(
                        pipe = "EXIT",
                        event = "prev_exit",
                        details = mapOf(
                            "pid" to info.pid,
                            "reason" to exitReasonLabel(info.reason),
                            "reasonCode" to info.reason,
                            "status" to info.status,
                            "importance" to info.importance,
                            "pssKb" to info.pss,
                            "rssKb" to info.rss,
                            "exitTsMs" to info.timestamp,
                            "desc" to (info.description ?: ""),
                            "trace" to traceSnippet
                        ),
                        urgentFlush = true
                    )
                }
            }
        }, "JumpvexExitInfo").apply { isDaemon = true }.start()
    }

    private fun exitReasonLabel(reason: Int): String = when (reason) {
        1 -> "EXIT_SELF"
        2 -> "SIGNALED"
        3 -> "LOW_MEMORY"
        4 -> "CRASH"
        5 -> "CRASH_NATIVE"
        6 -> "ANR"
        7 -> "INITIALIZATION_FAILURE"
        8 -> "PERMISSION_CHANGE"
        9 -> "EXCESSIVE_RESOURCE_USAGE"
        10 -> "USER_REQUESTED"
        11 -> "USER_STOPPED"
        12 -> "DEPENDENCY_DIED"
        13 -> "OTHER"
        else -> "UNKNOWN_$reason"
    }

    fun log(
        pipe: String,
        event: String,
        details: Map<String, Any?> = emptyMap(),
        urgentFlush: Boolean = false
    ) {
        val w = writer ?: return
        val line = formatJsonLine(System.currentTimeMillis(), pipe, event, details)
        w.offerLine(line, urgentFlush)
        if (urgentFlush) schedulePublicDocumentsSync(force = true)
    }

    fun logQuick(
        pipe: String,
        event: String,
        k1: String,
        v1: Any?,
        k2: String? = null,
        v2: Any? = null,
        k3: String? = null,
        v3: Any? = null,
        urgentFlush: Boolean = false
    ) {
        val w = writer ?: return
        val sb = StringBuilder(160)
        sb.append("{\"t\":").append(System.currentTimeMillis())
            .append(",\"p\":\"").append(escapeJson(pipe))
            .append("\",\"e\":\"").append(escapeJson(event))
            .append("\",\"d\":{")
        appendKv(sb, k1, v1, first = true)
        if (k2 != null) appendKv(sb, k2, v2, first = false)
        if (k3 != null) appendKv(sb, k3, v3, first = false)
        sb.append("}}")
        w.offerLine(sb.toString(), urgentFlush)
        if (urgentFlush) schedulePublicDocumentsSync(force = true)
    }

    fun logUiTap(target: String, detail: String? = null) {
        if (detail != null) {
            logQuick("UI", "tap", "target", target, "detail", detail)
        } else {
            logQuick("UI", "tap", "target", target)
        }
    }

    fun logLiveHeartbeat(
        fps: Int,
        poseMs: Float,
        jvxMs: Float,
        pJump: Float,
        pActive: Float,
        jumps: Int,
        rpm: Int,
        heapMb: Int,
        nativeMb: Int
    ) {
        val nowMs = System.currentTimeMillis()
        val prev = lastHeartbeatWallMs.get()
        if (nowMs - prev < 1000L || !lastHeartbeatWallMs.compareAndSet(prev, nowMs)) return
        val w = writer ?: return
        val sb = StringBuilder(220)
        sb.append("{\"t\":").append(nowMs)
            .append(",\"p\":\"LIVE\",\"e\":\"heartbeat\",\"d\":{")
            .append("\"fps\":").append(fps)
            .append(",\"poseMs\":").append(fmt2(poseMs))
            .append(",\"jvxMs\":").append(fmt2(jvxMs))
            .append(",\"pJump\":").append(fmt3(pJump))
            .append(",\"pActive\":").append(fmt3(pActive))
            .append(",\"jumps\":").append(jumps)
            .append(",\"rpm\":").append(rpm)
            .append(",\"heapMb\":").append(heapMb)
            .append(",\"nativeMb\":").append(nativeMb)
            .append(",\"dropped\":").append(droppedCount())
            .append("}}")
        w.offerLine(sb.toString(), urgentFlush = false)
    }

    fun logError(pipe: String, stage: String, throwable: Throwable) {
        log(
            pipe = pipe,
            event = "error",
            details = mapOf(
                "stage" to stage,
                "exception" to throwable.javaClass.simpleName,
                "message" to (throwable.message ?: "")
            ),
            urgentFlush = true
        )
    }

    fun logMemoryTrim(level: Int) {
        val rt = Runtime.getRuntime()
        val heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
        val nativeMb = (Debug.getNativeHeapAllocatedSize() / (1024L * 1024L)).toInt()
        log(
            pipe = "SYS",
            event = "memory_trim",
            details = mapOf(
                "level" to level,
                "heapMb" to heapMb,
                "nativeMb" to nativeMb,
                "dropped" to droppedCount()
            ),
            urgentFlush = level >= 15
        )
    }

    fun logWriterStats(pipe: String = "SYS") {
        val w = writer ?: return
        val rt = Runtime.getRuntime()
        val heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
        val nativeMb = (Debug.getNativeHeapAllocatedSize() / (1024L * 1024L)).toInt()
        log(
            pipe = pipe,
            event = "writer_stats",
            details = mapOf(
                "dropped" to w.droppedCount(),
                "queueSize" to w.queueSize(),
                "fileBytes" to w.currentBytes(),
                "ringCap" to BlackBoxQueueWriter.RING_CAPACITY,
                "heapMb" to heapMb,
                "nativeMb" to nativeMb
            ),
            urgentFlush = true
        )
    }

    fun flushNow() {
        writer?.flushBlocking()
    }

    fun droppedCount(): Long = writer?.droppedCount() ?: 0L

    fun copyLastEventsText(maxLines: Int = 100): String {
        val lines = writer?.snapshotRecentLines(maxLines).orEmpty()
        return lines.joinToString("\n")
    }

    private fun schedulePublicDocumentsSync(force: Boolean = false) {
        val ctx = appContext ?: return
        val nowMs = System.currentTimeMillis()
        val prevMs = lastPublicSyncWallMs.get()
        if (!force && nowMs - prevMs < PUBLIC_SYNC_MIN_INTERVAL_MS) return
        if (!force && !lastPublicSyncWallMs.compareAndSet(prevMs, nowMs)) return
        if (force) lastPublicSyncWallMs.set(nowMs)
        publicSyncPending.set(true)
        if (!publicSyncScheduled.compareAndSet(false, true)) return
        val submitted = runCatching {
            publicSyncExecutor.execute {
                try {
                    while (publicSyncPending.getAndSet(false)) {
                        runCatching { saveToDocuments(ctx) }
                    }
                } finally {
                    publicSyncScheduled.set(false)
                    if (publicSyncPending.get()) {
                        schedulePublicDocumentsSync(force = true)
                    }
                }
            }
        }
        if (submitted.isFailure) {
            publicSyncScheduled.set(false)
        }
    }

    fun saveToDocuments(context: Context): String? {
        val w = writer ?: return null
        w.flushBlocking()
        val src = w.currentFile() ?: return null
        if (!src.exists()) return null
        val exportName = if (src.name.endsWith(".txt")) src.name else "${src.name}.txt"
        return synchronized(publicSyncLock) {
            runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val resolver = context.contentResolver
                    val existing = activePublicUri
                    if (existing != null && activePublicSourceName == src.name) {
                        val updated = runCatching {
                            val outStream = resolver.openOutputStream(existing, "wt")
                            if (outStream != null) {
                                outStream.use { dst ->
                                    FileInputStream(src).use { inp -> inp.copyTo(dst) }
                                }
                                true
                            } else {
                                false
                            }
                        }.getOrDefault(false)
                        if (updated) {
                            return@runCatching "$RELATIVE_EXPORT_DIR/$exportName"
                        }
                        activePublicUri = null
                        activePublicSourceName = null
                    }
                    val values = ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, exportName)
                        put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, RELATIVE_EXPORT_DIR)
                        put(MediaStore.MediaColumns.IS_PENDING, 1)
                    }
                    val uri = resolver.insert(MediaStore.Files.getContentUri("external"), values)
                    if (uri != null) {
                        val outStream = resolver.openOutputStream(uri)
                        if (outStream != null) {
                            try {
                                outStream.use { dst ->
                                    FileInputStream(src).use { inp -> inp.copyTo(dst) }
                                }
                                values.clear()
                                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                                resolver.update(uri, values, null, null)
                                activePublicUri = uri
                                activePublicSourceName = src.name
                                return@runCatching "$RELATIVE_EXPORT_DIR/$exportName"
                            } catch (t: Throwable) {
                                runCatching { resolver.delete(uri, null, null) }
                                throw t
                            }
                        } else {
                            runCatching { resolver.delete(uri, null, null) }
                        }
                    }
                }
                val fallbackDir = File(context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS), "DebugLogs").apply { mkdirs() }
                val dstFile = File(fallbackDir, exportName)
                try {
                    src.copyTo(dstFile, overwrite = true)
                    dstFile.absolutePath
                } catch (t: Throwable) {
                    runCatching { dstFile.delete() }
                    throw t
                }
            }.getOrNull()
        }
    }

    fun createShareIntent(context: Context): Intent? {
        val w = writer ?: return null
        w.flushBlocking()
        val src = w.currentFile() ?: return null
        if (!src.exists()) return null
        val shareName = if (src.name.endsWith(".txt")) src.name else "${src.name}.txt"
        return runCatching {
            val shareDir = File(context.cacheDir, "shared_cards").apply { mkdirs() }
            val dst = File(shareDir, shareName)
            try {
                src.copyTo(dst, overwrite = true)
            } catch (t: Throwable) {
                runCatching { dst.delete() }
                throw t
            }
            val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", dst)
            Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "Jumpvex Dev Black-Box (${src.name})")
                clipData = ClipData.newRawUri(null, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        }.getOrNull()
    }

    internal fun formatJsonLine(
        tsMs: Long,
        pipe: String,
        event: String,
        details: Map<String, Any?>
    ): String {
        val sb = StringBuilder(128 + details.size * 24)
        sb.append("{\"t\":").append(tsMs)
            .append(",\"p\":\"").append(escapeJson(pipe))
            .append("\",\"e\":\"").append(escapeJson(event))
            .append("\",\"d\":{")
        var first = true
        for ((k, v) in details) {
            appendKv(sb, k, v, first)
            first = false
        }
        sb.append("}}")
        return sb.toString()
    }

    private fun appendKv(sb: StringBuilder, key: String, value: Any?, first: Boolean) {
        if (!first) sb.append(',')
        sb.append('"').append(escapeJson(key)).append("\":")
        when (value) {
            null -> sb.append("null")
            is Boolean -> sb.append(value)
            is Int, is Long, is Short, is Byte -> sb.append(value)
            is Float -> sb.append(if (value.isFinite()) fmt3(value) else "null")
            is Double -> sb.append(if (value.isFinite()) String.format(Locale.US, "%.4f", value) else "null")
            else -> sb.append('"').append(escapeJson(value.toString())).append('"')
        }
    }

    private fun fmt2(v: Float): String = if (v.isFinite()) String.format(Locale.US, "%.2f", v) else "0.00"
    private fun fmt3(v: Float): String = if (v.isFinite()) String.format(Locale.US, "%.3f", v) else "0.000"

    internal fun escapeJson(raw: String): String {
        val sb = StringBuilder(raw.length + 8)
        for (i in raw.indices) {
            when (val c = raw[i]) {
                '\\' -> sb.append("\\\\")
                '"' -> sb.append("\\\"")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (c.code < 0x20) sb.append(' ') else sb.append(c)
            }
        }
        return sb.toString()
    }
}
