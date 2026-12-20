package com.jumpropeai.debug

import android.content.Context
import android.content.Intent

/**
 * Compile-time no-op stub for `release` and `ossBenchmark` builds.
 * With `const val isEnabled = false` and empty methods, R8 Full Mode inlines and
 * strips 100% of DevBlackBox call sites and dev-only UI blocks to 0 bytes.
 */
object DevBlackBox {
    const val isEnabled: Boolean = false

    fun init(context: Context) {}

    fun log(
        pipe: String,
        event: String,
        details: Map<String, Any?> = emptyMap(),
        urgentFlush: Boolean = false
    ) {}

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
    ) {}

    fun logUiTap(target: String, detail: String? = null) {}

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
    ) {}

    fun logError(pipe: String, stage: String, throwable: Throwable) {}

    fun logMemoryTrim(level: Int) {}

    fun logWriterStats(pipe: String = "SYS") {}

    fun flushNow() {}

    fun droppedCount(): Long = 0L

    fun copyLastEventsText(maxLines: Int = 100): String = ""

    fun saveToDocuments(context: Context): String? = null

    fun createShareIntent(context: Context): Intent? = null
}
