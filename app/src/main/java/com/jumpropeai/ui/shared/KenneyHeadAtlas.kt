package com.jumpropeai.ui.shared

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Pure-Kotlin 1:1 asset path specification for Kenney.nl CC0 HD character heads.
 * Directly verifiable in JVM unit tests without Android runtime dependencies.
 */
object KenneyHeadSpec {
    private const val BASE_DIR = "characters/kenney"

    fun assetPrefixFor(style: SkeletonStyle): String? = when (style) {
        SkeletonStyle.CYBER_ROBOT -> "robot"
        SkeletonStyle.KENNEY_ADVENTURER -> "male_adv"
        SkeletonStyle.KENNEY_ATHLETE -> "female_per"
        SkeletonStyle.KENNEY_ZOMBIE -> "zombie"
        else -> null
    }

    fun assetPathFor(style: SkeletonStyle, isAirborne: Boolean): String? {
        val prefix = assetPrefixFor(style) ?: return null
        val suffix = if (isAirborne) "headFocus.png" else "head.png"
        return "$BASE_DIR/${prefix}_$suffix"
    }

    fun allRequiredAssetPaths(): List<String> {
        val out = ArrayList<String>(8)
        for (style in SkeletonStyle.entries) {
            assetPathFor(style, isAirborne = false)?.let { out.add(it) }
            assetPathFor(style, isAirborne = true)?.let { out.add(it) }
        }
        return out
    }
}

/**
 * Process-wide, thread-safe, zero-GC-on-draw cache for Kenney.nl CC0 HD character head bitmaps.
 *
 * Contracts:
 * - Retains strictly `context.applicationContext` (never an `Activity` reference).
 * - Never calls `recycle()` on cached bitmaps so concurrent Compose UI thread + Media3 background
 *   GL thread reads remain 100% crash-free.
 * - `prewarmBlocking` executes strictly once under `synchronized(this)` and publishes `fastCache`
 *   via a volatile release (`prewarmed = true`) paired with a volatile acquire in `getIfLoaded()`.
 * - `getIfLoaded()` never performs disk I/O or heap allocation on the draw pass.
 */
object KenneyHeadAtlas {

    // Pre-allocated O(1) lookup table (style.ordinal * 2 + airborneBit) for zero-GC draw-pass reads
    private val fastCache = arrayOfNulls<Bitmap>(SkeletonStyle.entries.size * 2)

    @Volatile
    private var prewarmed = false

    val isPrewarmed: Boolean
        get() = prewarmed

    /**
     * Asynchronously decodes all 8 Kenney CC0 HD head PNGs (~38 KB total) on [Dispatchers.IO].
     */
    suspend fun prewarm(context: Context) {
        if (prewarmed) return
        val appContext = context.applicationContext
        withContext(Dispatchers.IO) {
            prewarmBlocking(appContext)
        }
    }

    /**
     * Synchronous pre-warm for background export threads (never call on Android main/UI thread).
     * Synchronized with double-checked locking so concurrent Compose IO + Media3 GL threads
     * never decode the same PNG assets twice.
     */
    fun prewarmBlocking(context: Context) {
        if (prewarmed) return
        val appContext = context.applicationContext
        synchronized(this) {
            if (prewarmed) return
            val assets = appContext.assets
            for (style in SkeletonStyle.entries) {
                for (airborneIdx in 0..1) {
                    val isAirborne = airborneIdx == 1
                    val path = KenneyHeadSpec.assetPathFor(style, isAirborne) ?: continue
                    val decoded = runCatching {
                        assets.open(path).use { stream ->
                            BitmapFactory.decodeStream(stream)
                        }
                    }.getOrNull()
                    if (decoded != null) {
                        fastCache[style.ordinal * 2 + airborneIdx] = decoded
                    }
                }
            }
            // Volatile release establishes happens-before edge for all fastCache writes on ARM64
            prewarmed = true
        }
    }

    /**
     * Non-blocking, zero-allocation lookup safe for Compose `Canvas` and Media3 `BitmapOverlay`.
     * Returns `null` if not yet pre-warmed or missing (caller falls back to crisp vector head).
     */
    fun getIfLoaded(style: SkeletonStyle, isAirborne: Boolean): Bitmap? {
        if (!prewarmed) return null
        val idx = style.ordinal * 2 + if (isAirborne) 1 else 0
        val bmp = fastCache[idx] ?: return null
        return if (!bmp.isRecycled) bmp else null
    }
}
