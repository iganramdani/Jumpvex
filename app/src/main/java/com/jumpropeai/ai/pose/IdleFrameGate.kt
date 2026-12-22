package com.jumpropeai.ai.pose

import com.jumpropeai.audio.FluxSample
import kotlin.math.abs

enum class GateDecision {
    ACTIVE,
    SKIP_IDLE,
    HEARTBEAT
}

/**
 * Pure-Kotlin single-pass inline idle-frame gate for Video Studio Heavy VAR.
 *
 * Combines:
 * 1. Coarse 8x8 block-max Y-plane luma difference (stride = 4, unsigned byte masking) so even
 *    a small/distant athlete occupying < 10% of the frame triggers on subtle pre-jump wind-up.
 * 2. Pre-decoded 200 Hz audio spectral flux (`maxOf(wideHigh, high1, mid)` within `[t - 40ms, t + 40ms]`),
 *    with automatic lowered visual threshold when `!hadAudio` (muted video).
 * 3. Initial 500 ms active lock, 1000 ms post-roll cooldown (protects trips/pauses), and 1 Hz heartbeat.
 */
class IdleFrameGate(
    private val hadAudio: Boolean,
    private val enabled: Boolean = true,
    private val initialLockMs: Long = DEFAULT_INITIAL_LOCK_MS,
    private val postRollCooldownMs: Long = DEFAULT_POST_ROLL_COOLDOWN_MS,
    private val heartbeatIntervalMs: Long = DEFAULT_HEARTBEAT_INTERVAL_MS,
    private val visualWakeThresholdOverride: Float? = null
) {
    companion object {
        const val DEFAULT_INITIAL_LOCK_MS = 500L
        const val DEFAULT_POST_ROLL_COOLDOWN_MS = 1000L
        const val DEFAULT_HEARTBEAT_INTERVAL_MS = 1000L
        const val VISUAL_WAKE_WITH_AUDIO = 7.5f
        const val VISUAL_WAKE_MUTED = 5.0f
        const val AUDIO_FLUX_WAKE_THRESHOLD = 0.25f
        const val VISUAL_MIN_FOR_AUDIO_WAKE = 2.0f
        const val AUDIO_WINDOW_HALF_MS = 40L
        private const val GRID_CELLS = 8
        private const val PIXEL_STRIDE = 4
    }

    private val visualWakeThreshold: Float =
        visualWakeThresholdOverride?.takeIf { it.isFinite() && it > 0f }
            ?: if (hadAudio) VISUAL_WAKE_WITH_AUDIO else VISUAL_WAKE_MUTED

    private var prevYPlane: ByteArray? = null
    private var prevWidth: Int = 0
    private var prevHeight: Int = 0

    private var firstTsMs: Long = -1L
    private var lastActiveTriggerMs: Long = -1L
    private var lastHeartbeatMs: Long = -1L
    private var audioCursor: Int = 0

    var totalEvaluated: Int = 0
        private set
    var totalSkipped: Int = 0
        private set
    var lastBlockMaxDiff: Float = 0f
        private set

    fun evaluate(
        timestampMs: Long,
        yPlane: ByteArray,
        width: Int,
        height: Int,
        audioFlux200Hz: List<FluxSample>
    ): GateDecision {
        totalEvaluated++
        if (!enabled) {
            return GateDecision.ACTIVE
        }

        if (firstTsMs < 0L || timestampMs < firstTsMs || timestampMs < lastActiveTriggerMs) {
            firstTsMs = timestampMs
            lastActiveTriggerMs = timestampMs
            lastHeartbeatMs = timestampMs
            audioCursor = 0
            snapshotPrevY(yPlane, width, height)
            return GateDecision.ACTIVE
        }

        val blockMax = computeBlockMaxLumaDiff(yPlane, width, height)
        lastBlockMaxDiff = blockMax
        snapshotPrevY(yPlane, width, height)

        val audioPeak = if (hadAudio && audioFlux200Hz.isNotEmpty()) {
            queryAudioPeakFlux(timestampMs, audioFlux200Hz)
        } else {
            0f
        }

        val inInitialLock = (timestampMs - firstTsMs) < initialLockMs
        val triggered = inInitialLock ||
            blockMax >= visualWakeThreshold ||
            (hadAudio && audioPeak >= AUDIO_FLUX_WAKE_THRESHOLD && blockMax >= VISUAL_MIN_FOR_AUDIO_WAKE)

        if (triggered) {
            lastActiveTriggerMs = timestampMs
            lastHeartbeatMs = timestampMs
            return GateDecision.ACTIVE
        }

        if (timestampMs - lastActiveTriggerMs <= postRollCooldownMs) {
            lastHeartbeatMs = timestampMs
            return GateDecision.ACTIVE
        }

        if (timestampMs - lastHeartbeatMs >= heartbeatIntervalMs) {
            lastHeartbeatMs = timestampMs
            return GateDecision.HEARTBEAT
        }

        totalSkipped++
        return GateDecision.SKIP_IDLE
    }

    private fun snapshotPrevY(yPlane: ByteArray, width: Int, height: Int) {
        val needed = width * height
        if (needed <= 0 || yPlane.size < needed) return
        val existing = prevYPlane
        if (existing == null || existing.size != needed) {
            prevYPlane = yPlane.copyOf(needed)
        } else {
            System.arraycopy(yPlane, 0, existing, 0, needed)
        }
        prevWidth = width
        prevHeight = height
    }

    internal fun computeBlockMaxLumaDiff(cur: ByteArray, width: Int, height: Int): Float {
        val prev = prevYPlane ?: return Float.MAX_VALUE
        if (width != prevWidth || height != prevHeight || width <= 0 || height <= 0) {
            return Float.MAX_VALUE
        }
        val needed = width * height
        if (cur.size < needed || prev.size < needed) return Float.MAX_VALUE

        val bw = maxOf(1, width / GRID_CELLS)
        val bh = maxOf(1, height / GRID_CELLS)
        val stride = if (width <= 240 || height <= 240) 2 else PIXEL_STRIDE
        var maxBlockAvg = 0f

        for (by in 0 until GRID_CELLS) {
            val yStart = by * bh
            val yEnd = if (by == GRID_CELLS - 1) height else minOf(height, yStart + bh)
            if (yStart >= yEnd) continue
            for (bx in 0 until GRID_CELLS) {
                val xStart = bx * bw
                val xEnd = if (bx == GRID_CELLS - 1) width else minOf(width, xStart + bw)
                if (xStart >= xEnd) continue

                var sum = 0
                var count = 0
                var y = yStart
                while (y < yEnd) {
                    val rowOffset = y * width
                    var x = xStart
                    while (x < xEnd) {
                        val idx = rowOffset + x
                        sum += abs((cur[idx].toInt() and 0xFF) - (prev[idx].toInt() and 0xFF))
                        count++
                        x += stride
                    }
                    y += stride
                }
                if (count > 0) {
                    val avg = sum.toFloat() / count.toFloat()
                    if (avg > maxBlockAvg) maxBlockAvg = avg
                }
            }
        }
        return maxBlockAvg
    }

    private fun queryAudioPeakFlux(timestampMs: Long, samples: List<FluxSample>): Float {
        val winStart = timestampMs - AUDIO_WINDOW_HALF_MS
        val winEnd = timestampMs + AUDIO_WINDOW_HALF_MS
        val n = samples.size
        if (audioCursor > n) audioCursor = n
        while (audioCursor > 0 && samples[audioCursor - 1].timestampMs >= winStart) {
            audioCursor--
        }
        while (audioCursor < n && samples[audioCursor].timestampMs < winStart) {
            audioCursor++
        }
        var peak = 0f
        var idx = audioCursor
        while (idx < n && samples[idx].timestampMs <= winEnd) {
            val s = samples[idx]
            val wh = if (s.wideHigh.isFinite()) s.wideHigh else 0f
            val h1 = if (s.high1.isFinite()) s.high1 else 0f
            val md = if (s.mid.isFinite()) s.mid else 0f
            val v = maxOf(wh, h1, md)
            if (v > peak) peak = v
            idx++
        }
        return peak
    }
}
