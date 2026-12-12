package com.jumpropeai.video

import kotlin.math.roundToInt

/**
 * Adaptive Video Studio Heavy VAR acceleration policy.
 *
 * Balances wall-clock speedup against Android big.LITTLE core topology, hardware
 * MediaCodec decoder limits, and 4 GB RAM safety ceilings:
 * - GPU delegate keeps 1 worker (strict single-thread EGL affinity on Mali/Adreno).
 * - CPU fallback scales adaptively across 2..4 parallel contiguous time chunks so
 *   RunningMode.VIDEO smart ROI tracking stays 100% intact within each chunk.
 */
object StudioTurboPolicy {

    const val MIN_PARALLEL_DURATION_MS = 8_000L
    const val MIN_THREE_WORKER_DURATION_MS = 12_000L
    const val MIN_FOUR_WORKER_DURATION_MS = 20_000L
    const val MAX_PARALLEL_WORKERS = 4

    fun computeTargetMinFrameStepMs(studioMode: VideoStudioMode): Long = when (studioMode) {
        VideoStudioMode.IJRC_COMPETITION -> 14L // Up to 60 FPS native for ultra-sprints
        VideoStudioMode.AUTO_HYBRID -> 28L      // Clean 30 FPS cap before Pose AI on 60 FPS clips
        else -> 28L                             // Clean 30 FPS native
    }

    fun computeAdaptiveCpuWorkers(
        availableProcessors: Int,
        totalRamMb: Long,
        durationMs: Long,
        isCpuFallback: Boolean
    ): Int {
        if (!isCpuFallback) return 1
        if (durationMs < MIN_PARALLEL_DURATION_MS) return 1
        if (availableProcessors < 6 || totalRamMb < 3_200L) return 1

        val ramCap = when {
            totalRamMb >= 10_000L -> 4
            totalRamMb >= 6_500L -> 3
            else -> 2
        }
        val cpuCap = when {
            availableProcessors >= 8 && totalRamMb >= 10_000L -> 4
            availableProcessors >= 8 -> 3
            else -> 2
        }
        val durCap = when {
            durationMs >= MIN_FOUR_WORKER_DURATION_MS -> 4
            durationMs >= MIN_THREE_WORKER_DURATION_MS -> 3
            else -> 2
        }
        return minOf(ramCap, cpuCap, durCap).coerceIn(1, MAX_PARALLEL_WORKERS)
    }

    /**
     * Splits [0, durationMs) into contiguous non-overlapping [startMs, endExclusiveMs) chunks.
     * The final chunk uses Long.MAX_VALUE as its upper bound so tail frames up to EOS are never clipped.
     */
    fun buildTimeChunks(durationMs: Long, workerCount: Int): List<LongRange> {
        val safeWorkers = workerCount.coerceIn(1, MAX_PARALLEL_WORKERS)
        val safeDuration = durationMs.coerceAtLeast(1L)
        if (safeWorkers == 1) {
            return listOf(0L..Long.MAX_VALUE)
        }
        val step = (safeDuration / safeWorkers.toLong()).coerceAtLeast(1L)
        val chunks = ArrayList<LongRange>(safeWorkers)
        for (i in 0 until safeWorkers) {
            val start = i.toLong() * step
            val end = if (i == safeWorkers - 1) Long.MAX_VALUE else ((i + 1).toLong() * step - 1L).coerceAtLeast(start)
            chunks.add(start..end)
        }
        return chunks
    }

    fun formatAnalyzingStage(
        isCpuFallback: Boolean,
        workerCount: Int,
        avgPoseMs: Float
    ): String {
        val workers = workerCount.coerceAtLeast(1)
        val backend = if (isCpuFallback) {
            if (workers > 1) "CPU x$workers" else "CPU"
        } else {
            "GPU"
        }
        val msPart = if (avgPoseMs.isFinite() && avgPoseMs > 0.5f) {
            " | ${avgPoseMs.roundToInt()}ms/f"
        } else {
            ""
        }
        return "Analyzing Video ($backend$msPart)..."
    }
}
