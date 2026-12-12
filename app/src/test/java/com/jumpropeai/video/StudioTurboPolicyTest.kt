package com.jumpropeai.video

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StudioTurboPolicyTest {

    @Test
    fun gpuDelegateAlwaysUsesSingleWorkerForEglAffinity() {
        assertEquals(
            1,
            StudioTurboPolicy.computeAdaptiveCpuWorkers(
                availableProcessors = 8,
                totalRamMb = 12_000L,
                durationMs = 60_000L,
                isCpuFallback = false
            )
        )
    }

    @Test
    fun adaptiveCpuWorkersScaleSafelyAcrossDeviceTiers() {
        // Redmi Note 9 / Helio G85 (8 cores, 4 GB RAM, 30s clip) -> 2 workers
        assertEquals(
            2,
            StudioTurboPolicy.computeAdaptiveCpuWorkers(
                availableProcessors = 8,
                totalRamMb = 3_800L,
                durationMs = 30_000L,
                isCpuFallback = true
            )
        )
        // Mid-high 8 GB RAM (8 cores, 30s clip) -> 3 workers
        assertEquals(
            3,
            StudioTurboPolicy.computeAdaptiveCpuWorkers(
                availableProcessors = 8,
                totalRamMb = 8_000L,
                durationMs = 30_000L,
                isCpuFallback = true
            )
        )
        // Flagship 12 GB RAM (8 cores, 30s clip) -> 4 workers
        assertEquals(
            4,
            StudioTurboPolicy.computeAdaptiveCpuWorkers(
                availableProcessors = 8,
                totalRamMb = 12_000L,
                durationMs = 30_000L,
                isCpuFallback = true
            )
        )
        // Low-RAM 2 GB device stays at 1 worker to prevent OOM
        assertEquals(
            1,
            StudioTurboPolicy.computeAdaptiveCpuWorkers(
                availableProcessors = 8,
                totalRamMb = 2_048L,
                durationMs = 30_000L,
                isCpuFallback = true
            )
        )
        // Short clip (< 8s) avoids cold-start overhead of extra workers
        assertEquals(
            1,
            StudioTurboPolicy.computeAdaptiveCpuWorkers(
                availableProcessors = 8,
                totalRamMb = 12_000L,
                durationMs = 6_000L,
                isCpuFallback = true
            )
        )
    }

    @Test
    fun buildTimeChunksCoversFullTimelineContiguouslyWithoutOverlap() {
        val chunks = StudioTurboPolicy.buildTimeChunks(durationMs = 30_000L, workerCount = 3)
        assertEquals(3, chunks.size)
        assertEquals(0L, chunks[0].first)
        assertEquals(9_999L, chunks[0].last)
        assertEquals(10_000L, chunks[1].first)
        assertEquals(19_999L, chunks[1].last)
        assertEquals(20_000L, chunks[2].first)
        assertEquals(Long.MAX_VALUE, chunks[2].last)
        for (i in 0 until chunks.size - 1) {
            assertEquals(chunks[i].last + 1L, chunks[i + 1].first)
        }
    }

    @Test
    fun minFrameStepCapsStandardAndAutoTo30FpsWhileKeepingIjrcAt60Fps() {
        assertEquals(28L, StudioTurboPolicy.computeTargetMinFrameStepMs(VideoStudioMode.AUTO_HYBRID))
        assertEquals(28L, StudioTurboPolicy.computeTargetMinFrameStepMs(VideoStudioMode.FREESTYLE_TRICKS))
        assertEquals(14L, StudioTurboPolicy.computeTargetMinFrameStepMs(VideoStudioMode.IJRC_COMPETITION))
    }

    @Test
    fun formatAnalyzingStageShowsBackendWorkersAndLatency() {
        assertEquals(
            "Analyzing Video (CPU x2 | 92ms/f)...",
            StudioTurboPolicy.formatAnalyzingStage(isCpuFallback = true, workerCount = 2, avgPoseMs = 92.4f)
        )
        assertEquals(
            "Analyzing Video (GPU | 31ms/f)...",
            StudioTurboPolicy.formatAnalyzingStage(isCpuFallback = false, workerCount = 1, avgPoseMs = 31.1f)
        )
        val noMs = StudioTurboPolicy.formatAnalyzingStage(isCpuFallback = true, workerCount = 3, avgPoseMs = 0f)
        assertTrue(noMs.contains("CPU x3"))
    }
}
