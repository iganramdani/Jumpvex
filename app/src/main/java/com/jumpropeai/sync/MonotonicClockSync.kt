package com.jumpropeai.sync

import kotlin.math.abs

/**
 * [SIG-02] Unified Monotonic Clock Synchronizer (Zero-GC Hot-Path).
 *
 * Aligns both CameraX (`ImageProxy.imageInfo.timestamp`) and AudioRecord
 * (`AudioRecord.getTimestamp(..., TIMEBASE_BOOTTIME)`) onto a single
 * `SystemClock.elapsedRealtimeNanos()` (`CLOCK_BOOTTIME`) timebase with zero
 * object allocations per frame.
 */
class MonotonicClockSync {

    private var cameraDomainOffsetNs: Long = 0L
    private var hasCameraDomainOffset: Boolean = false
    private var domainOffsetConfidence: Int = 0
    private var lastCameraTimestampNs: Long = 0L

    private var lastAudioTimestampMs: Long = 0L

    fun reset() {
        cameraDomainOffsetNs = 0L
        hasCameraDomainOffset = false
        domainOffsetConfidence = 0
        lastCameraTimestampNs = 0L
        lastAudioTimestampMs = 0L
    }

    /**
     * Resolves a CameraX `imageInfo.timestamp` onto the `elapsedRealtimeNanos()` (`CLOCK_BOOTTIME`) domain.
     *
     * - If `imageTimestampNs <= 0`, falls back safely to `elapsedRealtimeNs`.
     * - If the Camera2 HAL reports `CLOCK_MONOTONIC` (differs from `elapsedRealtimeNs` by > 500 ms),
     *   locks a constant domain offset on the first frame so inter-frame sensor cadence (`dt`) is
     *   preserved without scheduling jitter while staying aligned to `CLOCK_BOOTTIME`.
     * - Guarantees strictly non-decreasing (monotonic) output.
     */
    fun resolveCameraTimestampNs(imageTimestampNs: Long, elapsedRealtimeNs: Long): Long {
        val candidateNs = if (imageTimestampNs <= 0L) {
            elapsedRealtimeNs
        } else {
            val rawDiffNs = elapsedRealtimeNs - imageTimestampNs
            if (!hasCameraDomainOffset) {
                if (abs(rawDiffNs) > DOMAIN_MISMATCH_THRESHOLD_NS) {
                    cameraDomainOffsetNs = rawDiffNs
                    domainOffsetConfidence = 1
                } else {
                    cameraDomainOffsetNs = 0L
                    domainOffsetConfidence = DOMAIN_LOCK_CONFIRM_FRAMES
                }
                hasCameraDomainOffset = true
            } else if (domainOffsetConfidence < DOMAIN_LOCK_CONFIRM_FRAMES) {
                // Guard against cold-start frame #0 stalls (> 500 ms) masquerading as clock-domain mismatch.
                if (abs(rawDiffNs) <= DOMAIN_MISMATCH_THRESHOLD_NS) {
                    cameraDomainOffsetNs = 0L
                    domainOffsetConfidence = DOMAIN_LOCK_CONFIRM_FRAMES
                } else if (abs(rawDiffNs - cameraDomainOffsetNs) <= DOMAIN_CONSISTENCY_TOLERANCE_NS) {
                    domainOffsetConfidence++
                } else {
                    cameraDomainOffsetNs = rawDiffNs
                    domainOffsetConfidence = 1
                }
            }
            val appliedOffsetNs = if (domainOffsetConfidence >= DOMAIN_LOCK_CONFIRM_FRAMES) {
                cameraDomainOffsetNs
            } else {
                0L
            }
            imageTimestampNs + appliedOffsetNs
        }

        val monotonicNs = if (lastCameraTimestampNs > 0L && candidateNs < lastCameraTimestampNs) {
            lastCameraTimestampNs
        } else {
            candidateNs
        }
        lastCameraTimestampNs = monotonicNs
        return monotonicNs
    }

    /**
     * Resolves the exact hardware capture timestamp (in `elapsedRealtime` milliseconds) for the
     * latest audio frame read from `AudioRecord`.
     *
     * Uses `AudioTimestamp.framePosition` + `AudioTimestamp.nanoTime` (`TIMEBASE_BOOTTIME`) and
     * projects forward/backward by `(totalFramesRead - hwFramePosition) / sampleRate` to eliminate
     * 15–40 ms OS thread scheduling jitter.
     *
     * Falls back monotonically to `fallbackElapsedNs / 1_000_000L` when HAL timestamp is unavailable.
     */
    fun resolveAudioTimestampMs(
        totalFramesRead: Long,
        sampleRate: Int,
        hwFramePosition: Long,
        hwNanoTime: Long,
        hwValid: Boolean,
        fallbackElapsedNs: Long
    ): Long {
        val candidateNs = if (hwValid && hwNanoTime > 0L && sampleRate > 0) {
            val sr = sampleRate.toLong()
            val frameDelta = totalFramesRead - hwFramePosition
            val wholeSec = frameDelta / sr
            if (abs(wholeSec) <= MAX_FRAME_DELTA_SEC) {
                val remFrames = frameDelta % sr
                val deltaNs = wholeSec * 1_000_000_000L + (remFrames * 1_000_000_000L) / sr
                val projectedNs = hwNanoTime + deltaNs
                // Sanity-guard against wildly corrupted HAL timestamps (> 2 s away from fallback)
                if (abs(fallbackElapsedNs - projectedNs) <= MAX_HW_SANITY_DRIFT_NS) {
                    projectedNs
                } else {
                    fallbackElapsedNs
                }
            } else {
                fallbackElapsedNs
            }
        } else {
            fallbackElapsedNs
        }

        val candidateMs = candidateNs / 1_000_000L
        val monotonicMs = if (lastAudioTimestampMs > 0L && candidateMs < lastAudioTimestampMs) {
            lastAudioTimestampMs
        } else {
            candidateMs
        }
        lastAudioTimestampMs = monotonicMs
        return monotonicMs
    }

    companion object {
        private const val DOMAIN_MISMATCH_THRESHOLD_NS = 500_000_000L // 500 ms
        private const val DOMAIN_CONSISTENCY_TOLERANCE_NS = 150_000_000L // 150 ms
        private const val DOMAIN_LOCK_CONFIRM_FRAMES = 3
        private const val MAX_HW_SANITY_DRIFT_NS = 2_000_000_000L // 2 s
        private const val MAX_FRAME_DELTA_SEC = 60L
    }
}
