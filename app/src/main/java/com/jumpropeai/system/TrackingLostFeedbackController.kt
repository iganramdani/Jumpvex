package com.jumpropeai.system

import com.jumpropeai.ai.FramingStatus

/**
 * Jumpvex Engine v19 ([UI-03]) — Zero-GC Tracking Lost Feedback Controller.
 *
 * Drives the soft orange screen-edge border and short debounced TTS voice alert
 * ("Feet out of frame, step back.") when the athlete's feet or body leave the camera frame.
 * Zero per-frame heap allocations.
 */
class TrackingLostFeedbackController(
    debounceMs: Long = DEFAULT_DEBOUNCE_MS,
    cooldownMs: Long = DEFAULT_COOLDOWN_MS
) {
    private val effectiveDebounceMs: Long = debounceMs.coerceIn(MIN_DEBOUNCE_MS, MAX_DEBOUNCE_MS)
    private val effectiveCooldownMs: Long = cooldownMs.coerceIn(MIN_COOLDOWN_MS, MAX_COOLDOWN_MS)

    private var lostSinceMs: Long = Long.MIN_VALUE
    private var lastAlertMs: Long = Long.MIN_VALUE

    /**
     * Evaluates whether a short voice alert should be spoken on this frame.
     * Returns a constant International English cue string or `null`. Zero allocations.
     */
    @Synchronized
    fun evaluateVoiceCue(
        nowMs: Long,
        framingStatus: FramingStatus,
        isCameraActive: Boolean
    ): String? {
        if (nowMs < 0L) return null
        if (!isTrackingLost(framingStatus, isCameraActive)) {
            lostSinceMs = Long.MIN_VALUE
            return null
        }

        if (lostSinceMs == Long.MIN_VALUE || nowMs < lostSinceMs) {
            lostSinceMs = nowMs
            return null
        }

        if ((nowMs - lostSinceMs) < effectiveDebounceMs) {
            return null
        }

        if (lastAlertMs != Long.MIN_VALUE && nowMs >= lastAlertMs && (nowMs - lastAlertMs) < effectiveCooldownMs) {
            return null
        }

        lastAlertMs = nowMs
        return cueFor(framingStatus)
    }

    @Synchronized
    fun reset() {
        lostSinceMs = Long.MIN_VALUE
        lastAlertMs = Long.MIN_VALUE
    }

    companion object {
        const val MIN_DEBOUNCE_MS = 200L
        const val DEFAULT_DEBOUNCE_MS = 600L
        const val MAX_DEBOUNCE_MS = 2_000L

        const val MIN_COOLDOWN_MS = 5_000L
        const val DEFAULT_COOLDOWN_MS = 10_000L
        const val MAX_COOLDOWN_MS = 20_000L

        const val CUE_FEET_OUT_OF_FRAME = "Feet out of frame, step back."
        const val CUE_BODY_OUT_OF_FRAME = "Body out of frame, step back."
        const val CUE_HEAD_OUT_OF_FRAME = "Head out of frame, step back."

        fun isTrackingLost(framingStatus: FramingStatus, isCameraActive: Boolean): Boolean {
            if (!isCameraActive) return false
            return framingStatus == FramingStatus.FEET_CUT_OFF ||
                framingStatus == FramingStatus.NO_PERSON ||
                framingStatus == FramingStatus.HEAD_CUT_OFF
        }

        fun cueFor(framingStatus: FramingStatus): String = when (framingStatus) {
            FramingStatus.FEET_CUT_OFF -> CUE_FEET_OUT_OF_FRAME
            FramingStatus.HEAD_CUT_OFF -> CUE_HEAD_OUT_OF_FRAME
            else -> CUE_BODY_OUT_OF_FRAME
        }
    }
}
