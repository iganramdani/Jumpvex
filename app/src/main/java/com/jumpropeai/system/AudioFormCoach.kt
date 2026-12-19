package com.jumpropeai.system

/**
 * Jumpvex Engine v19 ([UI-02]) — Lightweight Audio Form Coach.
 *
 * Bridges `[SIG-06]` bilateral wrist/ankle asymmetry metrics and pre-workout rope contrast
 * quality to short TTS cues with a strict 15-20s cooldown to prevent audio spam.
 * Zero per-frame heap allocations.
 */
class AudioFormCoach(
    cooldownMs: Long = DEFAULT_COOLDOWN_MS,
    private val asymmetryThresholdPct: Float = DEFAULT_ASYMMETRY_THRESHOLD_PCT
) {
    private val effectiveCooldownMs: Long = cooldownMs.coerceIn(MIN_COOLDOWN_MS, MAX_COOLDOWN_MS)
    private var lastCueTimestampMs: Long = Long.MIN_VALUE

    fun evaluate(
        nowMs: Long,
        ankleAsymmetryPct: Float,
        wristAsymmetryPct: Float,
        lowRopeContrast: Boolean = false
    ): String? {
        if (nowMs < 0L) return null
        if (lastCueTimestampMs != Long.MIN_VALUE && nowMs >= lastCueTimestampMs && (nowMs - lastCueTimestampMs) < effectiveCooldownMs) {
            return null
        }

        val ankleValid = ankleAsymmetryPct.isFinite() && ankleAsymmetryPct >= asymmetryThresholdPct
        val wristValid = wristAsymmetryPct.isFinite() && wristAsymmetryPct >= asymmetryThresholdPct

        val cue = when {
            lowRopeContrast -> CUE_LOW_CONTRAST
            ankleValid && (!wristValid || ankleAsymmetryPct >= wristAsymmetryPct) -> CUE_ANKLE_ASYMMETRY
            wristValid -> CUE_WRIST_ASYMMETRY
            else -> null
        }

        if (cue != null) {
            lastCueTimestampMs = nowMs
        }
        return cue
    }

    fun reset() {
        lastCueTimestampMs = Long.MIN_VALUE
    }

    companion object {
        const val MIN_COOLDOWN_MS = 15_000L
        const val DEFAULT_COOLDOWN_MS = 18_000L
        const val MAX_COOLDOWN_MS = 20_000L
        const val DEFAULT_ASYMMETRY_THRESHOLD_PCT = 15.0f

        const val CUE_WRIST_ASYMMETRY = "Keep your left and right wrists level."
        const val CUE_ANKLE_ASYMMETRY = "Balance your left and right landing height."
        const val CUE_LOW_CONTRAST = "Low rope contrast. Step into better lighting."
    }
}
