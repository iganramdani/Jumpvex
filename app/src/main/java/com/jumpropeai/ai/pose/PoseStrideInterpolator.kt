package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import java.util.EnumMap

/**
 * Pure-Kotlin budget-aware adaptive pose stride & linear landmark interpolator for Video Studio Heavy VAR.
 *
 * Keeps wall-clock runtime within the <= 1.2x SLA across 60 FPS clips and CPU-fallback devices
 * without injecting stale-frame velocity plateaus:
 * - Warmup: first 12 active frames run 1:1 to measure rolling emaPoseMs (alpha = 0.15).
 * - Target budget: targetMs = (1000.0 / effectiveInputFps) * 1.05.
 * - Modes: 1:1 (no skip), 3:2 (skip every 3rd active frame), 2:1 (skip every 2nd active frame).
 * - Linear interpolation: interpolate(prev, next, targetTsMs) interpolates landmarks present in
 *   both endpoints cleanly, preserving full-FPS chronological delivery for OpticalRopeTracker + AI.
 */
class PoseStrideInterpolator(
    effectiveInputFps: Float
) {
    enum class StrideMode {
        FULL_1_TO_1,
        STRIDE_3_TO_2,
        STRIDE_2_TO_1
    }

    companion object {
        const val WARMUP_FRAMES = 12
        const val EMA_ALPHA = 0.15
        const val BUDGET_MULTIPLIER = 1.05

        fun interpolate(prev: PoseFrame, next: PoseFrame, targetTsMs: Long): PoseFrame {
            if (prev.landmarks.isEmpty() || next.landmarks.isEmpty()) {
                return prev.copy(timestampMs = targetTsMs, inferenceMs = 0f)
            }
            val dt = (next.timestampMs - prev.timestampMs).coerceAtLeast(1L).toFloat()
            val alpha = ((targetTsMs - prev.timestampMs).toFloat() / dt).coerceIn(0f, 1f)
            val oneMinus = 1f - alpha

            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            for ((lm, p0) in prev.landmarks) {
                val p1 = next.landmarks[lm] ?: continue
                map[lm] = LandmarkPoint(
                    x = p0.x * oneMinus + p1.x * alpha,
                    y = p0.y * oneMinus + p1.y * alpha,
                    confidence = p0.confidence * oneMinus + p1.confidence * alpha,
                    z = p0.z * oneMinus + p1.z * alpha,
                    normalizedX = p0.normalizedX * oneMinus + p1.normalizedX * alpha,
                    normalizedY = p0.normalizedY * oneMinus + p1.normalizedY * alpha,
                    torsoNormalizedZ = p0.torsoNormalizedZ * oneMinus + p1.torsoNormalizedZ * alpha
                )
            }
            return PoseFrame(
                landmarks = map,
                timestampMs = targetTsMs,
                imageWidth = next.imageWidth,
                imageHeight = next.imageHeight,
                isMirrored = next.isMirrored,
                capabilities = next.capabilities,
                isIdleSkipped = false,
                inferenceMs = 0f
            )
        }
    }

    val safeEffectiveFps: Float = if (effectiveInputFps.isFinite()) {
        effectiveInputFps.coerceIn(10f, 120f)
    } else {
        30f
    }
    val targetMs: Double = (1000.0 / safeEffectiveFps.toDouble()) * BUDGET_MULTIPLIER

    var strideMode: StrideMode = StrideMode.FULL_1_TO_1
        private set

    var emaPoseMs: Double = 0.0
        private set

    var isStrided: Boolean = false
        private set

    private var inferredFrames: Int = 0
    private var activeSlotCounter: Int = 0

    /**
     * Decides whether the current active frame should skip MediaPipe inference and instead be
     * linearly interpolated once the next inferred frame completes. Never skips two consecutive frames.
     */
    fun shouldSkipInferenceForStride(hasPreviousAnchor: Boolean, hasPendingSkipped: Boolean): Boolean {
        activeSlotCounter++
        if (!hasPreviousAnchor || hasPendingSkipped) return false
        return when (strideMode) {
            StrideMode.FULL_1_TO_1 -> false
            StrideMode.STRIDE_3_TO_2 -> (activeSlotCounter % 3) == 0
            StrideMode.STRIDE_2_TO_1 -> (activeSlotCounter % 2) == 0
        }
    }

    /** Updates EMA latency after a real MediaPipe inference and adapts stride mode post-warmup. */
    fun recordInferenceMs(dtMs: Float) {
        if (!dtMs.isFinite()) return
        val d = dtMs.toDouble().coerceAtLeast(0.0)
        inferredFrames++
        emaPoseMs = if (inferredFrames == 1) d else emaPoseMs * (1.0 - EMA_ALPHA) + d * EMA_ALPHA
        if (inferredFrames >= WARMUP_FRAMES) {
            val nextMode = when {
                emaPoseMs > targetMs * 1.35 -> StrideMode.STRIDE_2_TO_1
                emaPoseMs > targetMs -> StrideMode.STRIDE_3_TO_2
                else -> StrideMode.FULL_1_TO_1
            }
            strideMode = nextMode
            if (nextMode != StrideMode.FULL_1_TO_1) {
                isStrided = true
            }
        }
    }
}
