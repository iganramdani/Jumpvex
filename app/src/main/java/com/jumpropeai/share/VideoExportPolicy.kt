package com.jumpropeai.share

import com.jumpropeai.video.VideoTelemetryEvent
import java.util.Locale
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class ExportModalTab(val label: String) {
    PHOTO("Photo"),
    VIDEO("Video")
}

enum class HudPositionPreset(val label: String) {
    TOP_STACK("Top-Stack"),
    BOTTOM_CARD("Bottom-Card"),
    MINIMAL_CORNER("Minimal Corner")
}

enum class ExportResolutionPreset(
    val label: String,
    val shortEdgePx: Int,
    val maxLongEdgePx: Int,
    val realtimeFactor: Float
) {
    FAST_SHARE_720P("720p Fast Share", 720, 1280, 0.35f),
    HQ_1080P("1080p HQ", 1080, 1920, 0.72f)
}

enum class WatermarkVisibilityMode(val label: String) {
    INTRO_AND_MILESTONE("Intro & Milestones"),
    ALWAYS_ON("Always On")
}

data class SafeZonePaddingPx(
    val leftPx: Float,
    val topPx: Float,
    val rightPx: Float,
    val bottomPx: Float,
    val dpToPx: Float
)

data class HudPresetRect(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

/**
 * Pure-Kotlin snapshot of broadcast-grade telemetry metrics rendered by [WatermarkTemplate.JUMPVEX_SIGNATURE] ([UI-10]).
 */
data class SignatureTelemetrySnapshot(
    val splitJumps: IntArray,
    val activeSplitIndex: Int,
    val maxSplitJumps: Int,
    val rhythmConsistencyPct: Int,
    val onPaceTargetJumps: Int,
    val paceDeltaRpm: Int,
    val sparklineSamples: FloatArray,
    val sparklineCount: Int,
    val finalScoreAlpha: Float
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SignatureTelemetrySnapshot) return false
        return splitJumps.contentEquals(other.splitJumps) &&
            activeSplitIndex == other.activeSplitIndex &&
            maxSplitJumps == other.maxSplitJumps &&
            rhythmConsistencyPct == other.rhythmConsistencyPct &&
            onPaceTargetJumps == other.onPaceTargetJumps &&
            paceDeltaRpm == other.paceDeltaRpm &&
            sparklineSamples.contentEquals(other.sparklineSamples) &&
            sparklineCount == other.sparklineCount &&
            finalScoreAlpha == other.finalScoreAlpha
    }

    override fun hashCode(): Int {
        var result = splitJumps.contentHashCode()
        result = 31 * result + activeSplitIndex
        result = 31 * result + maxSplitJumps
        result = 31 * result + rhythmConsistencyPct
        result = 31 * result + onPaceTargetJumps
        result = 31 * result + paceDeltaRpm
        result = 31 * result + sparklineSamples.contentHashCode()
        result = 31 * result + sparklineCount
        result = 31 * result + finalScoreAlpha.hashCode()
        return result
    }
}

/**
 * Pure-Kotlin Media3 export policy, safe-zone math, HUD preset positioning, ETA,
 * watermark timing ([UI-09]), and Jumpvex Signature telemetry aggregation ([UI-10]).
 */
object VideoExportPolicy {

    const val SAFE_ZONE_TOP_DP_9_16 = 48f
    const val SAFE_ZONE_LEFT_DP = 16f
    const val INTRO_WATERMARK_MS = 3_000L
    const val MILESTONE_WATERMARK_MS = 2_000L
    const val WATERMARK_FADE_MS = 400L
    const val MILESTONE_JUMP_INTERVAL = 50

    const val SIGNATURE_SPLIT_BUCKET_MS = 5_000L
    const val SIGNATURE_SPLIT_COUNT = 6
    const val SIGNATURE_SPARKLINE_POINTS = 16
    const val FINAL_SCORE_WINDOW_MS = 2_500L
    const val FINAL_SCORE_FADE_MS = 350L
    const val FINAL_SCORE_MIN_VIDEO_MS = 5_000L

    fun defaultModalTab(hasSourceVideo: Boolean): ExportModalTab =
        if (hasSourceVideo) ExportModalTab.VIDEO else ExportModalTab.PHOTO

    fun computeSafeZonePadding(canvasW: Int, canvasH: Int): SafeZonePaddingPx {
        val w = canvasW.coerceAtLeast(1).toFloat()
        val h = canvasH.coerceAtLeast(1).toFloat()
        val shortSide = minOf(w, h)
        val dpToPx = shortSide / 360f
        val isTallPortrait = (w / h) <= 0.60f
        val leftPx = SAFE_ZONE_LEFT_DP * dpToPx
        val topPx = (if (isTallPortrait) SAFE_ZONE_TOP_DP_9_16 else SAFE_ZONE_LEFT_DP) * dpToPx
        val bottomPx = maxOf(h * 0.034f, SAFE_ZONE_LEFT_DP * dpToPx)
        return SafeZonePaddingPx(
            leftPx = leftPx,
            topPx = topPx,
            rightPx = leftPx,
            bottomPx = bottomPx,
            dpToPx = dpToPx
        )
    }

    fun computeHudPresetRect(
        canvasW: Int,
        canvasH: Int,
        preset: HudPositionPreset,
        overlayScale: Float = 1.0f
    ): HudPresetRect {
        val w = canvasW.coerceAtLeast(1).toFloat()
        val h = canvasH.coerceAtLeast(1).toFloat()
        val layout = computeEdgeAnchoredHudLayout(canvasW, canvasH, overlayScale)
        val s = layout.unitScale
        val mX = layout.marginX
        val mTop = layout.marginTop
        val bottomY = layout.bottomAnchorY

        return when (preset) {
            HudPositionPreset.TOP_STACK -> {
                val top = (mTop + layout.logoSize + 18f * s).coerceAtMost(h * 0.25f)
                val height = (196f * s).coerceAtMost((h * 0.44f - top).coerceAtLeast(48f * s))
                HudPresetRect(
                    left = mX,
                    top = top,
                    right = (w - mX).coerceAtLeast(mX + 1f),
                    bottom = (top + height).coerceAtMost(h)
                )
            }
            HudPositionPreset.BOTTOM_CARD -> {
                val height = (176f * s).coerceAtMost(h * 0.165f)
                val top = (bottomY - height).coerceAtLeast(maxOf(mTop, h * 0.52f))
                HudPresetRect(
                    left = mX,
                    top = top,
                    right = (w - mX).coerceAtLeast(mX + 1f),
                    bottom = bottomY.coerceAtLeast(top + 1f)
                )
            }
            HudPositionPreset.MINIMAL_CORNER -> {
                val boxW = (420f * s).coerceAtMost(w * 0.46f)
                val boxH = (128f * s).coerceAtMost(h * 0.14f)
                val top = (bottomY - boxH).coerceAtLeast(maxOf(mTop, h * 0.72f))
                HudPresetRect(
                    left = mX,
                    top = top,
                    right = (mX + boxW).coerceAtMost(w - mX),
                    bottom = bottomY.coerceAtLeast(top + 1f)
                )
            }
        }
    }

    fun computeTargetExportDimensions(
        sourceW: Int,
        sourceH: Int,
        preset: ExportResolutionPreset
    ): Pair<Int, Int> {
        if (sourceW <= 0 || sourceH <= 0) {
            return makeEven(preset.shortEdgePx) to makeEven(preset.maxLongEdgePx)
        }
        val srcShort = minOf(sourceW, sourceH)
        val srcLong = maxOf(sourceW, sourceH)
        val scale = minOf(
            1f,
            preset.shortEdgePx.toFloat() / srcShort.toFloat(),
            preset.maxLongEdgePx.toFloat() / srcLong.toFloat()
        )
        val outW = makeEven((sourceW * scale).roundToInt())
        val outH = makeEven((sourceH * scale).roundToInt())
        return outW to outH
    }

    fun estimateExportEtaSeconds(
        durationMs: Long,
        resolution: ExportResolutionPreset,
        hasPoseOverlay: Boolean,
        progressPct: Int = 0
    ): Int {
        if (progressPct >= 100) return 0
        val durSec = durationMs.coerceAtLeast(1_000L) / 1000f
        val factor = resolution.realtimeFactor + if (hasPoseOverlay) 0.16f else 0f
        val totalEstSec = (durSec * factor).coerceAtLeast(2f)
        val remainingFraction = (100 - progressPct.coerceIn(0, 99)) / 100f
        return (totalEstSec * remainingFraction).roundToInt().coerceAtLeast(1)
    }

    fun formatExportEta(etaSeconds: Int): String {
        if (etaSeconds <= 0) return "Done"
        if (etaSeconds < 60) return "~${etaSeconds}s"
        val min = etaSeconds / 60
        val sec = etaSeconds % 60
        return "~${min}m ${String.format(Locale.US, "%02d", sec)}s"
    }

    fun computeWatermarkAlpha(
        mode: WatermarkVisibilityMode,
        presentationTimeMs: Long,
        totalDurationMs: Long,
        events: List<VideoTelemetryEvent>,
        milestoneInterval: Int = MILESTONE_JUMP_INTERVAL
    ): Float {
        if (presentationTimeMs < 0L) return 0f
        if (mode == WatermarkVisibilityMode.ALWAYS_ON) return 1f

        val introAlpha = windowAlpha(presentationTimeMs, windowMs = INTRO_WATERMARK_MS)
        if (introAlpha >= 0.999f || events.isEmpty()) {
            return introAlpha.coerceIn(0f, 1f)
        }

        val safeInterval = milestoneInterval.coerceAtLeast(1)
        val lastIdx = findLastEventAtOrBefore(events, presentationTimeMs)
        var milestoneAlpha = 0f
        var idx = lastIdx
        while (idx >= 0) {
            val ev = events[idx]
            val elapsed = presentationTimeMs - ev.timestampMs
            if (elapsed > MILESTONE_WATERMARK_MS) break
            val isMilestone = ev.jumpNumber > 0 && (
                ev.jumpNumber % safeInterval == 0 ||
                    (idx == events.lastIndex && ev.jumpNumber >= 10 && totalDurationMs >= 0L)
                )
            if (isMilestone) {
                milestoneAlpha = maxOf(milestoneAlpha, windowAlpha(elapsed, MILESTONE_WATERMARK_MS))
                if (milestoneAlpha >= 0.999f) break
            }
            idx--
        }

        return maxOf(introAlpha, milestoneAlpha).coerceIn(0f, 1f)
    }

    /**
     * Returns the opacity `[0f, 1f]` of the Final Score Summary Card shown during the closing
     * [FINAL_SCORE_WINDOW_MS] of exported videos that are at least [FINAL_SCORE_MIN_VIDEO_MS] long.
     */
    fun computeFinalScoreCardAlpha(
        presentationTimeMs: Long,
        totalDurationMs: Long
    ): Float {
        if (totalDurationMs < FINAL_SCORE_MIN_VIDEO_MS || presentationTimeMs < 0L) return 0f
        val startMs = totalDurationMs - FINAL_SCORE_WINDOW_MS
        if (presentationTimeMs < startMs) return 0f
        val elapsed = presentationTimeMs - startMs
        if (elapsed >= FINAL_SCORE_FADE_MS) return 1f
        return (elapsed.toFloat() / FINAL_SCORE_FADE_MS.toFloat()).coerceIn(0f, 1f)
    }

    /**
     * Computes 5-second split blocks, rhythm consistency %, on-pace projection, pace delta vs opening
     * split, normalized speed sparkline samples, and closing summary card alpha for [UI-10].
     */
    fun computeSignatureTelemetrySnapshot(
        events: List<VideoTelemetryEvent>,
        presentationTimeMs: Long,
        totalDurationMs: Long,
        splitsOut: IntArray = IntArray(SIGNATURE_SPLIT_COUNT),
        sparklineOut: FloatArray = FloatArray(SIGNATURE_SPARKLINE_POINTS)
    ): SignatureTelemetrySnapshot {
        for (i in splitsOut.indices) splitsOut[i] = 0
        for (i in sparklineOut.indices) sparklineOut[i] = 0f

        val finalAlpha = computeFinalScoreCardAlpha(presentationTimeMs, totalDurationMs)
        if (events.isEmpty() || presentationTimeMs < 0L) {
            return SignatureTelemetrySnapshot(
                splitJumps = splitsOut,
                activeSplitIndex = -1,
                maxSplitJumps = 0,
                rhythmConsistencyPct = 0,
                onPaceTargetJumps = 0,
                paceDeltaRpm = 0,
                sparklineSamples = sparklineOut,
                sparklineCount = 0,
                finalScoreAlpha = finalAlpha
            )
        }

        val lastIdx = findLastEventAtOrBefore(events, presentationTimeMs)
        if (lastIdx < 0) {
            return SignatureTelemetrySnapshot(
                splitJumps = splitsOut,
                activeSplitIndex = -1,
                maxSplitJumps = 0,
                rhythmConsistencyPct = 0,
                onPaceTargetJumps = 0,
                paceDeltaRpm = 0,
                sparklineSamples = sparklineOut,
                sparklineCount = 0,
                finalScoreAlpha = finalAlpha
            )
        }

        val firstJumpMs = events[0].timestampMs
        val windowDurationMs = SIGNATURE_SPLIT_COUNT * SIGNATURE_SPLIT_BUCKET_MS
        val elapsedFromStartMs = (presentationTimeMs - firstJumpMs).coerceAtLeast(0L)
        val windowStartMs = if (elapsedFromStartMs >= windowDurationMs) {
            presentationTimeMs - windowDurationMs + SIGNATURE_SPLIT_BUCKET_MS
        } else {
            firstJumpMs
        }

        var maxSplit = 0
        var activeBucket = -1
        for (i in 0..lastIdx) {
            val t = events[i].timestampMs
            if (t < windowStartMs) continue
            val bucket = ((t - windowStartMs) / SIGNATURE_SPLIT_BUCKET_MS)
                .toInt()
                .coerceIn(0, splitsOut.lastIndex)
            splitsOut[bucket] = splitsOut[bucket] + 1
            if (splitsOut[bucket] > maxSplit) maxSplit = splitsOut[bucket]
            activeBucket = bucket
        }

        // Rhythm consistency % from coefficient of variation of recent inter-jump intervals (up to 24 intervals)
        val intervalStart = (lastIdx - 24).coerceAtLeast(1)
        var intervalCount = 0
        var intervalSum = 0.0
        for (i in intervalStart..lastIdx) {
            val dt = (events[i].timestampMs - events[i - 1].timestampMs).toDouble()
            if (dt in 100.0..1_500.0) {
                intervalSum += dt
                intervalCount++
            }
        }
        val rhythmPct = if (intervalCount >= 2 && intervalSum > 0.0) {
            val mean = intervalSum / intervalCount
            var sqDiff = 0.0
            for (i in intervalStart..lastIdx) {
                val dt = (events[i].timestampMs - events[i - 1].timestampMs).toDouble()
                if (dt in 100.0..1_500.0) {
                    val d = dt - mean
                    sqDiff += d * d
                }
            }
            val std = sqrt(sqDiff / intervalCount)
            val cv = std / mean
            ((1.0 - cv).coerceIn(0.0, 1.0) * 100.0).roundToInt()
        } else if (lastIdx >= 0) {
            100
        } else {
            0
        }

        // On-pace projection across session target duration (minimum 30s horizon for sprint feel)
        val latest = events[lastIdx]
        val projectionHorizonMs = totalDurationMs.coerceAtLeast(30_000L)
        val activeElapsedMs = (presentationTimeMs - firstJumpMs).coerceAtLeast(1_000L)
        val projectedJumps = if (latest.jumpNumber > 0) {
            ((latest.jumpNumber.toDouble() / activeElapsedMs.toDouble()) * projectionHorizonMs.toDouble())
                .roundToInt()
                .coerceAtLeast(latest.jumpNumber)
        } else {
            0
        }

        // Pace delta vs opening 5s baseline RPM
        var openingRpmSum = 0
        var openingRpmCount = 0
        val openingEndMs = firstJumpMs + SIGNATURE_SPLIT_BUCKET_MS
        for (i in 0..lastIdx) {
            val ev = events[i]
            if (ev.timestampMs > openingEndMs) break
            if (ev.currentRpm > 0) {
                openingRpmSum += ev.currentRpm
                openingRpmCount++
            }
        }
        val baselineRpm = if (openingRpmCount > 0) openingRpmSum / openingRpmCount else latest.currentRpm
        val paceDelta = if (latest.currentRpm > 0 && baselineRpm > 0) latest.currentRpm - baselineRpm else 0

        // Downsampled normalized RPM sparkline (up to SIGNATURE_SPARKLINE_POINTS)
        val sampleCount = (lastIdx + 1).coerceAtMost(sparklineOut.size)
        var maxRpm = 120f
        for (i in 0..lastIdx) {
            val r = events[i].currentRpm.toFloat()
            if (r > maxRpm) maxRpm = r
        }
        for (k in 0 until sampleCount) {
            val srcIdx = if (sampleCount == 1) {
                lastIdx
            } else {
                ((k.toFloat() / (sampleCount - 1).toFloat()) * lastIdx.toFloat()).roundToInt().coerceIn(0, lastIdx)
            }
            val rpmVal = events[srcIdx].currentRpm.coerceAtLeast(0).toFloat()
            sparklineOut[k] = (rpmVal / maxRpm).coerceIn(0.08f, 1f)
        }

        return SignatureTelemetrySnapshot(
            splitJumps = splitsOut,
            activeSplitIndex = activeBucket,
            maxSplitJumps = maxSplit,
            rhythmConsistencyPct = rhythmPct,
            onPaceTargetJumps = projectedJumps,
            paceDeltaRpm = paceDelta,
            sparklineSamples = sparklineOut,
            sparklineCount = sampleCount,
            finalScoreAlpha = finalAlpha
        )
    }

    private fun windowAlpha(elapsedMs: Long, windowMs: Long): Float {
        if (elapsedMs < 0L || elapsedMs >= windowMs) return 0f
        val fadeStart = (windowMs - WATERMARK_FADE_MS).coerceAtLeast(0L)
        if (elapsedMs <= fadeStart) return 1f
        return ((windowMs - elapsedMs).toFloat() / WATERMARK_FADE_MS.toFloat()).coerceIn(0f, 1f)
    }

    private fun findLastEventAtOrBefore(events: List<VideoTelemetryEvent>, timeMs: Long): Int {
        var lo = 0
        var hi = events.size - 1
        var ans = -1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            if (events[mid].timestampMs <= timeMs) {
                ans = mid
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        return ans
    }

    private fun makeEven(px: Int): Int = (px and 1.inv()).coerceAtLeast(2)
}
