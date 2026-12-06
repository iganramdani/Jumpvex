package com.jumpropeai.share

import com.jumpropeai.video.VideoTelemetryEvent
import java.util.Locale
import kotlin.math.roundToInt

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
 * Pure-Kotlin Media3 export policy, safe-zone math, HUD preset positioning, ETA & watermark timing ([UI-09]).
 */
object VideoExportPolicy {

    const val SAFE_ZONE_TOP_DP_9_16 = 48f
    const val SAFE_ZONE_LEFT_DP = 16f
    const val INTRO_WATERMARK_MS = 3_000L
    const val MILESTONE_WATERMARK_MS = 2_000L
    const val WATERMARK_FADE_MS = 400L
    const val MILESTONE_JUMP_INTERVAL = 50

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
                val height = (284f * s).coerceAtMost(h * 0.34f)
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
        if (srcShort <= preset.shortEdgePx) {
            return makeEven(sourceW) to makeEven(sourceH)
        }
        val scale = preset.shortEdgePx.toFloat() / srcShort.toFloat()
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
