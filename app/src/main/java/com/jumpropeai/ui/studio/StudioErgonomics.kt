package com.jumpropeai.ui.studio

import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.TelemetryChartPoint
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.video.VideoTelemetryEvent
import kotlin.math.roundToLong

enum class StudioResultSubTab(val label: String) {
    OVERVIEW("Overview"),
    SPEED("Speed"),
    TRICKS("Tricks"),
    VAR_LAB("VAR Lab")
}

enum class TimelineMarkerType {
    TRIP,
    TRICK
}

data class StudioTimelineMarker(
    val timestampMs: Long,
    val fraction: Float,
    val type: TimelineMarkerType,
    val label: String
)

/**
 * Pure-Kotlin ergonomics, frame-step VAR, and timeline marker helpers for Video Studio ([UI-08]).
 */
object StudioErgonomics {

    private val EMBEDDED_PCT_REGEX = Regex("""\s*\(?\s*\d{1,3}\s*%\s*\)?""")

    private val LEGACY_SCAN_STAGE_LABELS = setOf(
        "",
        "Heavy VAR",
        "Fast Hybrid",
        "Scanning",
        "Skipping idle frame",
        "Processing video",
        "Processing video...",
        "Analyzing Video..."
    )

    /**
     * Athlete-first sub-tab priority order: Overview -> Speed -> Tricks -> VAR Lab.
     */
    val ATHLETE_PRIORITY_SUB_TABS: List<StudioResultSubTab> = listOf(
        StudioResultSubTab.OVERVIEW,
        StudioResultSubTab.SPEED,
        StudioResultSubTab.TRICKS,
        StudioResultSubTab.VAR_LAB
    )

    /**
     * Avatar skins shown only when the Bot overlay toggle is active.
     */
    val AVATAR_SKIN_STYLES: List<SkeletonStyle> = SkeletonStyle.entries.filter {
        it != SkeletonStyle.PRO_WIREFRAME
    }

    fun isBotAvatarStyle(style: SkeletonStyle): Boolean = style != SkeletonStyle.PRO_WIREFRAME

    fun shouldShowAvatarSkinBar(
        poseRenderMode: StudioPoseRenderMode,
        selectedStyle: SkeletonStyle,
        botToggleEnabled: Boolean
    ): Boolean {
        if (poseRenderMode == StudioPoseRenderMode.VIDEO_ONLY) return false
        return botToggleEnabled || isBotAvatarStyle(selectedStyle)
    }

    fun toggleBotMode(
        currentStyle: SkeletonStyle,
        lastAvatarStyle: SkeletonStyle = SkeletonStyle.SIGNATURE_JUMPVEX
    ): SkeletonStyle {
        return if (isBotAvatarStyle(currentStyle)) {
            SkeletonStyle.PRO_WIREFRAME
        } else {
            if (isBotAvatarStyle(lastAvatarStyle)) lastAvatarStyle else SkeletonStyle.SIGNATURE_JUMPVEX
        }
    }

    fun shouldShowSubTabs(isPlaying: Boolean): Boolean = !isPlaying

    fun inferFrameStepMs(
        poseFrames: List<PoseFrame>,
        defaultStepMs: Long = 33L
    ): Long {
        if (poseFrames.size < 2) return defaultStepMs.coerceIn(16L, 67L)
        var sum = 0L
        var count = 0
        val limit = poseFrames.size.coerceAtMost(32)
        for (i in 1 until limit) {
            val dt = poseFrames[i].timestampMs - poseFrames[i - 1].timestampMs
            if (dt in 10L..100L) {
                sum += dt
                count++
            }
        }
        if (count == 0) return defaultStepMs.coerceIn(16L, 67L)
        return (sum.toDouble() / count.toDouble()).roundToLong().coerceIn(16L, 67L)
    }

    fun stepFrameTimestampMs(
        currentMs: Long,
        durationMs: Long,
        deltaFrames: Int,
        frameStepMs: Long = 33L
    ): Long {
        if (durationMs <= 0L) return 0L
        val safeStep = if (frameStepMs > 0L) frameStepMs else 33L
        val safeCurrent = currentMs.coerceIn(0L, durationMs)
        return (safeCurrent + deltaFrames.toLong() * safeStep).coerceIn(0L, durationMs)
    }

    fun extractTimelineMarkers(
        durationMs: Long,
        events: List<VideoTelemetryEvent>,
        points: List<TelemetryChartPoint>,
        tripCoalesceWindowMs: Long = 350L
    ): List<StudioTimelineMarker> {
        if (durationMs <= 0L) return emptyList()
        val out = ArrayList<StudioTimelineMarker>()
        val safeDuration = durationMs.toFloat()

        for (ev in events) {
            if (ev.move != KineticMove.REGULAR) {
                val ts = ev.timestampMs.coerceIn(0L, durationMs)
                out.add(
                    StudioTimelineMarker(
                        timestampMs = ts,
                        fraction = (ts.toFloat() / safeDuration).coerceIn(0f, 1f),
                        type = TimelineMarkerType.TRICK,
                        label = ev.move.label
                    )
                )
            }
        }

        val coalesceMs = tripCoalesceWindowMs.coerceAtLeast(1L)
        var lastTripRawMs = -1L
        for (pt in points) {
            if (!pt.isTripZone) continue
            if (lastTripRawMs < 0L || (pt.timeMs - lastTripRawMs) > coalesceMs) {
                val ts = pt.timeMs.coerceIn(0L, durationMs)
                out.add(
                    StudioTimelineMarker(
                        timestampMs = ts,
                        fraction = (ts.toFloat() / safeDuration).coerceIn(0f, 1f),
                        type = TimelineMarkerType.TRIP,
                        label = "Trip"
                    )
                )
            }
            lastTripRawMs = pt.timeMs
        }

        out.sortBy { it.timestampMs }
        return out
    }

    fun findCrossedMarker(
        prevMs: Long,
        nextMs: Long,
        markers: List<StudioTimelineMarker>
    ): StudioTimelineMarker? {
        if (prevMs == nextMs || markers.isEmpty()) return null
        return if (nextMs > prevMs) {
            markers.firstOrNull { it.timestampMs > prevMs && it.timestampMs <= nextMs }
        } else {
            markers.lastOrNull { it.timestampMs >= nextMs && it.timestampMs < prevMs }
        }
    }

    fun formatAnalysisStageLabel(rawStage: String?): String {
        val cleaned = (rawStage ?: "")
            .replace(EMBEDDED_PCT_REGEX, "")
            .replace("%", "")
            .trim()
        return if (cleaned in LEGACY_SCAN_STAGE_LABELS) {
            "Analyzing Video..."
        } else {
            cleaned
        }
    }
}
