package com.jumpropeai.ui.studio

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jumpropeai.ai.TelemetryChartPoint
import com.jumpropeai.ai.RichTelemetrySeries
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightElevated
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import com.jumpropeai.video.VideoAnalysisResult
import com.jumpropeai.video.VideoTelemetryEvent
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

private val SkyCyan = Color(0xFF38BDF8)
private val CoralAlert = Color(0xFFFB7185)
private val GoldAccent = Color(0xFFF59E0B)

private fun Float.safeRoundToInt(): Int = if (isFinite()) roundToInt() else 0

private fun Float.safeCoerceIn(min: Float, max: Float): Float = if (isFinite()) coerceIn(min, max) else min
internal fun telemetryX(timeMs: Long, durationMs: Long, width: Float): Float =
    (timeMs.toDouble() / durationMs.coerceAtLeast(1L).toDouble() * width).toFloat().coerceIn(0f, width)

internal fun nearestTelemetryIndex(points: List<TelemetryChartPoint>, timeMs: Long): Int {
    if (points.isEmpty()) return -1
    var lo = 0
    var hi = points.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (points[mid].timeMs < timeMs) lo = mid + 1 else hi = mid
    }
    if (lo == 0) return 0
    if (lo == points.size) return points.lastIndex
    return if (timeMs - points[lo - 1].timeMs <= points[lo].timeMs - timeMs) lo - 1 else lo
}

private fun lowerBoundTelemetryPoint(points: List<TelemetryChartPoint>, targetTimeMs: Long): Int {
    var lo = 0
    var hi = points.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (points[mid].timeMs < targetTimeMs) lo = mid + 1 else hi = mid
    }
    return lo
}

private fun lowerBoundTelemetryEvent(events: List<VideoTelemetryEvent>, targetTimeMs: Long): Int {
    var lo = 0
    var hi = events.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (events[mid].timestampMs < targetTimeMs) lo = mid + 1 else hi = mid
    }
    return lo
}


/**
 * Peak-preserving min/max bucket decimation capping chart series to `<= maxPoints` (default 180)
 * so 30 Hz scrubbing stays smooth on Mali-G52 without hiding high-frequency sprint peaks or trips.
 */
internal fun decimateTelemetryPeakPreserving(
    points: List<TelemetryChartPoint>,
    maxPoints: Int = 180
): List<TelemetryChartPoint> {
    if (points.size <= maxPoints || maxPoints < 4) return points
    val buckets = maxPoints / 2
    val out = ArrayList<TelemetryChartPoint>(buckets * 2)
    val n = points.size
    for (b in 0 until buckets) {
        val start = (b * n) / buckets
        val end = (((b + 1) * n) / buckets).coerceAtMost(n)
        if (start >= end) continue
        var minPt = points[start]
        var maxPt = points[start]
        var minKey = minPt.ropeRps + minPt.neuralVarProb
        var maxKey = maxPt.ropeRps + maxPt.neuralVarProb
        var hasTrip = minPt.isTripZone
        var hasRopePass = minPt.visualRopePass
        for (i in start + 1 until end) {
            val p = points[i]
            if (p.isTripZone) hasTrip = true
            if (p.visualRopePass) hasRopePass = true
            val k = p.ropeRps + p.neuralVarProb
            if (k < minKey) {
                minKey = k
                minPt = p
            }
            if (k > maxKey) {
                maxKey = k
                maxPt = p
            }
        }
        val first = if (minPt.timeMs <= maxPt.timeMs) minPt else maxPt
        val second = if (minPt.timeMs <= maxPt.timeMs) maxPt else minPt
        out.add(first.copy(isTripZone = first.isTripZone || hasTrip, visualRopePass = first.visualRopePass || hasRopePass))
        if (second !== first) {
            out.add(second)
        }
    }
    return out
}

/**
 * Upgraded Sub-Tab 2: Step Speed vs Rope Rotation Speed (decimated <= 180 pts, cached Path & area fill)
 * + 5-Second Competition Pace Splits.
 */
@Composable
fun StudioSpeedAndSplitsGraphs(
    result: VideoAnalysisResult,
    scrubTimeMs: Long,
    onScrubTimeChanged: (Long) -> Unit,
    modifier: Modifier = Modifier
) {
    val series: RichTelemetrySeries = result.telemetrySeries
    val haptics = LocalHapticFeedback.current
    var proMode by rememberSaveable { mutableStateOf(false) }
    var showPerMinute by rememberSaveable { mutableStateOf(true) }
    val decimated = remember(result) { decimateTelemetryPeakPreserving(series.points, 180) }
    val cachedStepPath = remember(result) { Path() }
    val cachedStepFill = remember(result) { Path() }
    val cachedRopePath = remember(result) { Path() }
    val cachedRopeFill = remember(result) { Path() }
    val stepStroke = remember { Stroke(width = 3.2f, cap = StrokeCap.Round, join = StrokeJoin.Round) }
    val ropeStroke = remember { Stroke(width = 3.6f, cap = StrokeCap.Round, join = StrokeJoin.Round) }

    Column(
        modifier = modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        if (decimated.size >= 4) {
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = MidnightSurface,
                border = BorderStroke(1.dp, MidnightBorder),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                            Text(
                                text = if (proMode) "Step Speed vs Rope Rotation" else "Jump Pace",
                                color = TextPrimary,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            val subtitleText = if (proMode) {
                                "Rope ${(series.peakRopeRps * 60f).safeRoundToInt()} RPM • Step ${(series.peakStepSps * 60f).safeRoundToInt()} SPM"
                            } else {
                                "Avg ${result.averageRpm} • Peak ${(series.peakStepSps * 60f).safeRoundToInt()} JPM"
                            }
                            Text(
                                text = subtitleText,
                                color = TextSecondary,
                                fontSize = 11.5.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                proMode = !proMode
                            },
                            shape = CircleShape,
                            color = if (proMode) IceMint.copy(alpha = 0.16f) else MidnightElevated,
                            border = BorderStroke(1.dp, if (proMode) IceMint else MidnightBorder),
                            modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp)) {
                                Text(
                                    text = if (proMode) "Pro ON" else "Pro",
                                    color = if (proMode) IceMint else TextSecondary,
                                    fontSize = 11.5.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1
                                )
                            }
                        }
                    }

                    Spacer(Modifier.height(6.dp))

                    val activePt = remember(series.points, scrubTimeMs) {
                        val idx = nearestTelemetryIndex(series.points, scrubTimeMs)
                        series.points[idx]
                    }
                    val unitMult = if (!proMode || showPerMinute) 60f else 1f
                    val safeStepSps = if (activePt.stepSps.isFinite()) activePt.stepSps else 0f
                    val safeRopeRps = if (activePt.ropeRps.isFinite()) activePt.ropeRps else 0f
                    val stepLabel = if (showPerMinute) "${(safeStepSps * 60f).safeRoundToInt()} SPM" else String.format(Locale.US, "%.2f SPS", safeStepSps)
                    val ropeLabel = if (showPerMinute) "${(safeRopeRps * 60f).safeRoundToInt()} RPM" else String.format(Locale.US, "%.2f RPS", safeRopeRps)

                    if (proMode) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Rope: $ropeLabel",
                                color = IceMint,
                                style = TextStyle(fontFeatureSettings = "tnum", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                            )
                            Text(
                                text = "Step: $stepLabel",
                                color = SkyCyan,
                                style = TextStyle(fontFeatureSettings = "tnum", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                            )
                            Surface(
                                onClick = { showPerMinute = !showPerMinute },
                                shape = CircleShape,
                                color = MidnightElevated,
                                border = BorderStroke(1.dp, MidnightBorder)
                            ) {
                                Text(
                                    text = if (showPerMinute) "RPM" else "RPS",
                                    color = TextSecondary,
                                    fontSize = 10.5.sp,
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                                )
                            }
                        }
                    } else {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Current Pace: ${(safeStepSps * 60f).safeRoundToInt()} JPM",
                                color = IceMint,
                                style = TextStyle(fontFeatureSettings = "tnum", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                            )
                            Text(
                                text = "Drag chart to scrub",
                                color = TextSecondary,
                                fontSize = 10.5.sp
                            )
                        }
                    }

                    Spacer(Modifier.height(8.dp))

                    val rawPeak = if (proMode) {
                        maxOf(series.peakRopeRps.safeCoerceIn(0f, 1000f), series.peakStepSps.safeCoerceIn(0f, 1000f), 3f)
                    } else {
                        maxOf(series.peakStepSps.safeCoerceIn(0f, 1000f), 2.5f)
                    }
                    val maxRate = rawPeak * unitMult * 1.12f
                    val areaBrush = remember {
                        Brush.verticalGradient(
                            colors = listOf(IceMint.copy(alpha = 0.24f), Color.Transparent)
                        )
                    }
                    val lastCanvasSize = remember(result, showPerMinute, proMode) { FloatArray(2) { -1f } }
                    val currentOnScrubChanged by rememberUpdatedState(onScrubTimeChanged)

                    Canvas(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(148.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(DeepMidnight)
                            .pointerInput(result.durationMs) {
                                detectTapGestures { offset ->
                                    val frac = (offset.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                    currentOnScrubChanged((frac * result.durationMs).toLong())
                                }
                            }
                            .pointerInput(result.durationMs) {
                                detectHorizontalDragGestures { change, _ ->
                                    change.consume()
                                    val frac = (change.position.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                    currentOnScrubChanged((frac * result.durationMs).toLong())
                                }
                            }
                    ) {
                        val w = size.width
                        val h = size.height
                        val padV = 12f
                        val plotH = h - padV * 2f

                        for (g in 1..3) {
                            val gy = padV + plotH * (1f - g / 4f)
                            drawLine(MidnightBorder.copy(alpha = 0.50f), Offset(0f, gy), Offset(w, gy), 1f)
                        }

                        if (w != lastCanvasSize[0] || h != lastCanvasSize[1]) {
                            lastCanvasSize[0] = w
                            lastCanvasSize[1] = h
                            cachedStepPath.reset()
                            cachedStepFill.reset()
                            cachedRopePath.reset()
                            cachedRopeFill.reset()
                            for (i in decimated.indices) {
                                val x = telemetryX(decimated[i].timeMs, result.durationMs, w)
                                val pt = decimated[i]
                                val yStep = padV + plotH * (1f - ((pt.stepSps * unitMult) / maxRate).safeCoerceIn(0f, 1f))
                                val yRope = padV + plotH * (1f - ((pt.ropeRps * unitMult) / maxRate).safeCoerceIn(0f, 1f))
                                if (i == 0) {
                                    cachedStepPath.moveTo(x, yStep)
                                    cachedStepFill.moveTo(x, h)
                                    cachedStepFill.lineTo(x, yStep)
                                    cachedRopePath.moveTo(x, yRope)
                                    cachedRopeFill.moveTo(x, h)
                                    cachedRopeFill.lineTo(x, yRope)
                                } else {
                                    cachedStepPath.lineTo(x, yStep)
                                    cachedStepFill.lineTo(x, yStep)
                                    cachedRopePath.lineTo(x, yRope)
                                    cachedRopeFill.lineTo(x, yRope)
                                }
                            }
                            cachedStepFill.lineTo(w, h)
                            cachedStepFill.close()
                            cachedRopeFill.lineTo(w, h)
                            cachedRopeFill.close()
                        }

                        if (proMode) {
                            for (i in decimated.indices) {
                                if (decimated[i].isTripZone) {
                                    val x = telemetryX(decimated[i].timeMs, result.durationMs, w)
                                    drawRect(
                                        color = CoralAlert.copy(alpha = 0.18f),
                                        topLeft = Offset(x - 2f, 0f),
                                        size = Size(max(4f, w / decimated.size), h)
                                    )
                                }
                            }
                            drawPath(path = cachedRopeFill, brush = areaBrush)
                            drawPath(
                                path = cachedStepPath,
                                color = SkyCyan,
                                style = stepStroke
                            )
                            drawPath(
                                path = cachedRopePath,
                                color = IceMint,
                                style = ropeStroke
                            )
                        } else {
                            drawPath(path = cachedStepFill, brush = areaBrush)
                            drawPath(
                                path = cachedStepPath,
                                color = IceMint,
                                style = ropeStroke
                            )
                        }

                        val cursorX = ((scrubTimeMs.toFloat() / max(1L, result.durationMs)) * w).coerceIn(0f, w)
                        drawLine(Color.White.copy(alpha = 0.92f), Offset(cursorX, 0f), Offset(cursorX, h), 2.2f)
                        drawCircle(IceMint, radius = 4.5f, center = Offset(cursorX, padV))
                    }

                    Spacer(Modifier.height(4.dp))
                    val totalSec = (result.durationMs / 1000L).coerceAtLeast(1L)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text("0s", color = TextSecondary, fontSize = 10.sp)
                        Text("${totalSec / 2}s", color = TextSecondary, fontSize = 10.sp)
                        Text("${totalSec}s", color = TextSecondary, fontSize = 10.sp)
                    }
                }
            }
        }

        if (series.splits5s.isNotEmpty()) {
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = MidnightSurface,
                border = BorderStroke(1.dp, MidnightBorder),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = if (proMode) "5-Second Pace Splits" else "5-Second Rhythm",
                                color = TextPrimary,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.Bold
                            )
                            Text("Tap any bar to jump", color = TextSecondary, fontSize = 10.5.sp)
                        }
                        val safeFatigue = if (series.fatigueDropPct.isFinite()) series.fatigueDropPct else 0f
                        val statusTxt = if (proMode) {
                            if (safeFatigue >= 0f) {
                                String.format(Locale.US, "Fatigue: -%.1f%%", safeFatigue)
                            } else {
                                String.format(Locale.US, "Negative Split: +%.1f%%", abs(safeFatigue))
                            }
                        } else {
                            when {
                                safeFatigue < -10f -> "Strong Finish"
                                safeFatigue <= 12f -> "Steady Pace"
                                else -> "Slowing Down"
                            }
                        }
                        Text(
                            text = statusTxt,
                            color = if (safeFatigue <= 12f) IceMint else GoldAccent,
                            style = TextStyle(fontFeatureSettings = "tnum", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                        )
                    }

                    Spacer(Modifier.height(10.dp))

                    val maxSplitSteps = (series.splits5s.maxOfOrNull { it.totalSteps } ?: 1).coerceAtLeast(1)
                    val safeDurationMs = result.durationMs.coerceAtLeast(0L)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState())
                            .height(112.dp),
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                        verticalAlignment = Alignment.Bottom
                    ) {
                        series.splits5s.forEach { sp ->
                            val frac = (sp.totalSteps.toFloat() / maxSplitSteps.toFloat()).safeCoerceIn(0.08f, 1f)
                            val startMs = (sp.startSec.toLong() * 1000L).coerceIn(0L, safeDurationMs)
                            val endMs = (sp.endSec.toLong() * 1000L).coerceAtLeast(startMs + 1L)
                            val isActiveSplit = scrubTimeMs in startMs until endMs
                            Surface(
                                onClick = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onScrubTimeChanged(startMs)
                                },
                                shape = RoundedCornerShape(8.dp),
                                color = if (isActiveSplit) MidnightElevated else Color.Transparent,
                                border = if (isActiveSplit) BorderStroke(1.dp, IceMint.copy(alpha = 0.65f)) else null,
                                modifier = Modifier
                                    .width(58.dp)
                                    .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                            ) {
                                Column(
                                    modifier = Modifier.padding(horizontal = 2.dp, vertical = 4.dp),
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.Bottom
                                ) {
                                    Text(
                                        text = "${sp.totalSteps}",
                                        color = if (isActiveSplit) IceMint else IceMint.copy(alpha = 0.9f),
                                        style = TextStyle(fontFeatureSettings = "tnum", fontSize = 11.5.sp, fontWeight = FontWeight.ExtraBold),
                                        maxLines = 1
                                    )
                                    Spacer(Modifier.height(3.dp))
                                    Box(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .height((56f * frac).dp)
                                            .clip(RoundedCornerShape(topStart = 6.dp, topEnd = 6.dp))
                                            .background(if (isActiveSplit) IceMint else IceMint.copy(alpha = 0.72f))
                                    )
                                    Spacer(Modifier.height(4.dp))
                                    Text(
                                        text = sp.label,
                                        color = if (isActiveSplit) TextPrimary else TextSecondary,
                                        style = TextStyle(fontFeatureSettings = "tnum", fontSize = 10.sp, fontWeight = if (isActiveSplit) FontWeight.Bold else FontWeight.Normal),
                                        textAlign = TextAlign.Center,
                                        maxLines = 1,
                                        softWrap = false
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * Upgraded Sub-Tab 3: VAR Neural Probability + Visual Rope Passes (decimated <= 180 pts, cached Path)
 * + Zoomed ±2.5s Leg-Drive & Clean HPSS Whip Oscilloscope.
 */
@Composable
fun StudioVarAndLegDriveGraphs(
    result: VideoAnalysisResult,
    scrubTimeMs: Long,
    onScrubTimeChanged: (Long) -> Unit,
    modifier: Modifier = Modifier
) {
    val series = result.telemetrySeries
    val haptics = LocalHapticFeedback.current
    var showDevSignals by rememberSaveable { mutableStateOf(false) }
    val decimated = remember(result) { decimateTelemetryPeakPreserving(series.points, 180) }
    val cachedProbPath = remember(result) { Path() }
    val cachedProbFill = remember(result) { Path() }
    val oscPath = remember(result) { Path() }
    val probabilityStroke = remember { Stroke(width = 3.2f, cap = StrokeCap.Round, join = StrokeJoin.Round) }
    val oscillatorStroke = remember { Stroke(width = 3.0f, cap = StrokeCap.Round, join = StrokeJoin.Round) }

    Column(
        modifier = modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Newbie-friendly AI Confidence summary + 1-tap Developer Signal Lab drawer
        val confPct = series.meanNeuralConfidencePct
        val confQuality = when {
            confPct >= 75 -> "High"
            confPct >= 55 -> "Good"
            else -> "Fair"
        }
        Surface(
            shape = RoundedCornerShape(18.dp),
            color = MidnightSurface,
            border = BorderStroke(1.dp, MidnightBorder),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                        Text(
                            text = "AI Confidence: $confQuality",
                            color = TextPrimary,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "Verified jump rhythm across this clip.",
                            color = TextSecondary,
                            fontSize = 11.5.sp
                        )
                    }
                    Text(
                        text = "$confPct%",
                        color = IceMint,
                        style = TextStyle(fontFeatureSettings = "tnum", fontSize = 16.sp, fontWeight = FontWeight.ExtraBold)
                    )
                }
                if (decimated.size >= 4) {
                    Surface(
                        onClick = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            showDevSignals = !showDevSignals
                        },
                        shape = RoundedCornerShape(12.dp),
                        color = if (showDevSignals) IceMint.copy(alpha = 0.14f) else MidnightElevated,
                        border = BorderStroke(1.dp, if (showDevSignals) IceMint else MidnightBorder),
                        modifier = Modifier
                            .fillMaxWidth()
                            .defaultMinSize(minHeight = 48.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Developer Signal Lab",
                                color = if (showDevSignals) IceMint else TextPrimary,
                                fontSize = 12.5.sp,
                                fontWeight = FontWeight.Bold
                            )
                            Text(
                                text = if (showDevSignals) "Hide Signals" else "Show Signals",
                                color = if (showDevSignals) IceMint else TextSecondary,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }
            }
        }

        if (showDevSignals && decimated.size >= 4) {
            val activePt = remember(series.points, scrubTimeMs) {
                val idx = nearestTelemetryIndex(series.points, scrubTimeMs)
                series.points[idx]
            }

            // Card 1: VAR Neural Probability + Visual Rope Passes
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = MidnightSurface,
                border = BorderStroke(1.dp, IceMint.copy(alpha = 0.45f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("VAR Neural Prob & Rope Passes", color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.Bold)
                            Text("Visual Passes: ${series.verifiedVisualRopePasses} • Mean Conf: ${series.meanNeuralConfidencePct}%", color = TextSecondary, fontSize = 11.5.sp)
                        }
                        Text(
                            text = "P=${(activePt.neuralVarProb * 100f).safeRoundToInt()}%",
                            color = IceMint,
                            style = TextStyle(fontFeatureSettings = "tnum", fontSize = 14.sp, fontWeight = FontWeight.ExtraBold)
                        )
                    }

                    Spacer(Modifier.height(8.dp))

                    val probBrush = remember {
                        Brush.verticalGradient(colors = listOf(IceMint.copy(alpha = 0.28f), Color.Transparent))
                    }
                    val lastCanvasSize = remember(result) { FloatArray(2) { -1f } }
                    val currentOnScrubChanged by rememberUpdatedState(onScrubTimeChanged)

                    Canvas(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(126.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(DeepMidnight)
                            .pointerInput(result.durationMs) {
                                detectTapGestures { offset ->
                                    val frac = (offset.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                    currentOnScrubChanged((frac * result.durationMs).toLong())
                                }
                            }
                            .pointerInput(result.durationMs) {
                                detectHorizontalDragGestures { change, _ ->
                                    change.consume()
                                    val frac = (change.position.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                    currentOnScrubChanged((frac * result.durationMs).toLong())
                                }
                            }
                    ) {
                        val w = size.width
                        val h = size.height
                        val padV = 12f
                        val plotH = h - padV * 2f

                        val y50 = padV + plotH * 0.5f
                        drawLine(MidnightBorder, Offset(0f, y50), Offset(w, y50), 1f)

                        if (w != lastCanvasSize[0] || h != lastCanvasSize[1]) {
                            lastCanvasSize[0] = w
                            lastCanvasSize[1] = h
                            cachedProbPath.reset()
                            cachedProbFill.reset()
                            for (i in decimated.indices) {
                                val x = telemetryX(decimated[i].timeMs, result.durationMs, w)
                                val yP = padV + plotH * (1f - decimated[i].neuralVarProb.safeCoerceIn(0f, 1f))
                                if (i == 0) {
                                    cachedProbPath.moveTo(x, yP)
                                    cachedProbFill.moveTo(x, h)
                                    cachedProbFill.lineTo(x, yP)
                                } else {
                                    cachedProbPath.lineTo(x, yP)
                                    cachedProbFill.lineTo(x, yP)
                                }
                            }
                            cachedProbFill.lineTo(w, h)
                            cachedProbFill.close()
                        }

                        for (i in decimated.indices) {
                            if (decimated[i].visualRopePass) {
                                val x = telemetryX(decimated[i].timeMs, result.durationMs, w)
                                drawRect(
                                    color = SkyCyan.copy(alpha = 0.85f),
                                    topLeft = Offset(x - 1.5f, 4f),
                                    size = Size(3f, 14f)
                                )
                            }
                        }

                        drawPath(path = cachedProbFill, brush = probBrush)
                        drawPath(
                            path = cachedProbPath,
                            color = IceMint,
                            style = probabilityStroke
                        )

                        val cursorX = ((scrubTimeMs.toFloat() / max(1L, result.durationMs)) * w).coerceIn(0f, w)
                        drawLine(GoldAccent, Offset(cursorX, 0f), Offset(cursorX, h), 2.2f)
                    }
                }
            }

            // Card 2: Zoomed ±2.5s Leg-Drive & HPSS Clean-Whip Oscilloscope
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = MidnightSurface,
                border = BorderStroke(1.dp, MidnightBorder),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Leg-Drive & Clean-Whip (±2.5s Zoom)", color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.Bold)
                    Text("Gold = rope whip • Cyan = L/R knee-ankle drive", color = TextSecondary, fontSize = 11.5.sp)
                    Spacer(Modifier.height(8.dp))

                    Canvas(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(114.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(DeepMidnight)
                    ) {
                        val w = size.width
                        val h = size.height
                        val midY = h * 0.5f
                        val winHalfMs = 2_500L
                        val tLo = scrubTimeMs - winHalfMs
                        val tHi = scrubTimeMs + winHalfMs

                        drawLine(MidnightBorder, Offset(0f, midY), Offset(w, midY), 1f)

                        oscPath.reset()
                        var started = false
                        val points = series.points
                        var ptIdx = lowerBoundTelemetryPoint(points, tLo)
                        while (ptIdx < points.size) {
                            val pt = points[ptIdx]
                            if (pt.timeMs > tHi) break
                            val x = ((pt.timeMs - tLo).toFloat() / (winHalfMs * 2f)) * w
                            val whipVal = max(
                                pt.cleanWhipEnergy.safeCoerceIn(0f, 1.5f),
                                pt.whipEnergy.safeCoerceIn(0f, 1.5f)
                            )
                            val barH = (whipVal * (h * 0.82f)).coerceIn(0f, h)
                            if (barH > 2f) {
                                drawRect(
                                    color = GoldAccent.copy(alpha = 0.44f),
                                    topLeft = Offset(x - 2f, h - barH),
                                    size = Size(4f, barH)
                                )
                            }
                            val oscVal = pt.legOscillator.safeCoerceIn(-1.5f, 1.5f)
                            val wy = (midY - oscVal * (h * 0.40f)).coerceIn(0f, h)
                            if (!started) {
                                oscPath.moveTo(x, wy)
                                started = true
                            } else {
                                oscPath.lineTo(x, wy)
                            }
                            ptIdx++
                        }
                        if (started) {
                            drawPath(
                                path = oscPath,
                                color = SkyCyan,
                                style = oscillatorStroke
                            )
                        }

                        val events = result.telemetryEvents
                        var evIdx = lowerBoundTelemetryEvent(events, tLo)
                        while (evIdx < events.size) {
                            val ev = events[evIdx]
                            if (ev.timestampMs > tHi) break
                            val x = ((ev.timestampMs - tLo).toFloat() / (winHalfMs * 2f)) * w
                            val isRight = (ev.jumpNumber % 2 == 1)
                            drawCircle(
                                color = if (isRight) IceMint else SkyCyan,
                                radius = if (isRight) 5.0f else 3.8f,
                                center = Offset(x, if (isRight) h * 0.22f else h * 0.78f)
                            )
                            evIdx++
                        }

                        drawLine(Color.White, Offset(w * 0.5f, 0f), Offset(w * 0.5f, h), 2f)
                    }
                }
            }
        }
    }
}
