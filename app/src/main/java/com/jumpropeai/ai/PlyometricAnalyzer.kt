package com.jumpropeai.ai

import java.util.Locale
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class PlyometricSnapshot(
    val lastJumpHeightCm: Float = 0f,
    val avgJumpHeightCm: Float = 0f,
    val lastGctMs: Int = 0,
    val avgGctMs: Int = 0,
    val reactiveStrengthIndex: Float = 0f,
    val lrSymmetryPct: Int = 100,
    val efficiencyLabel: String = "Calibrating Force-Plate...",
    val anklePeakAsymmetryPct: Float = 0f,
    val wristAmplitudeAsymmetryPct: Float = 0f,
    val bilateralAsymmetryIndexPct: Float = 0f,
    val dominantSide: String = "Balanced",
    val lastFlightTimeMs: Int = 0,
    val avgFlightTimeMs: Int = 0
)

/**
 * Jumpvex v4.5 / v19 / [SIG-12] - Virtual Plyometric Force-Plate v2 & Bilateral Asymmetry Tracker (Zero-GC).
 *
 * Derives sports-science lab metrics strictly from smartphone camera + optional 100 Hz audio timestamps:
 * - Sub-frame parabolic velocity crossing for takeoff/landing edges at 30/60 FPS camera cadence
 * - Optional 100 Hz audio-fused landing snap within +/-35 ms of the visual landing edge
 * - Flight Time (t_f, ms) & Ballistic Jump Height: h = (1/8) * g * t_f^2 (cm)
 * - Ground Contact Time (GCT, ms) between consecutive airborne phases
 * - Reactive Strength Index (flight-ratio): RSI_flight = t_f / t_c
 * - Cycle-pair trick-gated Bilateral Asymmetry Index (`[SIG-06]` / `[SIG-12]`): evaluates alternating
 *   footwork (Boxer Step / Heel-Toe) over 2-jump pairs so intentional alternation is not penalized as injury.
 */
class PlyometricAnalyzer {

    private companion object {
        const val GRAVITY_MS2 = 9.80665f
        const val MIN_FLIGHT_MS = 90L
        const val MAX_FLIGHT_MS = 650L
        const val MIN_GCT_MS = 70L
        const val MAX_GCT_MS = 600L
        const val RING_SIZE = 32
        const val MIN_INTERP_DT_MS = 10L
        const val MAX_INTERP_DT_MS = 60L
        const val AUDIO_SNAP_WINDOW_MS = 35.0
        const val ALTERNATING_BIAS_PRODUCT_THRESH = -0.08f
    }

    private var wasAirborne = false
    private var takeoffMs = -1.0
    private var lastLandingMs = -1.0

    // 3-point ankle Y trajectory buffer for sub-frame parabolic velocity crossing (Zero-GC)
    private var histCount = 0
    private var histT0 = 0L
    private var histT1 = 0L
    private var histT2 = 0L
    private var histY0 = Float.NaN
    private var histY1 = Float.NaN
    private var histY2 = Float.NaN

    private val heightRing = FloatArray(RING_SIZE)
    private var heightHead = 0
    private var heightCount = 0

    private val flightRing = FloatArray(RING_SIZE)
    private var flightHead = 0
    private var flightCount = 0

    private val gctRing = IntArray(RING_SIZE)
    private var gctHead = 0
    private var gctCount = 0

    private val ankleAsymRing = FloatArray(RING_SIZE)
    private var ankleAsymHead = 0
    private var ankleAsymCount = 0

    private val wristAsymRing = FloatArray(RING_SIZE)
    private var wristAsymHead = 0
    private var wristAsymCount = 0

    private val sideBiasRing = FloatArray(RING_SIZE)
    private var sideBiasHead = 0
    private var sideBiasCount = 0

    private var hasLeftAnkleBase = false
    private var hasRightAnkleBase = false
    private var baseLeftAnkleY = 0f
    private var baseRightAnkleY = 0f
    private var flightMaxLeftLift = 0f
    private var flightMaxRightLift = 0f

    // Cycle-pair state for alternating footwork (Boxer Step / Heel-Toe) symmetry gating
    private var hasPrevJumpLift = false
    private var prevJumpLeftLift = 0f
    private var prevJumpRightLift = 0f
    private var prevJumpAnkleBias = 0f

    private var hasLeftWristCycle = false
    private var lWristMinY = 0f
    private var lWristMaxY = 0f
    private var lWristMinX = 0f
    private var lWristMaxX = 0f
    private var hasLeftWristX = false

    private var hasRightWristCycle = false
    private var rWristMinY = 0f
    private var rWristMaxY = 0f
    private var rWristMinX = 0f
    private var rWristMaxX = 0f
    private var hasRightWristX = false

    private var symSum = 0f
    private var symCount = 0

    private var lastHeightCm = 0f
    private var lastFlightMs = 0
    private var lastGctMs = 0
    private var cachedSnapshot = PlyometricSnapshot()

    @Synchronized
    fun reset() {
        wasAirborne = false
        takeoffMs = -1.0
        lastLandingMs = -1.0
        histCount = 0
        histT0 = 0L
        histT1 = 0L
        histT2 = 0L
        histY0 = Float.NaN
        histY1 = Float.NaN
        histY2 = Float.NaN
        heightHead = 0
        heightCount = 0
        flightHead = 0
        flightCount = 0
        gctHead = 0
        gctCount = 0
        ankleAsymHead = 0
        ankleAsymCount = 0
        wristAsymHead = 0
        wristAsymCount = 0
        sideBiasHead = 0
        sideBiasCount = 0
        hasLeftAnkleBase = false
        hasRightAnkleBase = false
        baseLeftAnkleY = 0f
        baseRightAnkleY = 0f
        flightMaxLeftLift = 0f
        flightMaxRightLift = 0f
        hasPrevJumpLift = false
        prevJumpLeftLift = 0f
        prevJumpRightLift = 0f
        prevJumpAnkleBias = 0f
        hasLeftWristCycle = false
        hasRightWristCycle = false
        hasLeftWristX = false
        hasRightWristX = false
        symSum = 0f
        symCount = 0
        lastHeightCm = 0f
        lastFlightMs = 0
        lastGctMs = 0
        cachedSnapshot = PlyometricSnapshot()
    }

    /**
     * Convenience Zero-GC entry point extracting normalized Left/Right ankle & wrist coordinates from [PoseFrame].
     */
    @Synchronized
    fun processPoseFrame(
        timestampMs: Long,
        isAirborne: Boolean,
        poseFrame: PoseFrame,
        audioLandingTimestampMs: Long = -1L,
        isAlternatingTrick: Boolean = false
    ): PlyometricSnapshot {
        val h = poseFrame.imageHeight
        val w = poseFrame.imageWidth
        if (h <= 0 || w <= 0) {
            return processFrame(
                timestampMs = timestampMs,
                isAirborne = isAirborne,
                audioLandingTimestampMs = audioLandingTimestampMs,
                isAlternatingTrick = isAlternatingTrick
            )
        }
        val invH = 1f / h.toFloat()
        val invW = 1f / w.toFloat()
        val lAnk = poseFrame.landmarks[BodyLandmark.LEFT_ANKLE]?.takeIf { it.confidence >= 0.4f }
        val rAnk = poseFrame.landmarks[BodyLandmark.RIGHT_ANKLE]?.takeIf { it.confidence >= 0.4f }
        val lWri = poseFrame.landmarks[BodyLandmark.LEFT_WRIST]?.takeIf { it.confidence >= 0.4f }
        val rWri = poseFrame.landmarks[BodyLandmark.RIGHT_WRIST]?.takeIf { it.confidence >= 0.4f }

        val lAnkY = if (lAnk != null && lAnk.y.isFinite()) lAnk.y * invH else Float.NaN
        val rAnkY = if (rAnk != null && rAnk.y.isFinite()) rAnk.y * invH else Float.NaN
        val lWriY = if (lWri != null && lWri.y.isFinite()) lWri.y * invH else Float.NaN
        val rWriY = if (rWri != null && rWri.y.isFinite()) rWri.y * invH else Float.NaN
        val lWriX = if (lWri != null && lWri.x.isFinite()) lWri.x * invW else Float.NaN
        val rWriX = if (rWri != null && rWri.x.isFinite()) rWri.x * invW else Float.NaN

        return processFrame(
            timestampMs = timestampMs,
            isAirborne = isAirborne,
            leftAnkleY = lAnkY,
            rightAnkleY = rAnkY,
            leftWristY = lWriY,
            rightWristY = rWriY,
            leftWristX = lWriX,
            rightWristX = rWriX,
            audioLandingTimestampMs = audioLandingTimestampMs,
            isAlternatingTrick = isAlternatingTrick
        )
    }

    /**
     * Sub-frame parabolic velocity zero-crossing / transition refinement when consecutive frames
     * arrive at dense camera cadence (10..60 ms). Falls back to exact [fallbackMs] on sparse steps.
     */
    private fun refineEdgeSubFrameMs(fallbackMs: Long, isTakeoff: Boolean): Double {
        if (histCount < 3 || !histY0.isFinite() || !histY1.isFinite() || !histY2.isFinite()) {
            return fallbackMs.toDouble()
        }
        val dt1 = histT1 - histT0
        val dt2 = histT2 - histT1
        if (dt1 !in MIN_INTERP_DT_MS..MAX_INTERP_DT_MS || dt2 !in MIN_INTERP_DT_MS..MAX_INTERP_DT_MS) {
            return fallbackMs.toDouble()
        }
        // Screen Y decreases upward: takeoff transitions velocity from >=0 to <0; landing from >0 to <=0
        val v1 = (histY1 - histY0).toDouble() / dt1.toDouble()
        val v2 = (histY2 - histY1).toDouble() / dt2.toDouble()
        val dv = v2 - v1
        val hasCrossing = if (isTakeoff) {
            v1 >= 0.0 && v2 < 0.0 && abs(dv) > 1e-6
        } else {
            v1 > 0.0 && v2 <= 0.0 && abs(dv) > 1e-6
        }
        if (!hasCrossing) {
            return fallbackMs.toDouble()
        }
        val tMid1 = histT0.toDouble() + 0.5 * dt1.toDouble()
        val tMid2 = histT1.toDouble() + 0.5 * dt2.toDouble()
        val frac = (-v1 / dv).coerceIn(0.0, 1.0)
        val refined = tMid1 + frac * (tMid2 - tMid1)
        return if (refined.isFinite()) {
            refined.coerceIn(histT1.toDouble(), histT2.toDouble())
        } else {
            fallbackMs.toDouble()
        }
    }

    /**
     * Feeds airborne state & left/right ankle and wrist positions per frame (Zero-GC).
     */
    @Synchronized
    fun processFrame(
        timestampMs: Long,
        isAirborne: Boolean,
        leftAnkleY: Float = Float.NaN,
        rightAnkleY: Float = Float.NaN,
        bodyHeightNorm: Float = 0.45f,
        leftWristY: Float = Float.NaN,
        rightWristY: Float = Float.NaN,
        leftWristX: Float = Float.NaN,
        rightWristX: Float = Float.NaN,
        audioLandingTimestampMs: Long = -1L,
        isAlternatingTrick: Boolean = false
    ): PlyometricSnapshot {
        val meanAnkleY = when {
            leftAnkleY.isFinite() && rightAnkleY.isFinite() -> 0.5f * (leftAnkleY + rightAnkleY)
            leftAnkleY.isFinite() -> leftAnkleY
            rightAnkleY.isFinite() -> rightAnkleY
            else -> Float.NaN
        }
        histT0 = histT1
        histT1 = histT2
        histT2 = timestampMs
        histY0 = histY1
        histY1 = histY2
        histY2 = meanAnkleY
        if (histCount < 3) histCount++

        if (!isAirborne) {
            if (leftAnkleY.isFinite()) {
                baseLeftAnkleY = if (!hasLeftAnkleBase) {
                    hasLeftAnkleBase = true
                    leftAnkleY
                } else {
                    baseLeftAnkleY + 0.25f * (leftAnkleY - baseLeftAnkleY)
                }
            }
            if (rightAnkleY.isFinite()) {
                baseRightAnkleY = if (!hasRightAnkleBase) {
                    hasRightAnkleBase = true
                    rightAnkleY
                } else {
                    baseRightAnkleY + 0.25f * (rightAnkleY - baseRightAnkleY)
                }
            }
        } else {
            if (hasLeftAnkleBase && leftAnkleY.isFinite()) {
                val liftL = (baseLeftAnkleY - leftAnkleY).coerceAtLeast(0f)
                if (liftL > flightMaxLeftLift) flightMaxLeftLift = liftL
            }
            if (hasRightAnkleBase && rightAnkleY.isFinite()) {
                val liftR = (baseRightAnkleY - rightAnkleY).coerceAtLeast(0f)
                if (liftR > flightMaxRightLift) flightMaxRightLift = liftR
            }
        }

        if (leftWristY.isFinite()) {
            if (!hasLeftWristCycle) {
                hasLeftWristCycle = true
                lWristMinY = leftWristY
                lWristMaxY = leftWristY
                if (leftWristX.isFinite()) {
                    hasLeftWristX = true
                    lWristMinX = leftWristX
                    lWristMaxX = leftWristX
                } else {
                    hasLeftWristX = false
                }
            } else {
                lWristMinY = min(lWristMinY, leftWristY)
                lWristMaxY = max(lWristMaxY, leftWristY)
                if (leftWristX.isFinite()) {
                    if (!hasLeftWristX) {
                        hasLeftWristX = true
                        lWristMinX = leftWristX
                        lWristMaxX = leftWristX
                    } else {
                        lWristMinX = min(lWristMinX, leftWristX)
                        lWristMaxX = max(lWristMaxX, leftWristX)
                    }
                }
            }
        }
        if (rightWristY.isFinite()) {
            if (!hasRightWristCycle) {
                hasRightWristCycle = true
                rWristMinY = rightWristY
                rWristMaxY = rightWristY
                if (rightWristX.isFinite()) {
                    hasRightWristX = true
                    rWristMinX = rightWristX
                    rWristMaxX = rightWristX
                } else {
                    hasRightWristX = false
                }
            } else {
                rWristMinY = min(rWristMinY, rightWristY)
                rWristMaxY = max(rWristMaxY, rightWristY)
                if (rightWristX.isFinite()) {
                    if (!hasRightWristX) {
                        hasRightWristX = true
                        rWristMinX = rightWristX
                        rWristMaxX = rightWristX
                    } else {
                        rWristMinX = min(rWristMinX, rightWristX)
                        rWristMaxX = max(rWristMaxX, rightWristX)
                    }
                }
            }
        }

        var snapshotDirty = false
        if (isAirborne && !wasAirborne) {
            // Takeoff edge with sub-frame parabolic velocity crossing refinement
            val refinedTakeoff = refineEdgeSubFrameMs(timestampMs, isTakeoff = true)
            takeoffMs = refinedTakeoff
            flightMaxLeftLift = 0f
            flightMaxRightLift = 0f
            if (lastLandingMs > 0.0) {
                val gct = (refinedTakeoff - lastLandingMs).roundToInt()
                if (gct in MIN_GCT_MS..MAX_GCT_MS) {
                    lastGctMs = gct
                    gctRing[gctHead] = gct
                    gctHead = (gctHead + 1) % RING_SIZE
                    if (gctCount < RING_SIZE) gctCount++
                    snapshotDirty = true
                }
            }
        } else if (!isAirborne && wasAirborne && takeoffMs >= 0.0) {
            // Landing edge with sub-frame parabolic refinement + optional 100 Hz audio-fused snap
            var refinedLanding = refineEdgeSubFrameMs(timestampMs, isTakeoff = false)
            if (audioLandingTimestampMs > 0L && abs(audioLandingTimestampMs.toDouble() - refinedLanding) <= AUDIO_SNAP_WINDOW_MS) {
                refinedLanding = audioLandingTimestampMs.toDouble()
            }
            val flightMs = (refinedLanding - takeoffMs).toFloat()
            lastLandingMs = refinedLanding
            if (flightMs >= MIN_FLIGHT_MS.toFloat() && flightMs <= MAX_FLIGHT_MS.toFloat()) {
                val tfSec = flightMs / 1000f
                // h = 1/8 * g * t_f^2 in meters -> * 100 for cm
                val heightCm = (0.125f * GRAVITY_MS2 * tfSec * tfSec * 100f).coerceIn(1.0f, 55.0f)
                lastHeightCm = heightCm
                heightRing[heightHead] = heightCm
                heightHead = (heightHead + 1) % RING_SIZE
                if (heightCount < RING_SIZE) heightCount++

                lastFlightMs = flightMs.roundToInt()
                flightRing[flightHead] = flightMs
                flightHead = (flightHead + 1) % RING_SIZE
                if (flightCount < RING_SIZE) flightCount++
            }

            var hasAnkleBias = false
            var ankleBias = 0f
            if (flightMaxLeftLift > 1e-4f || flightMaxRightLift > 1e-4f) {
                val rawDenom = max(flightMaxLeftLift, flightMaxRightLift).coerceAtLeast(1e-4f)
                val rawAnkleBias = ((flightMaxLeftLift - flightMaxRightLift) / rawDenom).coerceIn(-1f, 1f)
                val isAlternatingPair = isAlternatingTrick ||
                    (hasPrevJumpLift && (prevJumpAnkleBias * rawAnkleBias) < ALTERNATING_BIAS_PRODUCT_THRESH)

                val evalL = if (isAlternatingPair && hasPrevJumpLift) {
                    max(prevJumpLeftLift, flightMaxLeftLift)
                } else {
                    flightMaxLeftLift
                }
                val evalR = if (isAlternatingPair && hasPrevJumpLift) {
                    max(prevJumpRightLift, flightMaxRightLift)
                } else {
                    flightMaxRightLift
                }
                val denom = max(evalL, evalR).coerceAtLeast(1e-4f)
                val asym = (100f * abs(evalL - evalR) / denom).coerceIn(0f, 100f)
                ankleBias = ((evalL - evalR) / denom).coerceIn(-1f, 1f)
                hasAnkleBias = true

                // Only record into the injury-asymmetry ring on non-alternating jumps or completed alternating pairs
                if (!isAlternatingTrick || hasPrevJumpLift) {
                    ankleAsymRing[ankleAsymHead] = asym
                    ankleAsymHead = (ankleAsymHead + 1) % RING_SIZE
                    if (ankleAsymCount < RING_SIZE) ankleAsymCount++
                }
                prevJumpLeftLift = flightMaxLeftLift
                prevJumpRightLift = flightMaxRightLift
                prevJumpAnkleBias = rawAnkleBias
                hasPrevJumpLift = true
            }
            var hasWristBias = false
            var wristBias = 0f
            if (hasLeftWristCycle && hasRightWristCycle) {
                val spanLY = lWristMaxY - lWristMinY
                val spanLX = if (hasLeftWristX) lWristMaxX - lWristMinX else 0f
                val ampL = hypot(spanLX, spanLY)
                val spanRY = rWristMaxY - rWristMinY
                val spanRX = if (hasRightWristX) rWristMaxX - rWristMinX else 0f
                val ampR = hypot(spanRX, spanRY)
                if (ampL > 1e-4f || ampR > 1e-4f) {
                    val wDenom = max(ampL, ampR).coerceAtLeast(1e-4f)
                    val wAsym = (100f * abs(ampL - ampR) / wDenom).coerceIn(0f, 100f)
                    wristBias = ((ampL - ampR) / wDenom).coerceIn(-1f, 1f)
                    hasWristBias = true
                    wristAsymRing[wristAsymHead] = wAsym
                    wristAsymHead = (wristAsymHead + 1) % RING_SIZE
                    if (wristAsymCount < RING_SIZE) wristAsymCount++
                }
            }
            if (hasAnkleBias || hasWristBias) {
                val compositeBias = when {
                    hasAnkleBias && hasWristBias -> (0.60f * ankleBias + 0.40f * wristBias).coerceIn(-1f, 1f)
                    hasAnkleBias -> ankleBias
                    else -> wristBias
                }
                sideBiasRing[sideBiasHead] = compositeBias
                sideBiasHead = (sideBiasHead + 1) % RING_SIZE
                if (sideBiasCount < RING_SIZE) sideBiasCount++
            }
            flightMaxLeftLift = 0f
            flightMaxRightLift = 0f
            hasLeftWristCycle = false
            hasRightWristCycle = false
            hasLeftWristX = false
            hasRightWristX = false
            snapshotDirty = true
        }
        wasAirborne = isAirborne

        if (isAirborne && !isAlternatingTrick && leftAnkleY.isFinite() && rightAnkleY.isFinite() && bodyHeightNorm > 0.1f) {
            val asymRatio = abs(leftAnkleY - rightAnkleY) / bodyHeightNorm
            val frameSym = (100f - asymRatio * 420f).coerceIn(45f, 100f)
            symSum += frameSym
            symCount++
        }

        if (snapshotDirty) {
            cachedSnapshot = buildSnapshot()
        }
        return cachedSnapshot
    }

    @Synchronized
    fun snapshot(): PlyometricSnapshot = cachedSnapshot

    private fun buildSnapshot(): PlyometricSnapshot {
        val avgH = if (heightCount > 0) {
            var s = 0f
            for (i in 0 until heightCount) s += heightRing[i]
            s / heightCount
        } else 0f

        val avgFlightMs = if (flightCount > 0) {
            var s = 0f
            for (i in 0 until flightCount) s += flightRing[i]
            s / flightCount
        } else 0f

        val avgGct = if (gctCount > 0) {
            var s = 0
            for (i in 0 until gctCount) s += gctRing[i]
            s / gctCount
        } else 0

        // [SIG-12] RSI_flight = t_f / t_c (dimensionless flight-to-contact ratio)
        val rsi = if (avgFlightMs > 0f && avgGct > 0) {
            (avgFlightMs / avgGct.toFloat()).coerceIn(0f, 6.0f)
        } else 0f

        val sym = if (symCount > 0) (symSum / symCount).roundToInt().coerceIn(0, 100) else 100

        val avgAnkleAsym = if (ankleAsymCount > 0) {
            var s = 0f
            for (i in 0 until ankleAsymCount) s += ankleAsymRing[i]
            (s / ankleAsymCount).coerceIn(0f, 100f)
        } else 0f

        val avgWristAsym = if (wristAsymCount > 0) {
            var s = 0f
            for (i in 0 until wristAsymCount) s += wristAsymRing[i]
            (s / wristAsymCount).coerceIn(0f, 100f)
        } else 0f

        val compositeAsym = when {
            ankleAsymCount > 0 && wristAsymCount > 0 ->
                (0.60f * avgAnkleAsym + 0.40f * avgWristAsym).coerceIn(0f, 100f)
            ankleAsymCount > 0 -> avgAnkleAsym
            wristAsymCount > 0 -> avgWristAsym
            else -> 0f
        }

        val meanBias = if (sideBiasCount > 0) {
            var s = 0f
            for (i in 0 until sideBiasCount) s += sideBiasRing[i]
            s / sideBiasCount
        } else 0f

        val domSide = when {
            meanBias > 0.10f -> "Left"
            meanBias < -0.10f -> "Right"
            else -> "Balanced"
        }

        val label = when {
            heightCount < 3 -> "Calibrating Force-Plate..."
            avgGct in 1..155 && avgH <= 6.5f -> "Elite Elastic Spring (GCT ${avgGct}ms)"
            avgH > 11.5f -> "High Clearance (${String.format(Locale.US, "%.1f", avgH)}cm) - Relax jump height"
            avgGct > 225 -> "Heavy Landing (${avgGct}ms) - Stay on balls of feet"
            else -> "Balanced Plyometrics (RSI ${String.format(Locale.US, "%.2f", rsi)})"
        }

        return PlyometricSnapshot(
            lastJumpHeightCm = lastHeightCm,
            avgJumpHeightCm = avgH,
            lastGctMs = lastGctMs,
            avgGctMs = avgGct,
            reactiveStrengthIndex = rsi,
            lrSymmetryPct = sym,
            efficiencyLabel = label,
            anklePeakAsymmetryPct = avgAnkleAsym,
            wristAmplitudeAsymmetryPct = avgWristAsym,
            bilateralAsymmetryIndexPct = compositeAsym,
            dominantSide = domSide,
            lastFlightTimeMs = lastFlightMs,
            avgFlightTimeMs = avgFlightMs.roundToInt()
        )
    }
}
