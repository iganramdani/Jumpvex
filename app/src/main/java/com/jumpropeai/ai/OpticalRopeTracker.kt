package com.jumpropeai.ai

import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class OpticalRopeSignal(
    val horizontalMotionEnergy: Float = 0f,
    val overheadArcEnergy: Float = 0f,
    val ropePassConfirmed: Boolean = false,
    val verifiedPassCount: Int = 0,
    val passesInCurrentFlight: Int = 0,
    val kneeAnkleOpticalEnergy: Float = 0f,
    val flickerSuppressed: Boolean = false,
    val roiMeanLuma: Float = 0f,
    val roiEdgeContrast: Float = 0f,
    val isOpticalUncertain: Boolean = false
)

/**
 * Jumpvex v19 — Rotation-Aware Dual-Zone Visual Rope & Sub-Heel Cable Tracker (Zero-GC + Rust DSP).
 *
 * 1. **Dynamic Heel-Anchored ROI (`<= 7.2 KB`)**: Tracks `LEFT/RIGHT_HEEL` (with fallback to
 *    `FOOT_INDEX` / `ANKLE`) directly in raw sensor `NV21` Y-luma space without YUV->RGB conversion.
 * 2. **Rust / Zero-Copy DirectByteBuffer Differencing (`[CAM-01]`)**: Evaluates `Frame[t] - Frame[t-1]`
 *    with 1-second static floor tile grout masking, median ambient subtraction, and 50/60 Hz AC flicker guard.
 * 3. **Heel Phase Correlation & Multi-Under Counter (`1x / 2x DU / 3x TU`)**: Requires airborne state,
 *    flicker-clean signal, and calibrated heel lift when supplied.
 */
class OpticalRopeTracker {

    companion object {
        const val ROI_W = 80
        const val ROI_H = 24
        const val ROI_SIZE = ROI_W * ROI_H

        const val ARC_W = 64
        const val ARC_H = 20
        const val ARC_SIZE = ARC_W * ARC_H

        const val MIN_HEEL_PHASE_LIFT_NORM = 0.015f
        const val MIN_VALID_LUMA = 22.0f
        const val MAX_VALID_LUMA = 242.0f
        const val OVERHEAD_TO_SUBFOOT_MIN_MS = 90L
        const val OVERHEAD_TO_SUBFOOT_MAX_MS = 360L
        const val MIN_VALID_EDGE_CONTRAST = 2.5f
        private const val STATIC_MASK_CALIB_WINDOW_MS = 1_000L
        private const val MIN_WHIP_STREAK_ENERGY = 13.5f
        private const val REFRACTORY_MS = 95L
        /** Matches `extract_poses.py:505` (`clip(opt_subfoot / 10.0, 0.0, 6.0)`). */
        const val CH19_PYTHON_SCALE_DIVISOR = 10.0f

        fun normalizedCh19Energy(signal: OpticalRopeSignal): Float {
            if (signal.isOpticalUncertain || !signal.horizontalMotionEnergy.isFinite()) return 0f
            return (signal.horizontalMotionEnergy / CH19_PYTHON_SCALE_DIVISOR).coerceIn(0f, 6f)
        }
    }

    private val subFootBuf = ByteArray(ROI_SIZE)
    private val subFootCurrDirect: ByteBuffer =
        ByteBuffer.allocateDirect(ROI_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    private val subFootPrevDirect: ByteBuffer =
        ByteBuffer.allocateDirect(ROI_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    private val subFootPrev2Direct: ByteBuffer =
        ByteBuffer.allocateDirect(ROI_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    private val subFootBgMaskDirect: ByteBuffer =
        ByteBuffer.allocateDirect(ROI_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    private val subFootStateDirect: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.OPTICAL_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    private val arcBuf = ByteArray(ARC_SIZE)
    private val prevArcLuma = ByteArray(ARC_SIZE)

    private var hasPrev = false
    private var hasPrev2 = false
    private var prevFrameWasTransient = false
    private var groundedFloorY = 0f
    private var hasGroundedFloorY = false
    private var baselineEnergyEma = 4.0f
    private var baselineArcEma = 3.5f
    private var lastPassMs = -10_000L
    private var lastTimestampMs = Long.MIN_VALUE
    private var staticCalibStartMs = Long.MIN_VALUE
    private var lastOverheadPeakMs = Long.MIN_VALUE
    private var wasAirborne = false
    private var currentFlightPasses = 0
    private var lastCompletedFlightPasses = 0

    var verifiedPassCount: Int = 0
        private set

    fun reset() {
        hasPrev = false
        hasPrev2 = false
        prevFrameWasTransient = false
        groundedFloorY = 0f
        hasGroundedFloorY = false
        baselineEnergyEma = 4.0f
        baselineArcEma = 3.5f
        lastPassMs = -10_000L
        lastTimestampMs = Long.MIN_VALUE
        staticCalibStartMs = Long.MIN_VALUE
        lastOverheadPeakMs = Long.MIN_VALUE
        wasAirborne = false
        currentFlightPasses = 0
        lastCompletedFlightPasses = 0
        verifiedPassCount = 0
        for (i in 0 until ROI_SIZE) {
            subFootBgMaskDirect.put(i, 0)
            subFootPrevDirect.put(i, 0)
            subFootPrev2Direct.put(i, 0)
        }
        for (i in 0 until JumpvexNativeBridge.OPTICAL_STATE_FLOATS) {
            subFootStateDirect.putFloat(i * 4, 0f)
        }
        hasLegPrev = false
        prevArcLuma.fill(0)
        legRoiPrev.fill(0)
        bgRoiPrev.fill(0)
    }

    /** Clears only the previous ROI luma snapshot on IDLE -> ACTIVE wake so stale luma is never diffed. */
    fun resetPrevFrame() {
        hasPrev = false
        hasPrev2 = false
        prevFrameWasTransient = false
        lastTimestampMs = Long.MIN_VALUE
    }

    /**
     * Extracts rotation-corrected Heel-Tracked & Overhead-Arc Y-luma patches directly from an `NV21`
     * frame buffer and evaluates visual cable pass events in Rust/DirectByteBuffer with Zero-GC!
     */
    fun processNv21Frame(
        nv21: ByteArray,
        imgW: Int,
        imgH: Int,
        rotationDegrees: Int,
        effW: Int,
        effH: Int,
        poseFrame: PoseFrame,
        isAirborne: Boolean,
        heelVerticalLiftNorm: Float = Float.NaN,
        isMirrored: Boolean = false
    ): OpticalRopeSignal {
        val yPlaneLen = imgW * imgH
        if (imgW <= 8 || imgH <= 8 || effW <= 8 || effH <= 8 || nv21.size < yPlaneLen) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        val lHeel = poseFrame.landmarks[BodyLandmark.LEFT_HEEL]
        val lFootIndex = poseFrame.landmarks[BodyLandmark.LEFT_FOOT_INDEX]
        val lAnkle = poseFrame.landmarks[BodyLandmark.LEFT_ANKLE]
        val rHeel = poseFrame.landmarks[BodyLandmark.RIGHT_HEEL]
        val rFootIndex = poseFrame.landmarks[BodyLandmark.RIGHT_FOOT_INDEX]
        val rAnkle = poseFrame.landmarks[BodyLandmark.RIGHT_ANKLE]
        val lAnchor = lHeel ?: lFootIndex ?: lAnkle
        val rAnchor = rHeel ?: rFootIndex ?: rAnkle
        if (lAnchor == null && rAnchor == null) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        val lSh = poseFrame.landmarks[BodyLandmark.LEFT_SHOULDER]
        val rSh = poseFrame.landmarks[BodyLandmark.RIGHT_SHOULDER]
        val lHip = poseFrame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = poseFrame.landmarks[BodyLandmark.RIGHT_HIP]
        val shY = when {
            lSh != null && rSh != null -> 0.5f * (lSh.y + rSh.y)
            lSh != null -> lSh.y
            rSh != null -> rSh.y
            else -> effH * 0.3f
        }
        val hipY = when {
            lHip != null && rHip != null -> 0.5f * (lHip.y + rHip.y)
            lHip != null -> lHip.y
            rHip != null -> rHip.y
            else -> shY + effH * 0.22f
        }
        val torsoScale = max(abs(hipY - shY), effH * 0.08f)

        val footCenterX = when {
            lAnchor != null && rAnchor != null -> 0.5f * (lAnchor.x + rAnchor.x)
            lAnchor != null -> lAnchor.x
            rAnchor != null -> rAnchor.x
            else -> return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }
        if (!footCenterX.isFinite()) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }
        var maxFootY = Float.NEGATIVE_INFINITY
        if (lHeel != null && lHeel.y.isFinite()) maxFootY = max(maxFootY, lHeel.y)
        if (lFootIndex != null && lFootIndex.y.isFinite()) maxFootY = max(maxFootY, lFootIndex.y)
        if (lAnkle != null && lAnkle.y.isFinite()) maxFootY = max(maxFootY, lAnkle.y)
        if (rHeel != null && rHeel.y.isFinite()) maxFootY = max(maxFootY, rHeel.y)
        if (rFootIndex != null && rFootIndex.y.isFinite()) maxFootY = max(maxFootY, rFootIndex.y)
        if (rAnkle != null && rAnkle.y.isFinite()) maxFootY = max(maxFootY, rAnkle.y)
        if (!maxFootY.isFinite()) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        // Grounded-heel floor-anchored ROI ([SIG-11]): tracks floor line when grounded and spans
        // lifted shoe sole -> grounded floor when airborne so floor-skimming & elevated cables are both captured.
        if (!isAirborne && maxFootY.isFinite()) {
            if (!hasGroundedFloorY) {
                groundedFloorY = maxFootY
                hasGroundedFloorY = true
            } else {
                groundedFloorY += 0.25f * (maxFootY - groundedFloorY)
            }
        }
        val floorAnchorY = if (hasGroundedFloorY) groundedFloorY else maxFootY
        val maxX0 = (effW - 5).coerceAtLeast(0)
        val maxY0 = (effH - 5).coerceAtLeast(0)
        val subX0 = (footCenterX - torsoScale * 0.75f).roundToInt().coerceIn(0, maxX0)
        val subX1 = (footCenterX + torsoScale * 0.75f).roundToInt().coerceIn((subX0 + 4).coerceAtMost(effW - 1), effW - 1)
        val rawSubY0 = if (isAirborne) {
            min(maxFootY, floorAnchorY) - torsoScale * 0.02f
        } else {
            maxFootY + torsoScale * 0.02f
        }
        val rawSubY1 = if (isAirborne) {
            min(
                max(maxFootY + torsoScale * 0.24f, floorAnchorY + torsoScale * 0.14f),
                maxFootY + torsoScale * 0.90f
            )
        } else {
            maxFootY + torsoScale * 0.24f
        }
        val subY0 = rawSubY0.roundToInt().coerceIn(0, maxY0)
        val subY1 = rawSubY1.roundToInt().coerceIn((subY0 + 4).coerceAtMost(effH - 1), effH - 1)

        sampleRotatedLumaPatch(
            nv21 = nv21,
            imgW = imgW,
            imgH = imgH,
            rotationDegrees = rotationDegrees,
            effW = effW,
            effH = effH,
            boxX0 = subX0,
            boxY0 = subY0,
            boxX1 = subX1,
            boxY1 = subY1,
            outW = ROI_W,
            outH = ROI_H,
            outBuf = subFootBuf,
            isMirrored = isMirrored
        )

        // Overhead crown arc zone above nose/head (safe edge-clamped!)
        val nose = poseFrame.landmarks[BodyLandmark.NOSE]
        val headX = nose?.x ?: footCenterX
        val headY = nose?.y ?: (shY - torsoScale * 0.35f)
        val arcX0 = (headX - torsoScale * 0.70f).roundToInt().coerceIn(0, maxX0)
        val arcX1 = (headX + torsoScale * 0.70f).roundToInt().coerceIn((arcX0 + 4).coerceAtMost(effW - 1), effW - 1)
        val arcY0 = (headY - torsoScale * 0.65f).roundToInt().coerceIn(0, maxY0)
        val arcY1 = (headY - torsoScale * 0.18f).roundToInt().coerceIn((arcY0 + 4).coerceAtMost(effH - 1), effH - 1)

        sampleRotatedLumaPatch(
            nv21 = nv21,
            imgW = imgW,
            imgH = imgH,
            rotationDegrees = rotationDegrees,
            effW = effW,
            effH = effH,
            boxX0 = arcX0,
            boxY0 = arcY0,
            boxX1 = arcX1,
            boxY1 = arcY1,
            outW = ARC_W,
            outH = ARC_H,
            outBuf = arcBuf,
            isMirrored = isMirrored
        )

        val arcStreak = computeDirectionalCableStreak(arcBuf, prevArcLuma, ARC_W, ARC_H, hasPrev)
        System.arraycopy(arcBuf, 0, prevArcLuma, 0, ARC_SIZE)

        return processSubToeLumaRoi(
            lumaRoi = subFootBuf,
            timestampMs = poseFrame.timestampMs,
            isAirborne = isAirborne,
            arcStreakRaw = arcStreak,
            heelVerticalLiftNorm = heelVerticalLiftNorm
        )
    }

    /**
     * Direct entry point for unit tests & pre-cropped grayscale `ROI_W x ROI_H` sub-heel buffers.
     */
    fun processSubToeLumaRoi(
        lumaRoi: ByteArray,
        timestampMs: Long,
        isAirborne: Boolean,
        arcStreakRaw: Float = 0f,
        heelVerticalLiftNorm: Float = Float.NaN
    ): OpticalRopeSignal {
        if (lumaRoi.size < ROI_SIZE) return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)

        if (isAirborne && !wasAirborne) {
            currentFlightPasses = 0
        }

        if (!isAirborne && staticCalibStartMs == Long.MIN_VALUE) {
            staticCalibStartMs = timestampMs
        }

        for (i in 0 until ROI_SIZE) {
            subFootCurrDirect.put(i, lumaRoi[i])
        }

        if (!hasPrev) {
            for (i in 0 until ROI_SIZE) {
                subFootPrevDirect.put(i, lumaRoi[i])
                subFootPrev2Direct.put(i, lumaRoi[i])
            }
            if (!isAirborne) {
                JumpvexNativeBridge.evalOpticalRoiRadon3FrameDirect(
                    currDirect = subFootCurrDirect,
                    prevDirect = subFootPrevDirect,
                    prev2Direct = subFootPrev2Direct,
                    bgMaskDirect = subFootBgMaskDirect,
                    stateDirect = subFootStateDirect,
                    width = ROI_W,
                    height = ROI_H,
                    learnStaticMask = true,
                    use3Frame = false,
                    dtMs = 33.333f
                )
            }
            hasPrev = true
            hasPrev2 = false
            prevFrameWasTransient = false
            lastTimestampMs = timestampMs
            wasAirborne = isAirborne
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        val dtMs = if (lastTimestampMs != Long.MIN_VALUE && timestampMs > lastTimestampMs) {
            (timestampMs - lastTimestampMs).toFloat().coerceIn(5f, 200f)
        } else {
            33.333f
        }
        lastTimestampMs = timestampMs

        val learnStaticMask = !isAirborne &&
            staticCalibStartMs != Long.MIN_VALUE &&
            (timestampMs - staticCalibStartMs) in 0L..STATIC_MASK_CALIB_WINDOW_MS

        val evalOk = JumpvexNativeBridge.evalOpticalRoiRadon3FrameDirect(
            currDirect = subFootCurrDirect,
            prevDirect = subFootPrevDirect,
            prev2Direct = subFootPrev2Direct,
            bgMaskDirect = subFootBgMaskDirect,
            stateDirect = subFootStateDirect,
            width = ROI_W,
            height = ROI_H,
            learnStaticMask = learnStaticMask,
            use3Frame = hasPrev2,
            dtMs = dtMs
        )

        val streakScore = if (evalOk) {
            subFootStateDirect.getFloat(JumpvexNativeBridge.OPTICAL_OUT_STREAK_OFFSET)
        } else {
            0f
        }
        val meanLuma = if (evalOk) {
            subFootStateDirect.getFloat(JumpvexNativeBridge.OPTICAL_OUT_MEAN_LUMA_OFFSET)
        } else {
            0f
        }
        val edgeContrast = if (evalOk) {
            subFootStateDirect.getFloat(JumpvexNativeBridge.OPTICAL_OUT_EDGE_CONTRAST_OFFSET)
        } else {
            0f
        }
        val flickerSuppressed = evalOk &&
            subFootStateDirect.getFloat(JumpvexNativeBridge.OPTICAL_OUT_FLICKER_SUPPRESSED_OFFSET) > 0.5f
        val isUncertain = !evalOk ||
            !meanLuma.isFinite() ||
            !edgeContrast.isFinite() ||
            meanLuma < MIN_VALID_LUMA ||
            meanLuma > MAX_VALID_LUMA ||
            edgeContrast < MIN_VALID_EDGE_CONTRAST

        val currWasTransient = !isUncertain && !flickerSuppressed && streakScore >= MIN_WHIP_STREAK_ENERGY
        if (!prevFrameWasTransient) {
            for (i in 0 until ROI_SIZE) {
                subFootPrev2Direct.put(i, subFootPrevDirect.get(i))
            }
            hasPrev2 = true
        }
        for (i in 0 until ROI_SIZE) {
            subFootPrevDirect.put(i, lumaRoi[i])
        }
        prevFrameWasTransient = currWasTransient

        val threshold = (baselineEnergyEma * 2.25f).coerceAtLeast(MIN_WHIP_STREAK_ENERGY)
        val arcThreshold = (baselineArcEma * 2.35f).coerceAtLeast(12.5f)
        val subPass = streakScore >= threshold
        if (arcStreakRaw >= arcThreshold) {
            lastOverheadPeakMs = timestampMs
        }
        val overheadLagMs = if (lastOverheadPeakMs != Long.MIN_VALUE) timestampMs - lastOverheadPeakMs else -1L
        val overheadPhaseLocked = overheadLagMs in OVERHEAD_TO_SUBFOOT_MIN_MS..OVERHEAD_TO_SUBFOOT_MAX_MS
        val arcAssist = (arcStreakRaw >= arcThreshold || overheadPhaseLocked) && streakScore >= threshold * 0.72f
        val heelPhaseOk = !heelVerticalLiftNorm.isFinite() || heelVerticalLiftNorm >= MIN_HEEL_PHASE_LIFT_NORM

        val passDetected = !isUncertain &&
            isAirborne &&
            !flickerSuppressed &&
            heelPhaseOk &&
            (subPass || arcAssist) &&
            (timestampMs - lastPassMs) >= REFRACTORY_MS

        if (passDetected) {
            lastPassMs = timestampMs
            verifiedPassCount++
            currentFlightPasses++
        } else if (!flickerSuppressed && !isUncertain) {
            baselineEnergyEma += 0.05f * (streakScore.coerceAtLeast(1f) - baselineEnergyEma)
            if (arcStreakRaw > 0f) {
                baselineArcEma += 0.05f * (arcStreakRaw.coerceAtLeast(1f) - baselineArcEma)
            }
        }

        if (!isAirborne && wasAirborne) {
            lastCompletedFlightPasses = currentFlightPasses
        }
        val reportedFlightPasses = if (isAirborne) currentFlightPasses else lastCompletedFlightPasses
        wasAirborne = isAirborne

        return OpticalRopeSignal(
            horizontalMotionEnergy = if (isUncertain) 0f else streakScore,
            overheadArcEnergy = arcStreakRaw,
            ropePassConfirmed = passDetected,
            verifiedPassCount = verifiedPassCount,
            passesInCurrentFlight = reportedFlightPasses,
            flickerSuppressed = flickerSuppressed,
            roiMeanLuma = meanLuma,
            roiEdgeContrast = edgeContrast,
            isOpticalUncertain = isUncertain
        )
    }

    private fun computeDirectionalCableStreak(
        currBuf: ByteArray,
        prevBuf: ByteArray,
        w: Int,
        h: Int,
        validPrev: Boolean
    ): Float {
        if (!validPrev) return 0f
        var peakRowEnergy = 0f
        var secondRowEnergy = 0f
        var meanEnergy = 0f

        for (row in 0 until h) {
            val rowOffset = row * w
            var rowDiffSum = 0
            for (col in 0 until w) {
                val curr = currBuf[rowOffset + col].toInt() and 0xFF
                val prev = prevBuf[rowOffset + col].toInt() and 0xFF
                rowDiffSum += abs(curr - prev)
            }
            val rowAvg = rowDiffSum.toFloat() / w.toFloat()
            meanEnergy += rowAvg
            if (rowAvg > peakRowEnergy) {
                secondRowEnergy = peakRowEnergy
                peakRowEnergy = rowAvg
            } else if (rowAvg > secondRowEnergy) {
                secondRowEnergy = rowAvg
            }
        }
        meanEnergy /= h.toFloat()
        val top2 = 0.65f * peakRowEnergy + 0.35f * secondRowEnergy
        return max(0f, top2 - meanEnergy * 0.38f)
    }

    private fun sampleRotatedLumaPatch(
        nv21: ByteArray,
        imgW: Int,
        imgH: Int,
        rotationDegrees: Int,
        effW: Int,
        effH: Int,
        boxX0: Int,
        boxY0: Int,
        boxX1: Int,
        boxY1: Int,
        outW: Int,
        outH: Int,
        outBuf: ByteArray,
        isMirrored: Boolean = false
    ) {
        val spanX = max(1, boxX1 - boxX0)
        val spanY = max(1, boxY1 - boxY0)
        val rot = ((rotationDegrees % 360) + 360) % 360

        for (ry in 0 until outH) {
            val ey = (boxY0 + (ry * spanY) / outH).coerceIn(0, effH - 1)
            val rowOff = ry * outW
            for (rx in 0 until outW) {
                val rawEx = (boxX0 + (rx * spanX) / outW).coerceIn(0, effW - 1)
                val ex = if (isMirrored) (effW - 1 - rawEx) else rawEx
                val sx: Int
                val sy: Int
                when (rot) {
                    90 -> {
                        sx = ey.coerceIn(0, imgW - 1)
                        sy = (imgH - 1 - ex).coerceIn(0, imgH - 1)
                    }
                    180 -> {
                        sx = (imgW - 1 - ex).coerceIn(0, imgW - 1)
                        sy = (imgH - 1 - ey).coerceIn(0, imgH - 1)
                    }
                    270 -> {
                        sx = (imgW - 1 - ey).coerceIn(0, imgW - 1)
                        sy = ex.coerceIn(0, imgH - 1)
                    }
                    else -> {
                        sx = ex.coerceIn(0, imgW - 1)
                        sy = ey.coerceIn(0, imgH - 1)
                    }
                }
                outBuf[rowOff + rx] = nv21[sy * imgW + sx]
            }
        }
    }

    private val legRoiCurr = ByteArray(32 * 24)
    private val legRoiPrev = ByteArray(32 * 24)
    private val bgRoiCurr = ByteArray(16 * 12)
    private val bgRoiPrev = ByteArray(16 * 12)
    private var hasLegPrev = false

    /**
     * AI Engine v18 — Computes ego-motion-subtracted 1D knee-to-ankle vertical luma energy (`[0..6]`).
     * Preserves periodic lower-body step oscillation at 6+ steps/sec even when 30 FPS shutter blur
     * smears discrete ankles or causes L<->R ankle swaps.
     */
    fun computeKneeAnkleOpticalEnergy(
        nv21: ByteArray,
        imgW: Int,
        imgH: Int,
        rotationDegrees: Int,
        effW: Int,
        effH: Int,
        poseFrame: PoseFrame
    ): Float {
        if (imgW <= 8 || imgH <= 8 || nv21.size < imgW * imgH) return 0f
        val lKnee = poseFrame.landmarks[BodyLandmark.LEFT_KNEE]
        val rKnee = poseFrame.landmarks[BodyLandmark.RIGHT_KNEE]
        val lAnk = poseFrame.landmarks[BodyLandmark.LEFT_ANKLE]
        val rAnk = poseFrame.landmarks[BodyLandmark.RIGHT_ANKLE]
        val lKneeY = lKnee?.y
        val rKneeY = rKnee?.y
        val lAnkY = lAnk?.y
        val rAnkY = rAnk?.y
        val topY = when {
            lKneeY != null && rKneeY != null -> min(lKneeY, rKneeY)
            lKneeY != null -> lKneeY
            rKneeY != null -> rKneeY
            else -> return 0f
        }.roundToInt().coerceIn(0, effH - 2)
        val botY = when {
            lAnkY != null && rAnkY != null -> max(lAnkY, rAnkY)
            lAnkY != null -> lAnkY
            rAnkY != null -> rAnkY
            else -> return 0f
        }.roundToInt().coerceIn(topY + 2, effH - 1)
        val minX = minOf(lKnee?.x ?: effW * 0.4f, rKnee?.x ?: effW * 0.6f, lAnk?.x ?: effW * 0.4f, rAnk?.x ?: effW * 0.6f)
        val maxX = maxOf(lKnee?.x ?: effW * 0.4f, rKnee?.x ?: effW * 0.6f, lAnk?.x ?: effW * 0.4f, rAnk?.x ?: effW * 0.6f)
        val padX = max(12f, (maxX - minX) * 0.25f)
        val x0 = (minX - padX).roundToInt().coerceIn(0, effW - 2)
        val x1 = (maxX + padX).roundToInt().coerceIn(x0 + 2, effW - 1)

        sampleRotatedLumaPatch(nv21, imgW, imgH, rotationDegrees, effW, effH, x0, topY, x1, botY, 32, 24, legRoiCurr)
        // Upper-corner background patch for handheld ego-motion subtraction
        sampleRotatedLumaPatch(nv21, imgW, imgH, rotationDegrees, effW, effH, 4, 4, (effW * 0.18f).roundToInt().coerceAtLeast(16), (effH * 0.12f).roundToInt().coerceAtLeast(16), 16, 12, bgRoiCurr)

        var legEnergy = 0f
        var bgEnergy = 0f
        if (hasLegPrev) {
            var legSum = 0
            for (i in legRoiCurr.indices) {
                legSum += abs((legRoiCurr[i].toInt() and 0xFF) - (legRoiPrev[i].toInt() and 0xFF))
            }
            legEnergy = legSum.toFloat() / legRoiCurr.size.toFloat()

            var bgSum = 0
            for (i in bgRoiCurr.indices) {
                bgSum += abs((bgRoiCurr[i].toInt() and 0xFF) - (bgRoiPrev[i].toInt() and 0xFF))
            }
            bgEnergy = bgSum.toFloat() / bgRoiCurr.size.toFloat()
        }
        System.arraycopy(legRoiCurr, 0, legRoiPrev, 0, legRoiCurr.size)
        System.arraycopy(bgRoiCurr, 0, bgRoiPrev, 0, bgRoiCurr.size)
        hasLegPrev = true

        return (max(0f, legEnergy - bgEnergy * 1.15f) / 10f).coerceIn(0f, 6f)
    }

    /**
     * Zero-Copy CameraX Y-plane (`ImageProxy.planes[0]`) entry point for Live Camera (`< 0.3 ms/frame`).
     * Reads only the heel-anchored `80x24` and overhead `64x20` luma patches directly from the plane
     * `ByteBuffer` without allocating an NV21 array or RGB Bitmap.
     */
    fun processLumaPlane(
        yBuffer: ByteBuffer,
        rowStride: Int,
        pixelStride: Int,
        imgW: Int,
        imgH: Int,
        rotationDegrees: Int,
        effW: Int,
        effH: Int,
        poseFrame: PoseFrame,
        isAirborne: Boolean,
        heelVerticalLiftNorm: Float = Float.NaN,
        isMirrored: Boolean = false
    ): OpticalRopeSignal {
        if (imgW <= 8 || imgH <= 8 || effW <= 8 || effH <= 8 || rowStride <= 0 || pixelStride <= 0) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }
        val lHeel = poseFrame.landmarks[BodyLandmark.LEFT_HEEL]
        val lFootIndex = poseFrame.landmarks[BodyLandmark.LEFT_FOOT_INDEX]
        val lAnkle = poseFrame.landmarks[BodyLandmark.LEFT_ANKLE]
        val rHeel = poseFrame.landmarks[BodyLandmark.RIGHT_HEEL]
        val rFootIndex = poseFrame.landmarks[BodyLandmark.RIGHT_FOOT_INDEX]
        val rAnkle = poseFrame.landmarks[BodyLandmark.RIGHT_ANKLE]
        val lAnchor = lHeel ?: lFootIndex ?: lAnkle
        val rAnchor = rHeel ?: rFootIndex ?: rAnkle
        if (lAnchor == null && rAnchor == null) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        val lSh = poseFrame.landmarks[BodyLandmark.LEFT_SHOULDER]
        val rSh = poseFrame.landmarks[BodyLandmark.RIGHT_SHOULDER]
        val lHip = poseFrame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = poseFrame.landmarks[BodyLandmark.RIGHT_HIP]
        val shY = when {
            lSh != null && rSh != null -> 0.5f * (lSh.y + rSh.y)
            lSh != null -> lSh.y
            rSh != null -> rSh.y
            else -> effH * 0.3f
        }
        val hipY = when {
            lHip != null && rHip != null -> 0.5f * (lHip.y + rHip.y)
            lHip != null -> lHip.y
            rHip != null -> rHip.y
            else -> shY + effH * 0.22f
        }
        val torsoScale = max(abs(hipY - shY), effH * 0.08f)
        val footCenterX = when {
            lAnchor != null && rAnchor != null -> 0.5f * (lAnchor.x + rAnchor.x)
            lAnchor != null -> lAnchor.x
            rAnchor != null -> rAnchor.x
            else -> return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }
        if (!footCenterX.isFinite()) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }
        var maxFootY = Float.NEGATIVE_INFINITY
        if (lHeel != null && lHeel.y.isFinite()) maxFootY = max(maxFootY, lHeel.y)
        if (lFootIndex != null && lFootIndex.y.isFinite()) maxFootY = max(maxFootY, lFootIndex.y)
        if (lAnkle != null && lAnkle.y.isFinite()) maxFootY = max(maxFootY, lAnkle.y)
        if (rHeel != null && rHeel.y.isFinite()) maxFootY = max(maxFootY, rHeel.y)
        if (rFootIndex != null && rFootIndex.y.isFinite()) maxFootY = max(maxFootY, rFootIndex.y)
        if (rAnkle != null && rAnkle.y.isFinite()) maxFootY = max(maxFootY, rAnkle.y)
        if (!maxFootY.isFinite()) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        if (!isAirborne && maxFootY.isFinite()) {
            if (!hasGroundedFloorY) {
                groundedFloorY = maxFootY
                hasGroundedFloorY = true
            } else {
                groundedFloorY += 0.25f * (maxFootY - groundedFloorY)
            }
        }
        val floorAnchorY = if (hasGroundedFloorY) groundedFloorY else maxFootY
        val maxX0 = (effW - 5).coerceAtLeast(0)
        val maxY0 = (effH - 5).coerceAtLeast(0)
        val subX0 = (footCenterX - torsoScale * 0.75f).roundToInt().coerceIn(0, maxX0)
        val subX1 = (footCenterX + torsoScale * 0.75f).roundToInt().coerceIn((subX0 + 4).coerceAtMost(effW - 1), effW - 1)
        val rawSubY0 = if (isAirborne) {
            min(maxFootY, floorAnchorY) - torsoScale * 0.02f
        } else {
            maxFootY + torsoScale * 0.02f
        }
        val rawSubY1 = if (isAirborne) {
            min(
                max(maxFootY + torsoScale * 0.24f, floorAnchorY + torsoScale * 0.14f),
                maxFootY + torsoScale * 0.90f
            )
        } else {
            maxFootY + torsoScale * 0.24f
        }
        val subY0 = rawSubY0.roundToInt().coerceIn(0, maxY0)
        val subY1 = rawSubY1.roundToInt().coerceIn((subY0 + 4).coerceAtMost(effH - 1), effH - 1)

        sampleRotatedLumaPlanePatch(
            yBuffer, rowStride, pixelStride, imgW, imgH, rotationDegrees, effW, effH,
            subX0, subY0, subX1, subY1, ROI_W, ROI_H, subFootBuf, isMirrored
        )

        val nose = poseFrame.landmarks[BodyLandmark.NOSE]
        val headX = nose?.x ?: footCenterX
        val headY = nose?.y ?: (shY - torsoScale * 0.35f)
        val arcX0 = (headX - torsoScale * 0.70f).roundToInt().coerceIn(0, maxX0)
        val arcX1 = (headX + torsoScale * 0.70f).roundToInt().coerceIn((arcX0 + 4).coerceAtMost(effW - 1), effW - 1)
        val arcY0 = (headY - torsoScale * 0.65f).roundToInt().coerceIn(0, maxY0)
        val arcY1 = (headY - torsoScale * 0.18f).roundToInt().coerceIn((arcY0 + 4).coerceAtMost(effH - 1), effH - 1)

        sampleRotatedLumaPlanePatch(
            yBuffer, rowStride, pixelStride, imgW, imgH, rotationDegrees, effW, effH,
            arcX0, arcY0, arcX1, arcY1, ARC_W, ARC_H, arcBuf, isMirrored
        )

        val arcStreak = computeDirectionalCableStreak(arcBuf, prevArcLuma, ARC_W, ARC_H, hasPrev)
        System.arraycopy(arcBuf, 0, prevArcLuma, 0, ARC_SIZE)

        return processSubToeLumaRoi(
            lumaRoi = subFootBuf,
            timestampMs = poseFrame.timestampMs,
            isAirborne = isAirborne,
            arcStreakRaw = arcStreak,
            heelVerticalLiftNorm = heelVerticalLiftNorm
        )
    }

    private fun sampleRotatedLumaPlanePatch(
        yBuffer: ByteBuffer,
        rowStride: Int,
        pixelStride: Int,
        imgW: Int,
        imgH: Int,
        rotationDegrees: Int,
        effW: Int,
        effH: Int,
        boxX0: Int,
        boxY0: Int,
        boxX1: Int,
        boxY1: Int,
        outW: Int,
        outH: Int,
        outBuf: ByteArray,
        isMirrored: Boolean = false
    ) {
        val spanX = max(1, boxX1 - boxX0)
        val spanY = max(1, boxY1 - boxY0)
        val rot = ((rotationDegrees % 360) + 360) % 360
        val limit = yBuffer.limit()

        for (ry in 0 until outH) {
            val ey = (boxY0 + (ry * spanY) / outH).coerceIn(0, effH - 1)
            val rowOff = ry * outW
            for (rx in 0 until outW) {
                val rawEx = (boxX0 + (rx * spanX) / outW).coerceIn(0, effW - 1)
                val ex = if (isMirrored) (effW - 1 - rawEx) else rawEx
                val sx: Int
                val sy: Int
                when (rot) {
                    90 -> {
                        sx = ey.coerceIn(0, imgW - 1)
                        sy = (imgH - 1 - ex).coerceIn(0, imgH - 1)
                    }
                    180 -> {
                        sx = (imgW - 1 - ex).coerceIn(0, imgW - 1)
                        sy = (imgH - 1 - ey).coerceIn(0, imgH - 1)
                    }
                    270 -> {
                        sx = (imgW - 1 - ey).coerceIn(0, imgW - 1)
                        sy = ex.coerceIn(0, imgH - 1)
                    }
                    else -> {
                        sx = ex.coerceIn(0, imgW - 1)
                        sy = ey.coerceIn(0, imgH - 1)
                    }
                }
                val idx = sy * rowStride + sx * pixelStride
                outBuf[rowOff + rx] = if (idx in 0 until limit) yBuffer.get(idx) else 0
            }
        }
    }
}
