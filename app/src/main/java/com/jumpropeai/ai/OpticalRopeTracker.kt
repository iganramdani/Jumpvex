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
        /** Legacy sub-foot optical energy scale divisor (`clip(opt_subfoot / 10.0, 0.0, 6.0)`); JVF8 ch[19] now carries ankleStanceWidthNorm. */
        const val CH19_PYTHON_SCALE_DIVISOR = 10.0f

        fun normalizedCh19Energy(signal: OpticalRopeSignal): Float {
            if (signal.isOpticalUncertain || !signal.horizontalMotionEnergy.isFinite()) return 0f
            return (signal.horizontalMotionEnergy / CH19_PYTHON_SCALE_DIVISOR).coerceIn(0f, 6f)
        }
    }

    private val subFootBuf = ByteArray(ROI_SIZE)
    private var subFootCurrDirect: ByteBuffer =
        ByteBuffer.allocateDirect(ROI_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    private var subFootPrevDirect: ByteBuffer =
        ByteBuffer.allocateDirect(ROI_SIZE).order(ByteOrder.LITTLE_ENDIAN)
    private var subFootPrev2Direct: ByteBuffer =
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

    @Synchronized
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
        prevArcLuma.fill(0)
    }

    /** Clears only the previous ROI luma snapshot on IDLE -> ACTIVE wake so stale luma is never diffed. */
    @Synchronized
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
    @Synchronized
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
        if (imgW <= 8 || imgH <= 8 || effW <= 8 || effH <= 8) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }
        val yPlaneLen = imgW.toLong() * imgH.toLong()
        if (nv21.size.toLong() < yPlaneLen) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        fun validFoot(lm: BodyLandmark) = poseFrame.landmarks[lm]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.x.isFinite() && it.y.isFinite()
        }
        val lHeel = validFoot(BodyLandmark.LEFT_HEEL)
        val lFootIndex = validFoot(BodyLandmark.LEFT_FOOT_INDEX)
        val lAnkle = validFoot(BodyLandmark.LEFT_ANKLE)
        val rHeel = validFoot(BodyLandmark.RIGHT_HEEL)
        val rFootIndex = validFoot(BodyLandmark.RIGHT_FOOT_INDEX)
        val rAnkle = validFoot(BodyLandmark.RIGHT_ANKLE)
        val lAnchor = lHeel ?: lFootIndex ?: lAnkle
        val rAnchor = rHeel ?: rFootIndex ?: rAnkle
        if (lAnchor == null && rAnchor == null) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        val lSh = poseFrame.landmarks[BodyLandmark.LEFT_SHOULDER]
        val rSh = poseFrame.landmarks[BodyLandmark.RIGHT_SHOULDER]
        val lHip = poseFrame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = poseFrame.landmarks[BodyLandmark.RIGHT_HIP]
        val lShOk = lSh != null && lSh.confidence.isFinite() && lSh.confidence >= 0.35f && lSh.y.isFinite()
        val rShOk = rSh != null && rSh.confidence.isFinite() && rSh.confidence >= 0.35f && rSh.y.isFinite()
        val shY = when {
            lShOk && rShOk -> 0.5f * (lSh!!.y + rSh!!.y)
            lShOk -> lSh!!.y
            rShOk -> rSh!!.y
            else -> effH * 0.3f
        }
        val lHipOk = lHip != null && lHip.confidence.isFinite() && lHip.confidence >= 0.35f && lHip.y.isFinite()
        val rHipOk = rHip != null && rHip.confidence.isFinite() && rHip.confidence >= 0.35f && rHip.y.isFinite()
        val hipY = when {
            lHipOk && rHipOk -> 0.5f * (lHip!!.y + rHip!!.y)
            lHipOk -> lHip!!.y
            rHipOk -> rHip!!.y
            else -> shY + effH * 0.22f
        }
        val rawTorsoSpan = abs(hipY - shY)
        val torsoScale = if (rawTorsoSpan.isFinite()) {
            rawTorsoSpan.coerceIn(effH * 0.08f, effH.toFloat())
        } else {
            effH * 0.22f
        }

        val footCenterX = when {
            lAnchor != null && rAnchor != null && lAnchor.x.isFinite() && rAnchor.x.isFinite() ->
                0.5f * (lAnchor.x + rAnchor.x)
            lAnchor != null && lAnchor.x.isFinite() -> lAnchor.x
            rAnchor != null && rAnchor.x.isFinite() -> rAnchor.x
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
            if (!hasGroundedFloorY || !groundedFloorY.isFinite()) {
                groundedFloorY = maxFootY
                hasGroundedFloorY = true
            } else {
                groundedFloorY += 0.25f * (maxFootY - groundedFloorY)
            }
        }
        val floorAnchorY = if (hasGroundedFloorY && groundedFloorY.isFinite()) groundedFloorY else maxFootY
        val maxX0 = (effW - 5).coerceAtLeast(0)
        val maxY0 = (effH - 5).coerceAtLeast(0)
        val subX0 = (footCenterX - torsoScale * 0.75f).coerceIn(0f, maxX0.toFloat()).roundToInt()
        val subX1Min = (subX0 + 4).coerceAtMost(effW - 1)
        val subX1 = (footCenterX + torsoScale * 0.75f).coerceIn(subX1Min.toFloat(), (effW - 1).toFloat()).roundToInt()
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
        val subY0 = if (rawSubY0.isFinite()) rawSubY0.coerceIn(0f, maxY0.toFloat()).roundToInt() else 0
        val subY1Min = (subY0 + 4).coerceAtMost(effH - 1)
        val subY1 = if (rawSubY1.isFinite()) rawSubY1.coerceIn(subY1Min.toFloat(), (effH - 1).toFloat()).roundToInt() else subY1Min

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
        val nose = poseFrame.landmarks[BodyLandmark.NOSE]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f
        }
        val headX = if (nose != null && nose.x.isFinite()) nose.x else footCenterX
        val headY = if (nose != null && nose.y.isFinite()) nose.y else (shY - torsoScale * 0.35f)
        val arcX0 = (headX - torsoScale * 0.70f).coerceIn(0f, maxX0.toFloat()).roundToInt()
        val arcX1Min = (arcX0 + 4).coerceAtMost(effW - 1)
        val arcX1 = (headX + torsoScale * 0.70f).coerceIn(arcX1Min.toFloat(), (effW - 1).toFloat()).roundToInt()
        val arcY0 = (headY - torsoScale * 0.65f).coerceIn(0f, maxY0.toFloat()).roundToInt()
        val arcY1Min = (arcY0 + 4).coerceAtMost(effH - 1)
        val arcY1 = (headY - torsoScale * 0.18f).coerceIn(arcY1Min.toFloat(), (effH - 1).toFloat()).roundToInt()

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
    @Synchronized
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

        subFootCurrDirect.clear()
        subFootCurrDirect.put(lumaRoi, 0, ROI_SIZE)
        subFootCurrDirect.rewind()

        if (!hasPrev) {
            subFootPrevDirect.clear()
            subFootPrevDirect.put(lumaRoi, 0, ROI_SIZE)
            subFootPrevDirect.rewind()
            subFootPrev2Direct.clear()
            subFootPrev2Direct.put(lumaRoi, 0, ROI_SIZE)
            subFootPrev2Direct.rewind()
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

        if (lastTimestampMs != Long.MIN_VALUE && timestampMs < lastTimestampMs) {
            lastPassMs = Long.MIN_VALUE
            lastOverheadPeakMs = Long.MIN_VALUE
            staticCalibStartMs = timestampMs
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
            !streakScore.isFinite() ||
            !meanLuma.isFinite() ||
            !edgeContrast.isFinite() ||
            meanLuma < MIN_VALID_LUMA ||
            meanLuma > MAX_VALID_LUMA ||
            edgeContrast < MIN_VALID_EDGE_CONTRAST

        val currWasTransient = !isUncertain && !flickerSuppressed && streakScore >= MIN_WHIP_STREAK_ENERGY
        if (!prevFrameWasTransient) {
            val recycled = subFootPrev2Direct
            subFootPrev2Direct = subFootPrevDirect
            subFootPrevDirect = subFootCurrDirect
            subFootCurrDirect = recycled
            hasPrev2 = true
        } else {
            val recycled = subFootPrevDirect
            subFootPrevDirect = subFootCurrDirect
            subFootCurrDirect = recycled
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
            (lastPassMs == Long.MIN_VALUE || (timestampMs - lastPassMs) >= REFRACTORY_MS)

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

    /**
     * Zero-Copy CameraX Y-plane (`ImageProxy.planes[0]`) entry point for Live Camera (`< 0.3 ms/frame`).
     * Reads only the heel-anchored `80x24` and overhead `64x20` luma patches directly from the plane
     * `ByteBuffer` without allocating an NV21 array or RGB Bitmap.
     */
    @Synchronized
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
        fun validFootLuma(lm: BodyLandmark) = poseFrame.landmarks[lm]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.x.isFinite() && it.y.isFinite()
        }
        val lHeel = validFootLuma(BodyLandmark.LEFT_HEEL)
        val lFootIndex = validFootLuma(BodyLandmark.LEFT_FOOT_INDEX)
        val lAnkle = validFootLuma(BodyLandmark.LEFT_ANKLE)
        val rHeel = validFootLuma(BodyLandmark.RIGHT_HEEL)
        val rFootIndex = validFootLuma(BodyLandmark.RIGHT_FOOT_INDEX)
        val rAnkle = validFootLuma(BodyLandmark.RIGHT_ANKLE)
        val lAnchor = lHeel ?: lFootIndex ?: lAnkle
        val rAnchor = rHeel ?: rFootIndex ?: rAnkle
        if (lAnchor == null && rAnchor == null) {
            return OpticalRopeSignal(verifiedPassCount = verifiedPassCount)
        }

        val lSh = poseFrame.landmarks[BodyLandmark.LEFT_SHOULDER]
        val rSh = poseFrame.landmarks[BodyLandmark.RIGHT_SHOULDER]
        val lHip = poseFrame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = poseFrame.landmarks[BodyLandmark.RIGHT_HIP]
        val lShOk = lSh != null && lSh.confidence.isFinite() && lSh.confidence >= 0.35f && lSh.y.isFinite()
        val rShOk = rSh != null && rSh.confidence.isFinite() && rSh.confidence >= 0.35f && rSh.y.isFinite()
        val shY = when {
            lShOk && rShOk -> 0.5f * (lSh!!.y + rSh!!.y)
            lShOk -> lSh!!.y
            rShOk -> rSh!!.y
            else -> effH * 0.3f
        }
        val lHipOk = lHip != null && lHip.confidence.isFinite() && lHip.confidence >= 0.35f && lHip.y.isFinite()
        val rHipOk = rHip != null && rHip.confidence.isFinite() && rHip.confidence >= 0.35f && rHip.y.isFinite()
        val hipY = when {
            lHipOk && rHipOk -> 0.5f * (lHip!!.y + rHip!!.y)
            lHipOk -> lHip!!.y
            rHipOk -> rHip!!.y
            else -> shY + effH * 0.22f
        }
        val rawTorsoSpan = abs(hipY - shY)
        val torsoScale = if (rawTorsoSpan.isFinite()) {
            rawTorsoSpan.coerceIn(effH * 0.08f, effH.toFloat())
        } else {
            effH * 0.22f
        }
        val footCenterX = when {
            lAnchor != null && rAnchor != null && lAnchor.x.isFinite() && rAnchor.x.isFinite() ->
                0.5f * (lAnchor.x + rAnchor.x)
            lAnchor != null && lAnchor.x.isFinite() -> lAnchor.x
            rAnchor != null && rAnchor.x.isFinite() -> rAnchor.x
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
            if (!hasGroundedFloorY || !groundedFloorY.isFinite()) {
                groundedFloorY = maxFootY
                hasGroundedFloorY = true
            } else {
                groundedFloorY += 0.25f * (maxFootY - groundedFloorY)
            }
        }
        val floorAnchorY = if (hasGroundedFloorY && groundedFloorY.isFinite()) groundedFloorY else maxFootY
        val maxX0 = (effW - 5).coerceAtLeast(0)
        val maxY0 = (effH - 5).coerceAtLeast(0)
        val subX0 = (footCenterX - torsoScale * 0.75f).coerceIn(0f, maxX0.toFloat()).roundToInt()
        val subX1Min = (subX0 + 4).coerceAtMost(effW - 1)
        val subX1 = (footCenterX + torsoScale * 0.75f).coerceIn(subX1Min.toFloat(), (effW - 1).toFloat()).roundToInt()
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
        val subY0 = if (rawSubY0.isFinite()) rawSubY0.coerceIn(0f, maxY0.toFloat()).roundToInt() else 0
        val subY1Min = (subY0 + 4).coerceAtMost(effH - 1)
        val subY1 = if (rawSubY1.isFinite()) rawSubY1.coerceIn(subY1Min.toFloat(), (effH - 1).toFloat()).roundToInt() else subY1Min

        sampleRotatedLumaPlanePatch(
            yBuffer, rowStride, pixelStride, imgW, imgH, rotationDegrees, effW, effH,
            subX0, subY0, subX1, subY1, ROI_W, ROI_H, subFootBuf, isMirrored
        )

        val nose = poseFrame.landmarks[BodyLandmark.NOSE]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f
        }
        val headX = if (nose != null && nose.x.isFinite()) nose.x else footCenterX
        val headY = if (nose != null && nose.y.isFinite()) nose.y else (shY - torsoScale * 0.35f)
        val arcX0 = (headX - torsoScale * 0.70f).coerceIn(0f, maxX0.toFloat()).roundToInt()
        val arcX1Min = (arcX0 + 4).coerceAtMost(effW - 1)
        val arcX1 = (headX + torsoScale * 0.70f).coerceIn(arcX1Min.toFloat(), (effW - 1).toFloat()).roundToInt()
        val arcY0 = (headY - torsoScale * 0.65f).coerceIn(0f, maxY0.toFloat()).roundToInt()
        val arcY1Min = (arcY0 + 4).coerceAtMost(effH - 1)
        val arcY1 = (headY - torsoScale * 0.18f).coerceIn(arcY1Min.toFloat(), (effH - 1).toFloat()).roundToInt()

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
