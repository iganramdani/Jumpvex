package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.util.Arrays
import java.util.EnumMap
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * [UI-15] Paket 1 - Pro Biomechanical Pose Lock for Video Studio.
 *
 * Pure-code (0 MB APK) post-processing stack:
 * 1. SubjectIdentityGuard: anti-teleport athlete identity guard.
 * 2. rtsZeroPhaseKalmanSmooth: confidence-weighted 2-pass Rauch-Tung-Striebel (RTS) forward-backward
 *    zero-phase Kalman smoother (constant-velocity state [pos, vel], R ~ 1/conf^2).
 * 3. calibrateAndEnforceGlobalBoneLengths: locks median athlete femur/tibia/upper-arm/forearm lengths
 *    across high-confidence frames (conf >= 0.7) and projects only low-confidence or >30% outlier distal joints.
 * 4. enforceGroundPlaneFloorLock: estimates absolute floor Y from the 95th percentile of grounded
 *    foot/heel/ankle Y positions and clamps foot joints against hard-landing floor sinking.
 */
object ProBiomechanicalPoseLock {

    const val DEFAULT_BONE_CALIB_CONF: Float = 0.70f
    const val DEFAULT_BONE_OUTLIER_RATIO: Float = 0.30f
    const val DEFAULT_FLOOR_PERCENTILE: Float = 0.95f

    /**
     * Zero-GC stateful athlete identity & anti-teleport guard shared by Live Camera and Video Studio.
     * Rejects transient background-bystander or passing-vehicle pose glitches (sudden hip center
     * teleport or extreme torso scale jump) for up to `maxHoldFrames` while holding the last clean
     * athlete pose, and smoothly re-locks if the athlete genuinely repositions.
     */
    class SubjectIdentityGuard(
        private val maxHipJumpTorsoRatio: Float = 0.75f,
        private val maxHipJumpFrameRatio: Float = 0.24f,
        private val maxScaleRatio: Float = 1.60f,
        private val maxHoldFrames: Int = 4,
        private val emaAlpha: Float = 0.25f
    ) {
        private var locked: Boolean = false
        private var emaHipX: Float = Float.NaN
        private var emaHipY: Float = Float.NaN
        private var emaTorsoPx: Float = Float.NaN
        private var lastCleanFrame: PoseFrame? = null
        private var consecutiveGlitches: Int = 0

        val lockedHipX: Float get() = emaHipX
        val lockedHipY: Float get() = emaHipY
        val lockedTorsoPx: Float get() = emaTorsoPx

        var framesProcessed: Int = 0
            private set
        var glitchesBlocked: Int = 0
            private set
        var relockCount: Int = 0
            private set

        fun reset() {
            locked = false
            emaHipX = Float.NaN
            emaHipY = Float.NaN
            emaTorsoPx = Float.NaN
            lastCleanFrame = null
            consecutiveGlitches = 0
            framesProcessed = 0
            glitchesBlocked = 0
            relockCount = 0
        }

        fun filter(frame: PoseFrame): PoseFrame {
            framesProcessed++
            if (frame.landmarks.isEmpty()) {
                val prev = lastCleanFrame
                if (locked && prev != null && consecutiveGlitches < maxHoldFrames) {
                    consecutiveGlitches++
                    glitchesBlocked++
                    return prev.copy(
                        timestampMs = frame.timestampMs,
                        inferenceMs = frame.inferenceMs,
                        isIdleSkipped = false
                    )
                }
                return frame
            }
            val lHip = frame.landmarks[BodyLandmark.LEFT_HIP]
            val rHip = frame.landmarks[BodyLandmark.RIGHT_HIP]
            val lSh = frame.landmarks[BodyLandmark.LEFT_SHOULDER]
            val rSh = frame.landmarks[BodyLandmark.RIGHT_SHOULDER]
            if (lHip == null || rHip == null || lSh == null || rSh == null ||
                !lHip.x.isFinite() || !rHip.x.isFinite() || !lHip.y.isFinite() || !rHip.y.isFinite() ||
                !lSh.y.isFinite() || !rSh.y.isFinite() ||
                !lHip.confidence.isFinite() || lHip.confidence < 0.30f ||
                !rHip.confidence.isFinite() || rHip.confidence < 0.30f ||
                !lSh.confidence.isFinite() || lSh.confidence < 0.30f ||
                !rSh.confidence.isFinite() || rSh.confidence < 0.30f
            ) {
                return frame
            }
            val hipX = 0.5f * (lHip.x + rHip.x)
            val hipY = 0.5f * (lHip.y + rHip.y)
            val shY = 0.5f * (lSh.y + rSh.y)
            val torsoPx = max(abs(hipY - shY), PoseFrame.MIN_TORSO_PX)

            if (!locked) {
                emaHipX = hipX
                emaHipY = hipY
                emaTorsoPx = torsoPx
                lastCleanFrame = frame
                consecutiveGlitches = 0
                locked = true
                return frame
            }

            val dist = hypot((hipX - emaHipX).toDouble(), (hipY - emaHipY).toDouble()).toFloat()
            val frameShort = min(frame.imageWidth, frame.imageHeight).coerceAtLeast(1).toFloat()
            val allowedJump = max(emaTorsoPx * maxHipJumpTorsoRatio, frameShort * maxHipJumpFrameRatio)
            val scaleRatio = max(torsoPx / max(emaTorsoPx, 1f), emaTorsoPx / max(torsoPx, 1f))
            val isTeleport = dist > allowedJump || scaleRatio > maxScaleRatio

            if (isTeleport) {
                consecutiveGlitches++
                val prev = lastCleanFrame
                if (consecutiveGlitches <= maxHoldFrames && prev != null) {
                    glitchesBlocked++
                    return prev.copy(
                        timestampMs = frame.timestampMs,
                        inferenceMs = frame.inferenceMs,
                        isIdleSkipped = false
                    )
                }
                // Sustained repositioning (> maxHoldFrames): cleanly re-lock onto new athlete location
                relockCount++
                emaHipX = hipX
                emaHipY = hipY
                emaTorsoPx = torsoPx
                lastCleanFrame = frame
                consecutiveGlitches = 0
                return frame
            }

            consecutiveGlitches = 0
            emaHipX = emaAlpha * hipX + (1f - emaAlpha) * emaHipX
            emaHipY = emaAlpha * hipY + (1f - emaAlpha) * emaHipY
            emaTorsoPx = emaAlpha * torsoPx + (1f - emaAlpha) * emaTorsoPx
            lastCleanFrame = frame
            return frame
        }
    }

    private data class BoneSegment(
        val proximal: BodyLandmark,
        val distal: BodyLandmark
    )

    // Ordered strictly proximal-to-distal so parent joints stabilize before child joints.
    private val BONE_SEGMENTS: Array<BoneSegment> = arrayOf(
        BoneSegment(BodyLandmark.LEFT_HIP, BodyLandmark.LEFT_KNEE),
        BoneSegment(BodyLandmark.RIGHT_HIP, BodyLandmark.RIGHT_KNEE),
        BoneSegment(BodyLandmark.LEFT_KNEE, BodyLandmark.LEFT_ANKLE),
        BoneSegment(BodyLandmark.RIGHT_KNEE, BodyLandmark.RIGHT_ANKLE),
        BoneSegment(BodyLandmark.LEFT_SHOULDER, BodyLandmark.LEFT_ELBOW),
        BoneSegment(BodyLandmark.RIGHT_SHOULDER, BodyLandmark.RIGHT_ELBOW),
        BoneSegment(BodyLandmark.LEFT_ELBOW, BodyLandmark.LEFT_WRIST),
        BoneSegment(BodyLandmark.RIGHT_ELBOW, BodyLandmark.RIGHT_WRIST)
    )

    private val FLOOR_LANDMARKS: Array<BodyLandmark> = arrayOf(
        BodyLandmark.LEFT_ANKLE,
        BodyLandmark.RIGHT_ANKLE,
        BodyLandmark.LEFT_HEEL,
        BodyLandmark.RIGHT_HEEL,
        BodyLandmark.LEFT_FOOT_INDEX,
        BodyLandmark.RIGHT_FOOT_INDEX
    )

    private val ALL_LANDMARKS: Array<BodyLandmark> = BodyLandmark.values()

    /**
     * Confidence-weighted Rauch-Tung-Striebel (RTS) 2-pass forward-backward zero-phase Kalman smoother.
     *
     * State vector per coordinate axis: [position, velocity].
     * Measurement variance R = rBase / (conf^2) so high-confidence frames retain ~100% raw coordinates
     * with zero phase lag, while short occlusion gaps (2-5 frames) are smoothly interpolated.
     */
    fun rtsZeroPhaseKalmanSmooth(
        frames: List<PoseFrame>,
        minMeasurementConf: Float = 0.25f,
        rBasePxSq: Float = 0.35f,
        processNoiseAccelSq: Float = 18000f,
        maxOcclusionGapFrames: Int = 5
    ): List<PoseFrame> {
        val n = frames.size
        if (n < 2) return frames

        val outMaps = Array<EnumMap<BodyLandmark, LandmarkPoint>>(n) { idx ->
            val m = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            m.putAll(frames[idx].landmarks)
            m
        }

        // Pre-allocate all RTS forward/backward arrays once outside the landmark loop (Zero-GC inner loops).
        val dtArr = FloatArray(n)
        for (k in 1 until n) {
            val rawDt = (frames[k].timestampMs - frames[k - 1].timestampMs).toFloat() / 1000f
            dtArr[k] = if (rawDt.isFinite() && rawDt > 1e-4f) rawDt.coerceIn(0.004f, 0.25f) else (1f / 30f)
        }

        val measX = FloatArray(n)
        val measY = FloatArray(n)
        val measConf = FloatArray(n)
        val hasMeas = BooleanArray(n)
        val inInterpMask = BooleanArray(n)

        val xsX = FloatArray(n)
        val xsY = FloatArray(n)

        val safeRBase = if (rBasePxSq.isFinite() && rBasePxSq > 1e-6f) rBasePxSq else 0.35f
        val safeQ = if (processNoiseAccelSq.isFinite() && processNoiseAccelSq > 1e-3f) processNoiseAccelSq else 18000f
        val safeMaxGap = maxOcclusionGapFrames.coerceIn(0, 15)

        for (lmIdx in ALL_LANDMARKS.indices) {
            val lm = ALL_LANDMARKS[lmIdx]
            var firstValid = -1
            var lastValid = -1
            var validCount = 0

            for (k in 0 until n) {
                val pt = frames[k].landmarks[lm]
                if (pt != null && pt.x.isFinite() && pt.y.isFinite() &&
                    pt.confidence.isFinite() && pt.confidence >= minMeasurementConf
                ) {
                    measX[k] = pt.x
                    measY[k] = pt.y
                    measConf[k] = pt.confidence.coerceIn(minMeasurementConf, 1.0f)
                    hasMeas[k] = true
                    if (firstValid < 0) firstValid = k
                    lastValid = k
                    validCount++
                } else {
                    measX[k] = 0f
                    measY[k] = 0f
                    measConf[k] = 0f
                    hasMeas[k] = false
                }
                inInterpMask[k] = false
            }

            if (validCount < 2 || firstValid < 0 || lastValid <= firstValid) continue

            // Mark frames that should receive smoothed output: valid measurements plus bounded interior gaps.
            var k = firstValid
            while (k <= lastValid) {
                if (hasMeas[k]) {
                    inInterpMask[k] = true
                    k++
                } else {
                    val gapStart = k
                    while (k <= lastValid && !hasMeas[k]) k++
                    val gapLen = k - gapStart
                    if (gapLen <= safeMaxGap) {
                        for (g in gapStart until k) {
                            inInterpMask[g] = true
                        }
                    }
                }
            }

            // Run RTS smoother independently on X and Y channels over [firstValid..lastValid] via Rust core.
            JumpvexNativeBridge.rtsZeroPhaseKalman1D(
                meas = measX,
                conf = measConf,
                hasMeas = hasMeas,
                dtArr = dtArr,
                startIdx = firstValid,
                endIdx = lastValid,
                rBase = safeRBase,
                qAccel = safeQ,
                outPos = xsX
            )
            JumpvexNativeBridge.rtsZeroPhaseKalman1D(
                meas = measY,
                conf = measConf,
                hasMeas = hasMeas,
                dtArr = dtArr,
                startIdx = firstValid,
                endIdx = lastValid,
                rBase = safeRBase,
                qAccel = safeQ,
                outPos = xsY
            )

            for (i in firstValid..lastValid) {
                if (!inInterpMask[i]) continue
                val sx = xsX[i]
                val sy = xsY[i]
                if (!sx.isFinite() || !sy.isFinite()) continue
                val frame = frames[i]
                val wF = max(frame.imageWidth, 1).toFloat()
                val hF = max(frame.imageHeight, 1).toFloat()
                val existing = outMaps[i][lm]
                if (existing != null) {
                    val safeExisting = if (existing.confidence.isFinite()) existing.confidence.coerceIn(0f, 1f) else 0f
                    val confOut = if (hasMeas[i]) safeExisting else max(safeExisting, 0.45f)
                    outMaps[i][lm] = existing.copy(
                        x = sx,
                        y = sy,
                        confidence = confOut,
                        normalizedX = (sx / wF).coerceIn(-0.2f, 1.2f),
                        normalizedY = (sy / hF).coerceIn(-0.2f, 1.2f)
                    )
                } else {
                    outMaps[i][lm] = LandmarkPoint(
                        x = sx,
                        y = sy,
                        confidence = 0.45f,
                        z = 0f,
                        normalizedX = (sx / wF).coerceIn(-0.2f, 1.2f),
                        normalizedY = (sy / hF).coerceIn(-0.2f, 1.2f),
                        torsoNormalizedZ = 0f
                    )
                }
            }
        }

        val result = ArrayList<PoseFrame>(n)
        for (i in 0 until n) {
            result.add(frames[i].copy(landmarks = outMaps[i]))
        }
        return result
    }


    /**
     * Scans all high-confidence frames (conf >= [calibrationMinConf]) to lock median athlete bone
     * lengths, then projects ONLY low-confidence or outlier (> [maxStretchRatio] stretch/compression)
     * distal joints back onto the locked bone length.
     */
    fun calibrateAndEnforceGlobalBoneLengths(
        frames: List<PoseFrame>,
        calibrationMinConf: Float = DEFAULT_BONE_CALIB_CONF,
        maxStretchRatio: Float = DEFAULT_BONE_OUTLIER_RATIO,
        minCalibrationSamples: Int = 3
    ): List<PoseFrame> {
        val n = frames.size
        if (n < minCalibrationSamples) return frames

        val lockedLengths = FloatArray(BONE_SEGMENTS.size) { -1f }
        val scratch = FloatArray(n)

        for (bIdx in BONE_SEGMENTS.indices) {
            val seg = BONE_SEGMENTS[bIdx]
            var count = 0
            for (i in 0 until n) {
                val lms = frames[i].landmarks
                val p = lms[seg.proximal] ?: continue
                val d = lms[seg.distal] ?: continue
                if (!p.confidence.isFinite() || !d.confidence.isFinite()) continue
                if (p.confidence < calibrationMinConf || d.confidence < calibrationMinConf) continue
                if (!p.x.isFinite() || !p.y.isFinite() || !d.x.isFinite() || !d.y.isFinite()) continue
                val len = hypot((d.x - p.x).toDouble(), (d.y - p.y).toDouble()).toFloat()
                if (len.isFinite() && len > 2f) {
                    scratch[count++] = len
                }
            }
            if (count >= minCalibrationSamples) {
                Arrays.sort(scratch, 0, count)
                val mid = count ushr 1
                lockedLengths[bIdx] = if ((count and 1) == 1) {
                    scratch[mid]
                } else {
                    0.5f * (scratch[mid - 1] + scratch[mid])
                }
            }
        }

        val result = ArrayList<PoseFrame>(n)
        for (i in 0 until n) {
            val frame = frames[i]
            val wF = max(frame.imageWidth, 1).toFloat()
            val hF = max(frame.imageHeight, 1).toFloat()
            val updated = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            updated.putAll(frame.landmarks)

            var modified = false
            for (bIdx in BONE_SEGMENTS.indices) {
                val targetLen = lockedLengths[bIdx]
                if (targetLen <= 0f) continue
                val seg = BONE_SEGMENTS[bIdx]
                val p = updated[seg.proximal] ?: continue
                val d = updated[seg.distal] ?: continue
                if (!p.x.isFinite() || !p.y.isFinite() || !d.x.isFinite() || !d.y.isFinite()) continue
                if (!p.confidence.isFinite() || p.confidence < 0.35f) continue

                val dx = d.x - p.x
                val dy = d.y - p.y
                val curLen = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                if (!curLen.isFinite() || curLen < 1e-3f) continue

                val safeDistalConf = if (d.confidence.isFinite()) d.confidence else 0f
                val isOverExtended = curLen > targetLen * (1f + maxStretchRatio)
                val isSevereLowConf = !d.confidence.isFinite() || safeDistalConf < 0.35f
                val isLowConfStretch = curLen > targetLen && safeDistalConf < calibrationMinConf
                // Allow natural 3D->2D foreshortening (curLen <= targetLen) during 360 turns / EB swings
                // so limbs never explode outward when viewed side-on.
                if (!isOverExtended && !isLowConfStretch && !isSevereLowConf) continue

                // Full clamp on >30% over-extension or missing confidence; gentle blend on mild low-conf stretch
                val blend = if (isOverExtended || isSevereLowConf) {
                    1.0f
                } else {
                    (1f - (safeDistalConf / calibrationMinConf).coerceIn(0f, 1f)).coerceIn(0.35f, 1.0f)
                }
                val projLen = curLen + blend * (targetLen - curLen)
                val invLen = 1f / curLen
                val newX = p.x + dx * invLen * projLen
                val newY = p.y + dy * invLen * projLen
                if (newX.isFinite() && newY.isFinite()) {
                    updated[seg.distal] = d.copy(
                        x = newX,
                        y = newY,
                        normalizedX = (newX / wF).coerceIn(-0.2f, 1.2f),
                        normalizedY = (newY / hF).coerceIn(-0.2f, 1.2f)
                    )
                    modified = true
                }
            }
            result.add(if (modified) frame.copy(landmarks = updated) else frame)
        }
        return result
    }

    /**
     * Estimates absolute floor Y from the 95th percentile of grounded foot/heel/ankle Y positions
     * across the video (Y increases downward in image coordinates) and clamps foot joints so they
     * never sink below the floor plane during hard landing motion blur.
     */
    fun enforceGroundPlaneFloorLock(
        frames: List<PoseFrame>,
        percentile: Float = DEFAULT_FLOOR_PERCENTILE,
        minConfidence: Float = 0.50f,
        floorTolerancePx: Float = 0.0f
    ): List<PoseFrame> {
        val n = frames.size
        if (n < 3) return frames

        val ys = FloatArray(n * FLOOR_LANDMARKS.size)
        var count = 0
        for (i in 0 until n) {
            val lms = frames[i].landmarks
            for (fIdx in FLOOR_LANDMARKS.indices) {
                val pt = lms[FLOOR_LANDMARKS[fIdx]] ?: continue
                if (!pt.y.isFinite() || !pt.confidence.isFinite() || pt.confidence < minConfidence) continue
                ys[count++] = pt.y
            }
        }
        if (count < 3) return frames

        val p = if (percentile.isFinite()) percentile.coerceIn(0.50f, 0.99f) else 0.95f
        val floorY = JumpvexNativeBridge.computePercentile(ys, count, p)
        if (!floorY.isFinite()) return frames

        val safeTolerancePx = if (floorTolerancePx.isFinite()) floorTolerancePx.coerceAtLeast(0f) else 0f
        val maxAllowedY = floorY + safeTolerancePx
        val result = ArrayList<PoseFrame>(n)
        for (i in 0 until n) {
            val frame = frames[i]
            val hF = max(frame.imageHeight, 1).toFloat()
            var needsCopy = false
            for (fIdx in FLOOR_LANDMARKS.indices) {
                val pt = frame.landmarks[FLOOR_LANDMARKS[fIdx]]
                if (pt != null && pt.y.isFinite() && pt.y > maxAllowedY) {
                    needsCopy = true
                    break
                }
            }
            if (!needsCopy) {
                result.add(frame)
                continue
            }
            val updated = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            updated.putAll(frame.landmarks)
            for (fIdx in FLOOR_LANDMARKS.indices) {
                val lm = FLOOR_LANDMARKS[fIdx]
                val pt = updated[lm] ?: continue
                if (pt.y.isFinite() && pt.y > maxAllowedY) {
                    updated[lm] = pt.copy(
                        y = maxAllowedY,
                        normalizedY = (maxAllowedY / hF).coerceIn(-0.2f, 1.2f)
                    )
                }
            }
            result.add(frame.copy(landmarks = updated))
        }
        return result
    }

    /**
     * Full Video Studio offline biomechanical lock pass:
     * 1) RTS zero-phase Kalman smoothing
     * 2) Global median bone-length calibration and enforcement
     * 3) Ground-plane 95th-percentile floor clamp
     *
     * Guarantees exact frame count and timestamp preservation.
     */
    fun processVideoSequence(
        frames: List<PoseFrame>,
        enableRtsSmooth: Boolean = true,
        enableBoneLengthLock: Boolean = true,
        enableFloorLock: Boolean = true
    ): List<PoseFrame> {
        if (frames.size < 2) return frames
        var seq = frames
        if (enableRtsSmooth) {
            seq = rtsZeroPhaseKalmanSmooth(seq)
        }
        if (enableBoneLengthLock) {
            seq = calibrateAndEnforceGlobalBoneLengths(seq)
        }
        if (enableFloorLock) {
            seq = enforceGroundPlaneFloorLock(seq)
        }
        return if (seq.size == frames.size) seq else frames
    }
}
