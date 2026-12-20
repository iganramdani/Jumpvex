package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.util.Arrays
import java.util.EnumMap
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * [UI-15] Paket 1 — Pro Biomechanical Pose Lock for Video Studio.
 *
 * Pure-code (0 MB APK) post-processing and adaptive cropping stack:
 * 1. DynamicPersonCropper: tight high-confidence ROI + 25% safe margin, aspect-preserving clamp,
 *    EMA-smoothed with automatic reset on scene breaks or large center jumps.
 * 2. rtsZeroPhaseKalmanSmooth: confidence-weighted 2-pass Rauch-Tung-Striebel (RTS) forward-backward
 *    zero-phase Kalman smoother (constant-velocity state [pos, vel], R ~ 1/conf^2).
 * 3. calibrateAndEnforceGlobalBoneLengths: locks median athlete femur/tibia/upper-arm/forearm lengths
 *    across high-confidence frames (conf >= 0.7) and projects only low-confidence or >30% outlier distal joints.
 * 4. enforceGroundPlaneFloorLock: estimates absolute floor Y from the 95th percentile of grounded
 *    foot/heel/ankle Y positions and clamps foot joints against hard-landing floor sinking.
 * 5. applySparseLkOcclusionFallback: tracks occluded joints (conf < 0.3, up to 5 frames) via
 *    Rust/JVM Sparse Lucas-Kanade optical flow.
 */
object ProBiomechanicalPoseLock {

    const val DEFAULT_MARGIN_RATIO: Float = 0.25f
    const val DEFAULT_BONE_CALIB_CONF: Float = 0.70f
    const val DEFAULT_BONE_OUTLIER_RATIO: Float = 0.30f
    const val DEFAULT_FLOOR_PERCENTILE: Float = 0.95f
    const val DEFAULT_LK_OCCLUSION_CONF: Float = 0.30f
    const val DEFAULT_LK_MAX_CONSECUTIVE_FRAMES: Int = 5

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
                !lSh.y.isFinite() || !rSh.y.isFinite()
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

    data class CropRect(
        val left: Int,
        val top: Int,
        val width: Int,
        val height: Int
    ) {
        val right: Int get() = left + width
        val bottom: Int get() = top + height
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
     * Stateful EMA-smoothed athlete bounding-box cropper for Video Studio pose extraction.
     */
    class DynamicPersonCropper(
        private val marginRatio: Float = DEFAULT_MARGIN_RATIO,
        private val emaAlpha: Float = 0.35f,
        private val minConfidence: Float = 0.45f,
        private val sceneBreakJumpRatio: Float = 0.35f,
        private val minCropFraction: Float = 0.25f,
        private val targetAspectRatio: Float? = null
    ) {
        private var hasState: Boolean = false
        private var emaCx: Float = 0f
        private var emaCy: Float = 0f
        private var emaW: Float = 0f
        private var emaH: Float = 0f
        private var lastCrop: CropRect? = null

        fun currentCrop(): CropRect? = lastCrop

        fun reset() {
            hasState = false
            emaCx = 0f
            emaCy = 0f
            emaW = 0f
            emaH = 0f
            lastCrop = null
        }

        fun update(poseFrame: PoseFrame, frameWidth: Int, frameHeight: Int): CropRect? {
            if (frameWidth < 4 || frameHeight < 4) return null
            val wF = frameWidth.toFloat()
            val hF = frameHeight.toFloat()

            var minX = Float.POSITIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            var maxX = Float.NEGATIVE_INFINITY
            var maxY = Float.NEGATIVE_INFINITY
            var validCount = 0

            for (i in ALL_LANDMARKS.indices) {
                val pt = poseFrame.landmarks[ALL_LANDMARKS[i]] ?: continue
                if (!pt.confidence.isFinite() || pt.confidence < minConfidence) continue
                if (!pt.x.isFinite() || !pt.y.isFinite()) continue
                val cx = pt.x.coerceIn(0f, wF)
                val cy = pt.y.coerceIn(0f, hF)
                if (cx < minX) minX = cx
                if (cy < minY) minY = cy
                if (cx > maxX) maxX = cx
                if (cy > maxY) maxY = cy
                validCount++
            }

            if (validCount < 4) {
                return lastCrop
            }

            val rawBoxW = (maxX - minX).coerceAtLeast(wF * minCropFraction * 0.5f)
            val rawBoxH = (maxY - minY).coerceAtLeast(hF * minCropFraction * 0.5f)
            val safeMargin = if (marginRatio.isFinite() && marginRatio >= 0f) marginRatio else DEFAULT_MARGIN_RATIO
            val padX = rawBoxW * safeMargin
            val padY = rawBoxH * safeMargin

            var desiredW = (rawBoxW + 2f * padX).coerceAtLeast(wF * minCropFraction)
            var desiredH = (rawBoxH + 2f * padY).coerceAtLeast(hF * minCropFraction)
            val desiredCx = 0.5f * (minX + maxX)
            val desiredCy = 0.5f * (minY + maxY)

            // Aspect-preserving expansion to target aspect ratio (defaults to frame aspect ratio)
            val rawAspect = targetAspectRatio?.takeIf { it.isFinite() } ?: (wF / hF)
            val aspect = rawAspect.coerceIn(0.25f, 4.0f)
            if (desiredW / desiredH < aspect) {
                desiredW = desiredH * aspect
            } else {
                desiredH = desiredW / aspect
            }
            if (desiredW > wF) {
                desiredW = wF
                desiredH = (desiredW / aspect).coerceAtMost(hF)
            }
            if (desiredH > hF) {
                desiredH = hF
                desiredW = (desiredH * aspect).coerceAtMost(wF)
            }

            val alpha = if (emaAlpha.isFinite()) emaAlpha.coerceIn(0.05f, 1.0f) else 0.35f
            val diag = max(wF, hF)
            val sceneBreak = if (!hasState) {
                true
            } else {
                val shift = hypot((desiredCx - emaCx).toDouble(), (desiredCy - emaCy).toDouble()).toFloat()
                val scaleRatioW = if (emaW > 1f) max(desiredW / emaW, emaW / desiredW) else 2.0f
                val scaleRatioH = if (emaH > 1f) max(desiredH / emaH, emaH / desiredH) else 2.0f
                shift > diag * sceneBreakJumpRatio || scaleRatioW > 2.0f || scaleRatioH > 2.0f
            }

            if (sceneBreak) {
                emaCx = desiredCx
                emaCy = desiredCy
                emaW = desiredW
                emaH = desiredH
                hasState = true
            } else {
                emaCx = alpha * desiredCx + (1f - alpha) * emaCx
                emaCy = alpha * desiredCy + (1f - alpha) * emaCy
                emaW = alpha * desiredW + (1f - alpha) * emaW
                emaH = alpha * desiredH + (1f - alpha) * emaH
            }

            val clampedW = (emaW.roundToInt() and 1.inv()).coerceIn(2, frameWidth)
            val clampedH = (emaH.roundToInt() and 1.inv()).coerceIn(2, frameHeight)
            val left = (emaCx - clampedW * 0.5f).roundToInt().coerceIn(0, frameWidth - clampedW)
            val top = (emaCy - clampedH * 0.5f).roundToInt().coerceIn(0, frameHeight - clampedH)

            val rect = CropRect(left = left, top = top, width = clampedW, height = clampedH)
            lastCrop = rect
            return rect
        }

        companion object {
            /**
             * Maps a PoseFrame detected inside [crop] back into full-image pixel and normalized space.
             */
            fun remapPoseFrameToFullImage(
                croppedFrame: PoseFrame,
                crop: CropRect,
                fullWidth: Int,
                fullHeight: Int
            ): PoseFrame {
                if (croppedFrame.landmarks.isEmpty() || fullWidth <= 0 || fullHeight <= 0) {
                    return croppedFrame.copy(imageWidth = fullWidth, imageHeight = fullHeight)
                }
                val fw = fullWidth.toFloat()
                val fh = fullHeight.toFloat()
                val remapped = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
                for ((lm, pt) in croppedFrame.landmarks) {
                    if (!pt.x.isFinite() || !pt.y.isFinite()) continue
                    val fullX = crop.left.toFloat() + pt.x
                    val fullY = crop.top.toFloat() + pt.y
                    remapped[lm] = pt.copy(
                        x = fullX,
                        y = fullY,
                        normalizedX = (fullX / fw).coerceIn(-0.2f, 1.2f),
                        normalizedY = (fullY / fh).coerceIn(-0.2f, 1.2f)
                    )
                }
                return croppedFrame.copy(
                    landmarks = remapped,
                    imageWidth = fullWidth,
                    imageHeight = fullHeight
                )
            }
        }
    }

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

        // Forward filtered and predicted states/covariances for a single 1D channel
        val xf0 = FloatArray(n)
        val xf1 = FloatArray(n)
        val pf00 = FloatArray(n)
        val pf01 = FloatArray(n)
        val pf11 = FloatArray(n)

        val xp0 = FloatArray(n)
        val xp1 = FloatArray(n)
        val pp00 = FloatArray(n)
        val pp01 = FloatArray(n)
        val pp11 = FloatArray(n)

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

            // Run RTS smoother independently on X and Y channels over [firstValid..lastValid].
            runRts1D(
                meas = measX,
                conf = measConf,
                hasMeas = hasMeas,
                dtArr = dtArr,
                startIdx = firstValid,
                endIdx = lastValid,
                rBase = safeRBase,
                qAccel = safeQ,
                xf0 = xf0, xf1 = xf1, pf00 = pf00, pf01 = pf01, pf11 = pf11,
                xp0 = xp0, xp1 = xp1, pp00 = pp00, pp01 = pp01, pp11 = pp11,
                outPos = xsX
            )
            runRts1D(
                meas = measY,
                conf = measConf,
                hasMeas = hasMeas,
                dtArr = dtArr,
                startIdx = firstValid,
                endIdx = lastValid,
                rBase = safeRBase,
                qAccel = safeQ,
                xf0 = xf0, xf1 = xf1, pf00 = pf00, pf01 = pf01, pf11 = pf11,
                xp0 = xp0, xp1 = xp1, pp00 = pp00, pp01 = pp01, pp11 = pp11,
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

    private fun runRts1D(
        meas: FloatArray,
        conf: FloatArray,
        hasMeas: BooleanArray,
        dtArr: FloatArray,
        startIdx: Int,
        endIdx: Int,
        rBase: Float,
        qAccel: Float,
        xf0: FloatArray,
        xf1: FloatArray,
        pf00: FloatArray,
        pf01: FloatArray,
        pf11: FloatArray,
        xp0: FloatArray,
        xp1: FloatArray,
        pp00: FloatArray,
        pp01: FloatArray,
        pp11: FloatArray,
        outPos: FloatArray
    ) {
        // Initialize at first valid measurement
        xf0[startIdx] = meas[startIdx]
        xf1[startIdx] = 0f
        pf00[startIdx] = rBase
        pf01[startIdx] = 0f
        pf11[startIdx] = 500f

        xp0[startIdx] = xf0[startIdx]
        xp1[startIdx] = 0f
        pp00[startIdx] = pf00[startIdx]
        pp01[startIdx] = 0f
        pp11[startIdx] = pf11[startIdx]

        // Forward Kalman pass
        for (k in (startIdx + 1)..endIdx) {
            val dt = dtArr[k]
            val dt2 = dt * dt
            val dt3 = dt2 * dt

            // Predict: x_p = F * x_f[k-1], P_p = F * P_f[k-1] * F^T + Q
            val prevX0 = xf0[k - 1]
            val prevX1 = xf1[k - 1]
            val px0 = prevX0 + dt * prevX1
            val px1 = prevX1

            val prevP00 = pf00[k - 1]
            val prevP01 = pf01[k - 1]
            val prevP11 = pf11[k - 1]

            val q00 = qAccel * (dt3 / 3f)
            val q01 = qAccel * (dt2 * 0.5f)
            val q11 = qAccel * dt

            val pred00 = (prevP00 + 2f * dt * prevP01 + dt2 * prevP11 + q00).coerceAtLeast(1e-6f)
            val pred01 = prevP01 + dt * prevP11 + q01
            val pred11 = (prevP11 + q11).coerceAtLeast(1e-6f)

            xp0[k] = px0
            xp1[k] = px1
            pp00[k] = pred00
            pp01[k] = pred01
            pp11[k] = pred11

            if (hasMeas[k]) {
                val c = conf[k].coerceIn(0.05f, 1.0f)
                val r = (rBase / (c * c)).coerceAtLeast(1e-5f)
                val innov = meas[k] - px0
                val s = (pred00 + r).coerceAtLeast(1e-6f)
                val k0 = pred00 / s
                val k1 = pred01 / s

                xf0[k] = px0 + k0 * innov
                xf1[k] = px1 + k1 * innov
                pf00[k] = ((1f - k0) * pred00).coerceAtLeast(1e-6f)
                pf01[k] = (1f - k0) * pred01
                pf11[k] = (pred11 - k1 * pred01).coerceAtLeast(1e-6f)
            } else {
                xf0[k] = px0
                xf1[k] = px1
                pf00[k] = pred00
                pf01[k] = pred01
                pf11[k] = pred11
            }
        }

        // Backward Rauch-Tung-Striebel (RTS) pass
        var xs0Next = xf0[endIdx]
        var xs1Next = xf1[endIdx]
        outPos[endIdx] = xs0Next

        for (k in (endIdx - 1) downTo startIdx) {
            val dt = dtArr[k + 1]
            // C_k = P_f[k] * F^T * P_p[k+1]^{-1}
            val a00 = pf00[k] + dt * pf01[k]
            val a01 = pf01[k]
            val a10 = pf01[k] + dt * pf11[k]
            val a11 = pf11[k]

            val b00 = pp00[k + 1]
            val b01 = pp01[k + 1]
            val b11 = pp11[k + 1]
            val det = b00 * b11 - b01 * b01

            if (det.isFinite() && det > 1e-8f) {
                val invDet = 1f / det
                val inv00 = b11 * invDet
                val inv01 = -b01 * invDet
                val inv11 = b00 * invDet

                val c00 = a00 * inv00 + a01 * inv01
                val c01 = a00 * inv01 + a01 * inv11
                val c10 = a10 * inv00 + a11 * inv01
                val c11 = a10 * inv01 + a11 * inv11

                val dx0 = xs0Next - xp0[k + 1]
                val dx1 = xs1Next - xp1[k + 1]
                val s0 = xf0[k] + c00 * dx0 + c01 * dx1
                val s1 = xf1[k] + c10 * dx0 + c11 * dx1
                if (s0.isFinite() && s1.isFinite()) {
                    xs0Next = s0
                    xs1Next = s1
                } else {
                    xs0Next = xf0[k]
                    xs1Next = xf1[k]
                }
            } else {
                xs0Next = xf0[k]
                xs1Next = xf1[k]
            }
            outPos[k] = xs0Next
        }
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

                val relErr = abs(curLen - targetLen) / targetLen
                val isLowConf = !d.confidence.isFinite() || d.confidence < calibrationMinConf
                val isOutlier = relErr > maxStretchRatio
                if (!isLowConf && !isOutlier) continue

                // Gentle projection for mild low-conf drift; full clamp to locked length on >30% outlier
                val safeDistalConf = if (d.confidence.isFinite()) d.confidence else 0f
                val blend = if (isOutlier) 1.0f else (1f - (safeDistalConf / calibrationMinConf).coerceIn(0f, 1f)).coerceIn(0.35f, 1.0f)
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

        Arrays.sort(ys, 0, count)
        val p = if (percentile.isFinite()) percentile.coerceIn(0.50f, 0.99f) else 0.95f
        val pos = p * (count - 1).toFloat()
        val lo = floor(pos.toDouble()).toInt().coerceIn(0, count - 1)
        val hi = ceil(pos.toDouble()).toInt().coerceIn(0, count - 1)
        val frac = pos - lo.toFloat()
        val floorY = ys[lo] + frac * (ys[hi] - ys[lo])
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
     * Tracks occluded joints (conf < [occlusionConfThreshold], up to [maxConsecutiveFrames] frames)
     * from [prevFrame] into [currFrame] via Sparse Lucas-Kanade optical flow (`JumpvexNativeBridge.sparseLkTrack`).
     */
    fun applySparseLkOcclusionFallback(
        prevY: ByteArray,
        currY: ByteArray,
        width: Int,
        height: Int,
        prevFrame: PoseFrame,
        currFrame: PoseFrame,
        consecutiveOcclusionCounts: IntArray = IntArray(ALL_LANDMARKS.size),
        occlusionConfThreshold: Float = DEFAULT_LK_OCCLUSION_CONF,
        maxConsecutiveFrames: Int = DEFAULT_LK_MAX_CONSECUTIVE_FRAMES,
        winRadius: Int = JumpvexNativeBridge.SPARSE_LK_DEFAULT_WIN_RADIUS,
        maxIters: Int = JumpvexNativeBridge.SPARSE_LK_DEFAULT_MAX_ITERS
    ): PoseFrame {
        if (width < 3 || height < 3 || prevY.size < width * height || currY.size < width * height) {
            return currFrame
        }
        val numAll = ALL_LANDMARKS.size
        val occludedIndices = IntArray(numAll)
        val ptsXY = FloatArray(numAll * 2)
        var occludedCount = 0

        for (i in 0 until numAll) {
            val lm = ALL_LANDMARKS[i]
            val currPt = currFrame.landmarks[lm]
            val isObserved = currPt != null && currPt.x.isFinite() && currPt.y.isFinite() &&
                currPt.confidence.isFinite() && currPt.confidence >= occlusionConfThreshold
            if (isObserved) {
                if (i < consecutiveOcclusionCounts.size) consecutiveOcclusionCounts[i] = 0
                continue
            }
            val streak = if (i < consecutiveOcclusionCounts.size) consecutiveOcclusionCounts[i] else 0
            if (streak >= maxConsecutiveFrames) continue

            val prevPt = prevFrame.landmarks[lm] ?: continue
            if (!prevPt.x.isFinite() || !prevPt.y.isFinite() ||
                !prevPt.confidence.isFinite() || prevPt.confidence < occlusionConfThreshold
            ) {
                continue
            }
            occludedIndices[occludedCount] = i
            ptsXY[2 * occludedCount] = prevPt.x
            ptsXY[2 * occludedCount + 1] = prevPt.y
            occludedCount++
        }

        if (occludedCount == 0) return currFrame

        val outXY = FloatArray(occludedCount * 2)
        val outStatus = FloatArray(occludedCount)
        val tracked = JumpvexNativeBridge.sparseLkTrack(
            prevY = prevY,
            currY = currY,
            width = width,
            height = height,
            ptsXY = ptsXY,
            outXY = outXY,
            outStatus = outStatus,
            winRadius = winRadius,
            maxIters = maxIters
        )
        if (tracked <= 0) return currFrame

        val wF = max(currFrame.imageWidth, 1).toFloat()
        val hF = max(currFrame.imageHeight, 1).toFloat()
        val updated = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        updated.putAll(currFrame.landmarks)
        var applied = false

        for (k in 0 until occludedCount) {
            if (!outStatus[k].isFinite() || outStatus[k] < 0.5f) continue
            val lmOrd = occludedIndices[k]
            val lm = ALL_LANDMARKS[lmOrd]
            val prevPt = prevFrame.landmarks[lm] ?: continue
            val nx = outXY[2 * k]
            val ny = outXY[2 * k + 1]
            if (!nx.isFinite() || !ny.isFinite()) continue
            val decayedConf = (prevPt.confidence * 0.85f).coerceIn(0.32f, 0.75f)
            updated[lm] = prevPt.copy(
                x = nx,
                y = ny,
                confidence = decayedConf,
                normalizedX = (nx / wF).coerceIn(-0.2f, 1.2f),
                normalizedY = (ny / hF).coerceIn(-0.2f, 1.2f)
            )
            if (lmOrd < consecutiveOcclusionCounts.size) {
                consecutiveOcclusionCounts[lmOrd] = consecutiveOcclusionCounts[lmOrd] + 1
            }
            applied = true
        }

        return if (applied) currFrame.copy(landmarks = updated) else currFrame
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
