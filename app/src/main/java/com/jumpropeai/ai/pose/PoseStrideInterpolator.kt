package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import java.util.EnumMap
import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * Pure-Kotlin budget-aware adaptive pose stride & Zero-GC Catmull-Rom landmark interpolator
 * for Video Studio Heavy VAR ([AI-20]).
 *
 * Keeps wall-clock runtime within the <= 1.2x SLA across 60 FPS clips and CPU-fallback devices
 * without injecting stale-frame velocity plateaus:
 * - Warmup: first 12 active frames run 1:1 to measure rolling emaPoseMs (alpha = 0.15).
 * - Target budget: targetMs = (1000.0 / effectiveInputFps) * 1.05.
 * - Modes: 1:1 (no skip), 3:2 (skip every 3rd active frame), 2:1 (skip every 2nd active frame).
 * - 4-point Centripetal/Uniform Catmull-Rom spline interpolation with pre-allocated Zero-GC
 *   buffers and automatic fallback to linear interpolation at sequence boundaries or when
 *   landmark confidence drops below [DEFAULT_MIN_CONFIDENCE].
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
        const val DEFAULT_MIN_CONFIDENCE = 0.40f

        private const val CENTRIPETAL_DIST_EPS = 1e-4f
        private val ALL_LANDMARKS: Array<BodyLandmark> = BodyLandmark.entries.toTypedArray()

        /**
         * 2-point linear interpolation (preserved for backward compatibility and boundary fallback).
         */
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
                    x = lerpSafe(p0.x, p1.x, alpha, oneMinus),
                    y = lerpSafe(p0.y, p1.y, alpha, oneMinus),
                    confidence = lerpSafe(p0.confidence, p1.confidence, alpha, oneMinus).coerceIn(0f, 1f),
                    z = lerpSafe(p0.z, p1.z, alpha, oneMinus),
                    normalizedX = lerpSafe(p0.normalizedX, p1.normalizedX, alpha, oneMinus),
                    normalizedY = lerpSafe(p0.normalizedY, p1.normalizedY, alpha, oneMinus),
                    torsoNormalizedZ = lerpSafe(p0.torsoNormalizedZ, p1.torsoNormalizedZ, alpha, oneMinus)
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

        /**
         * 4-point Centripetal/Uniform Catmull-Rom spline interpolation between [p1] and [p2]
         * using outer neighbors [p0] and [p3], with automatic per-landmark fallback to linear
         * interpolation at boundaries or when landmark confidence drops below [minConfidence].
         */
        fun interpolateCatmullRom(
            p0: PoseFrame?,
            p1: PoseFrame,
            p2: PoseFrame,
            p3: PoseFrame?,
            targetTsMs: Long,
            minConfidence: Float = DEFAULT_MIN_CONFIDENCE
        ): PoseFrame {
            if (p1.landmarks.isEmpty() || p2.landmarks.isEmpty()) {
                return p1.copy(timestampMs = targetTsMs, inferenceMs = 0f)
            }
            val dt12 = (p2.timestampMs - p1.timestampMs).coerceAtLeast(1L).toFloat()
            val u = ((targetTsMs - p1.timestampMs).toFloat() / dt12).coerceIn(0f, 1f)
            val oneMinus = 1f - u

            val monotonicOuter = p0 != null && p3 != null &&
                p0.timestampMs < p1.timestampMs &&
                p1.timestampMs < p2.timestampMs &&
                p2.timestampMs < p3.timestampMs

            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            for ((lm, pt1) in p1.landmarks) {
                val pt2 = p2.landmarks[lm] ?: continue
                val pt0 = if (monotonicOuter) p0?.landmarks?.get(lm) else null
                val pt3 = if (monotonicOuter) p3?.landmarks?.get(lm) else null

                val safeMinConf = if (minConfidence.isFinite()) minConfidence else 0.25f
                if (pt0 != null && pt3 != null &&
                    pt0.confidence >= safeMinConf &&
                    pt1.confidence >= safeMinConf &&
                    pt2.confidence >= safeMinConf &&
                    pt3.confidence >= safeMinConf &&
                    isPointFinite(pt0) && isPointFinite(pt1) &&
                    isPointFinite(pt2) && isPointFinite(pt3)
                ) {
                    val x = evalCatmullRomScalar(pt0.x, pt1.x, pt2.x, pt3.x, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                    val y = evalCatmullRomScalar(pt0.y, pt1.y, pt2.y, pt3.y, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                    val z = evalCatmullRomScalar(pt0.z, pt1.z, pt2.z, pt3.z, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                    val nx = evalCatmullRomScalar(pt0.normalizedX, pt1.normalizedX, pt2.normalizedX, pt3.normalizedX, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                    val ny = evalCatmullRomScalar(pt0.normalizedY, pt1.normalizedY, pt2.normalizedY, pt3.normalizedY, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                    val tz = evalCatmullRomScalar(pt0.torsoNormalizedZ, pt1.torsoNormalizedZ, pt2.torsoNormalizedZ, pt3.torsoNormalizedZ, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                    val conf = lerpSafe(pt1.confidence, pt2.confidence, u, oneMinus).coerceIn(0f, 1f)

                    map[lm] = LandmarkPoint(
                        x = if (x.isFinite()) x else lerpSafe(pt1.x, pt2.x, u, oneMinus),
                        y = if (y.isFinite()) y else lerpSafe(pt1.y, pt2.y, u, oneMinus),
                        confidence = conf,
                        z = if (z.isFinite()) z else lerpSafe(pt1.z, pt2.z, u, oneMinus),
                        normalizedX = if (nx.isFinite()) nx else lerpSafe(pt1.normalizedX, pt2.normalizedX, u, oneMinus),
                        normalizedY = if (ny.isFinite()) ny else lerpSafe(pt1.normalizedY, pt2.normalizedY, u, oneMinus),
                        torsoNormalizedZ = if (tz.isFinite()) tz else lerpSafe(pt1.torsoNormalizedZ, pt2.torsoNormalizedZ, u, oneMinus)
                    )
                } else {
                    map[lm] = LandmarkPoint(
                        x = lerpSafe(pt1.x, pt2.x, u, oneMinus),
                        y = lerpSafe(pt1.y, pt2.y, u, oneMinus),
                        confidence = lerpSafe(pt1.confidence, pt2.confidence, u, oneMinus).coerceIn(0f, 1f),
                        z = lerpSafe(pt1.z, pt2.z, u, oneMinus),
                        normalizedX = lerpSafe(pt1.normalizedX, pt2.normalizedX, u, oneMinus),
                        normalizedY = lerpSafe(pt1.normalizedY, pt2.normalizedY, u, oneMinus),
                        torsoNormalizedZ = lerpSafe(pt1.torsoNormalizedZ, pt2.torsoNormalizedZ, u, oneMinus)
                    )
                }
            }

            return PoseFrame(
                landmarks = map,
                timestampMs = targetTsMs,
                imageWidth = p2.imageWidth,
                imageHeight = p2.imageHeight,
                isMirrored = p2.isMirrored,
                capabilities = p2.capabilities,
                isIdleSkipped = false,
                inferenceMs = 0f
            )
        }

        /**
         * Centripetal Catmull-Rom (`alpha = 0.5`) via Barry-Goldman pyramid, falling back
         * cleanly to uniform Catmull-Rom when consecutive knots are coincident.
         */
        internal fun evalCatmullRomScalar(
            v0: Float,
            v1: Float,
            v2: Float,
            v3: Float,
            x0: Float,
            y0: Float,
            x1: Float,
            y1: Float,
            x2: Float,
            y2: Float,
            x3: Float,
            y3: Float,
            u: Float
        ): Float {
            val d01 = hypot((x1 - x0).toDouble(), (y1 - y0).toDouble()).toFloat()
            val d12 = hypot((x2 - x1).toDouble(), (y2 - y1).toDouble()).toFloat()
            val d23 = hypot((x3 - x2).toDouble(), (y3 - y2).toDouble()).toFloat()

            if (d01 < CENTRIPETAL_DIST_EPS || d12 < CENTRIPETAL_DIST_EPS || d23 < CENTRIPETAL_DIST_EPS) {
                val u2 = u * u
                val u3 = u2 * u
                return 0.5f * (
                    (2f * v1) +
                        (-v0 + v2) * u +
                        (2f * v0 - 5f * v1 + 4f * v2 - v3) * u2 +
                        (-v0 + 3f * v1 - 3f * v2 + v3) * u3
                    )
            }

            val k0 = 0f
            val k1 = k0 + sqrt(d01)
            val k2 = k1 + sqrt(d12)
            val k3 = k2 + sqrt(d23)
            val k = k1 + u * (k2 - k1)

            val d10 = (k1 - k0).coerceAtLeast(1e-5f)
            val d21 = (k2 - k1).coerceAtLeast(1e-5f)
            val d32 = (k3 - k2).coerceAtLeast(1e-5f)
            val d20 = (k2 - k0).coerceAtLeast(1e-5f)
            val d31 = (k3 - k1).coerceAtLeast(1e-5f)

            val a1 = ((k1 - k) * v0 + (k - k0) * v1) / d10
            val a2 = ((k2 - k) * v1 + (k - k1) * v2) / d21
            val a3 = ((k3 - k) * v2 + (k - k2) * v3) / d32

            val b1 = ((k2 - k) * a1 + (k - k0) * a2) / d20
            val b2 = ((k3 - k) * a2 + (k - k1) * a3) / d31

            return ((k2 - k) * b1 + (k - k1) * b2) / d21
        }

        private fun isPointFinite(p: LandmarkPoint): Boolean =
            p.x.isFinite() && p.y.isFinite() && p.z.isFinite() &&
                p.confidence.isFinite() && p.normalizedX.isFinite() &&
                p.normalizedY.isFinite() && p.torsoNormalizedZ.isFinite()

        private fun lerpSafe(a: Float, b: Float, alpha: Float, oneMinus: Float): Float {
            val fa = if (a.isFinite()) a else 0f
            val fb = if (b.isFinite()) b else fa
            return fa * oneMinus + fb * alpha
        }
    }

    val safeEffectiveFps: Float = if (effectiveInputFps.isFinite()) {
        effectiveInputFps.coerceIn(10f, 120f)
    } else {
        30f
    }
    val targetMs: Double = (1000.0 / safeEffectiveFps.toDouble()) * BUDGET_MULTIPLIER

    @Volatile
    var strideMode: StrideMode = StrideMode.FULL_1_TO_1
        private set

    @Volatile
    var emaPoseMs: Double = 0.0
        private set

    @Volatile
    var isStrided: Boolean = false
        private set

    @Volatile
    var lastUsedCatmullRom: Boolean = false
        private set

    private var inferredFrames: Int = 0
    private var activeSlotCounter: Int = 0

    // Pre-allocated Zero-GC Catmull-Rom output buffers (indexed by BodyLandmark.ordinal)
    private val bufSize = ALL_LANDMARKS.size
    private val outX = FloatArray(bufSize)
    private val outY = FloatArray(bufSize)
    private val outZ = FloatArray(bufSize)
    private val outConf = FloatArray(bufSize)
    private val outNormX = FloatArray(bufSize)
    private val outNormY = FloatArray(bufSize)
    private val outTorsoZ = FloatArray(bufSize)
    private val outValid = BooleanArray(bufSize)

    /**
     * Pure Zero-GC 4-point Centripetal/Uniform Catmull-Rom interpolation writing directly into
     * pre-allocated primitive buffers (`outX`, `outY`, `outZ`, `outConf`, `outNormX`, `outNormY`,
     * `outTorsoZ`, `outValid`) with zero per-call heap allocations.
     *
     * Returns `true` if at least one landmark was interpolated using Catmull-Rom spline,
     * or `false` if all landmarks fell back to linear interpolation (boundary or low confidence).
     */
    @Synchronized
    fun interpolateCatmullRomIntoBuffers(
        p0: PoseFrame?,
        p1: PoseFrame,
        p2: PoseFrame,
        p3: PoseFrame?,
        targetTsMs: Long,
        minConfidence: Float = DEFAULT_MIN_CONFIDENCE
    ): Boolean {
        outValid.fill(false)
        lastUsedCatmullRom = false
        if (p1.landmarks.isEmpty() || p2.landmarks.isEmpty()) return false

        val dt12 = (p2.timestampMs - p1.timestampMs).coerceAtLeast(1L).toFloat()
        val u = ((targetTsMs - p1.timestampMs).toFloat() / dt12).coerceIn(0f, 1f)
        val oneMinus = 1f - u

        val monotonicOuter = p0 != null && p3 != null &&
            p0.timestampMs < p1.timestampMs &&
            p1.timestampMs < p2.timestampMs &&
            p2.timestampMs < p3.timestampMs

        var anySpline = false
        for (i in 0 until bufSize) {
            val lm = ALL_LANDMARKS[i]
            val pt1 = p1.landmarks[lm] ?: continue
            val pt2 = p2.landmarks[lm] ?: continue

            val pt0 = if (monotonicOuter) p0?.landmarks?.get(lm) else null
            val pt3 = if (monotonicOuter) p3?.landmarks?.get(lm) else null

            val safeMinConf = if (minConfidence.isFinite()) minConfidence else 0.25f
            if (pt0 != null && pt3 != null &&
                pt0.confidence >= safeMinConf &&
                pt1.confidence >= safeMinConf &&
                pt2.confidence >= safeMinConf &&
                pt3.confidence >= safeMinConf &&
                isPointFinite(pt0) && isPointFinite(pt1) &&
                isPointFinite(pt2) && isPointFinite(pt3)
            ) {
                anySpline = true
                val x = evalCatmullRomScalar(pt0.x, pt1.x, pt2.x, pt3.x, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                val y = evalCatmullRomScalar(pt0.y, pt1.y, pt2.y, pt3.y, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                val z = evalCatmullRomScalar(pt0.z, pt1.z, pt2.z, pt3.z, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                val nx = evalCatmullRomScalar(pt0.normalizedX, pt1.normalizedX, pt2.normalizedX, pt3.normalizedX, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                val ny = evalCatmullRomScalar(pt0.normalizedY, pt1.normalizedY, pt2.normalizedY, pt3.normalizedY, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)
                val tz = evalCatmullRomScalar(pt0.torsoNormalizedZ, pt1.torsoNormalizedZ, pt2.torsoNormalizedZ, pt3.torsoNormalizedZ, pt0.x, pt0.y, pt1.x, pt1.y, pt2.x, pt2.y, pt3.x, pt3.y, u)

                outX[i] = if (x.isFinite()) x else lerpSafe(pt1.x, pt2.x, u, oneMinus)
                outY[i] = if (y.isFinite()) y else lerpSafe(pt1.y, pt2.y, u, oneMinus)
                outZ[i] = if (z.isFinite()) z else lerpSafe(pt1.z, pt2.z, u, oneMinus)
                outConf[i] = lerpSafe(pt1.confidence, pt2.confidence, u, oneMinus).coerceIn(0f, 1f)
                outNormX[i] = if (nx.isFinite()) nx else lerpSafe(pt1.normalizedX, pt2.normalizedX, u, oneMinus)
                outNormY[i] = if (ny.isFinite()) ny else lerpSafe(pt1.normalizedY, pt2.normalizedY, u, oneMinus)
                outTorsoZ[i] = if (tz.isFinite()) tz else lerpSafe(pt1.torsoNormalizedZ, pt2.torsoNormalizedZ, u, oneMinus)
            } else {
                outX[i] = lerpSafe(pt1.x, pt2.x, u, oneMinus)
                outY[i] = lerpSafe(pt1.y, pt2.y, u, oneMinus)
                outZ[i] = lerpSafe(pt1.z, pt2.z, u, oneMinus)
                outConf[i] = lerpSafe(pt1.confidence, pt2.confidence, u, oneMinus).coerceIn(0f, 1f)
                outNormX[i] = lerpSafe(pt1.normalizedX, pt2.normalizedX, u, oneMinus)
                outNormY[i] = lerpSafe(pt1.normalizedY, pt2.normalizedY, u, oneMinus)
                outTorsoZ[i] = lerpSafe(pt1.torsoNormalizedZ, pt2.torsoNormalizedZ, u, oneMinus)
            }
            outValid[i] = true
        }

        lastUsedCatmullRom = anySpline
        return anySpline
    }

    @Synchronized
    fun isBufferValid(landmark: BodyLandmark): Boolean = outValid[landmark.ordinal]

    @Synchronized
    fun getBufferX(landmark: BodyLandmark): Float = outX[landmark.ordinal]

    @Synchronized
    fun getBufferY(landmark: BodyLandmark): Float = outY[landmark.ordinal]

    @Synchronized
    fun getBufferZ(landmark: BodyLandmark): Float = outZ[landmark.ordinal]

    @Synchronized
    fun getBufferConfidence(landmark: BodyLandmark): Float = outConf[landmark.ordinal]

    @Synchronized
    fun getBufferNormalizedX(landmark: BodyLandmark): Float = outNormX[landmark.ordinal]

    @Synchronized
    fun getBufferNormalizedY(landmark: BodyLandmark): Float = outNormY[landmark.ordinal]

    /**
     * Decides whether the current active frame should skip MediaPipe inference and instead be
     * interpolated once the next inferred frame completes. Never skips two consecutive frames.
     */
    @Synchronized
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
    @Synchronized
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
