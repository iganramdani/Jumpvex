package com.jumpropeai.ui.shared

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.pow

/**
 * Pure-Kotlin, zero-GC render-space pose smoother and airborne kinetic motion trail buffer ([UI-14]).
 *
 * Operates strictly in normalized source-image coordinates (`0f..1f`) so view resizes and
 * Full-Pose <-> Corner-PiP transitions never rubber-band limbs. Supports both frame-rate-independent
 * EMA (`useOneEuro = false`) and adaptive Zero-GC One-Euro filtering (`useOneEuro = true`), plus
 * smoothed `torsoNormalizedZ` depth and Zero-GC sub-frame 60 FPS pose interpolation.
 */
class PoseRenderSmoother(
    private val alpha: Float = 0.58f,
    private val maxGapMs: Long = 250L,
    private val useOneEuro: Boolean = false,
    private val oneEuroMinCutoff: Float = 1.8f,
    private val oneEuroBeta: Float = 14.0f,
    private val oneEuroDCutoff: Float = 1.0f
) {
    companion object {
        private const val REF_DT_MS = 33.333332
        private const val DENORMAL_FLOOR = 1e-12f
        const val TRAIL_CAPACITY = 6
        const val TRAIL_JOINT_COUNT = 4 // L_ANKLE, R_ANKLE, L_WRIST, R_WRIST
        private val LANDMARK_COUNT = BodyLandmark.entries.size
        private val TRAIL_INDICES = intArrayOf(
            BodyLandmark.LEFT_ANKLE.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal,
            BodyLandmark.LEFT_WRIST.ordinal,
            BodyLandmark.RIGHT_WRIST.ordinal
        )

        private fun flushDenormal(v: Float): Float =
            if (!v.isFinite() || abs(v) < DENORMAL_FLOOR) 0f else v

        private fun oneEuroAlpha(dtSec: Float, cutoffHz: Float): Float {
            if (!dtSec.isFinite() || !cutoffHz.isFinite()) return 1.0f
            val safeCutoff = cutoffHz.coerceAtLeast(0.05f)
            val tau = (1.0 / (2.0 * PI * safeCutoff.toDouble())).toFloat()
            val denom = tau + dtSec
            return if (denom.isFinite() && denom > 1e-6f) (dtSec / denom).coerceIn(0.02f, 1.0f) else 1.0f
        }
    }

    val normX = FloatArray(LANDMARK_COUNT)
    val normY = FloatArray(LANDMARK_COUNT)
    val normZ = FloatArray(LANDMARK_COUNT)
    val valid = BooleanArray(LANDMARK_COUNT)

    // Pre-allocated ring buffer for 6-frame airborne kinetic trails (in normalized 0..1 space)
    val trailX = Array(TRAIL_JOINT_COUNT) { FloatArray(TRAIL_CAPACITY) }
    val trailY = Array(TRAIL_JOINT_COUNT) { FloatArray(TRAIL_CAPACITY) }
    val trailValid = Array(TRAIL_JOINT_COUNT) { BooleanArray(TRAIL_CAPACITY) }
    var trailHead: Int = 0
        private set
    var trailCount: Int = 0
        private set

    var lastTimestampMs: Long = Long.MIN_VALUE
        private set
    private var lastAirborne: Boolean = false
    private var lastMirrored: Boolean = false
    private val prevValid = BooleanArray(LANDMARK_COUNT)
    private val rawNormX = FloatArray(LANDMARK_COUNT)
    private val rawNormY = FloatArray(LANDMARK_COUNT)
    private val rawNormZ = FloatArray(LANDMARK_COUNT)
    private val rawValid = BooleanArray(LANDMARK_COUNT)
    private val dxEma = FloatArray(LANDMARK_COUNT)
    private val dyEma = FloatArray(LANDMARK_COUNT)
    private val continuityGuard = KinematicContinuityGuard()

    val swapCorrectionCount: Int
        get() = continuityGuard.swapCorrectionCount

    fun reset() {
        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = false
            prevValid[i] = false
            rawValid[i] = false
            normZ[i] = 0f
            rawNormZ[i] = 0f
            dxEma[i] = 0f
            dyEma[i] = 0f
        }
        continuityGuard.reset()
        clearTrail()
        lastTimestampMs = Long.MIN_VALUE
        lastAirborne = false
        lastMirrored = false
    }

    fun clearTrail() {
        for (j in 0 until TRAIL_JOINT_COUNT) {
            for (k in 0 until TRAIL_CAPACITY) {
                trailValid[j][k] = false
            }
        }
        trailHead = 0
        trailCount = 0
    }

    /**
     * Updates normalized smoothed coordinates, depth (`torsoNormalizedZ`), and airborne trail for [frame].
     *
     * Invariants:
     * 1. Duplicate timestamps (`deltaMs == 0L`) with unchanged mirror state: skips smoothing & trail push.
     * 2. Backward seek (`deltaMs < 0L`), large gap (`deltaMs > maxGapMs`), or mirror toggle: resets state & trail immediately.
     * 3. Joint re-appearance (`prevValid == false -> true`): snaps cleanly without blending stale coords.
     * 4. `isAirborne` transition `true -> false`: clears airborne kinetic trail immediately.
     * 5. Mirroring (`1f - x`) is strictly locked to Live front camera ([isLiveFrontCamera] && `frame.isMirrored`).
     * 6. [KinematicContinuityGuard] prevents sudden Left/Right limb swaps before smoothing.
     */
    fun update(
        frame: PoseFrame,
        minConfidence: Float,
        isAirborne: Boolean,
        isLiveFrontCamera: Boolean = true
    ) {
        if (frame.imageWidth <= 0 || frame.imageHeight <= 0 || frame.landmarks.isEmpty()) {
            reset()
            return
        }

        val effectiveMirrored = SkeletonCoordinateMapper.shouldMirrorX(isLiveFrontCamera, frame.isMirrored)
        val ts = frame.timestampMs
        val isFirst = (lastTimestampMs == Long.MIN_VALUE)
        val mirrorFlipped = !isFirst && (effectiveMirrored != lastMirrored)
        val deltaMs = if (isFirst) 0L else (ts - lastTimestampMs)

        // Invariant 1: Duplicate frame timestamp (same mirror state) -> do not advance filter or push duplicate trail samples
        if (!isFirst && !mirrorFlipped && deltaMs == 0L) {
            if (lastAirborne && !isAirborne) {
                clearTrail()
            }
            lastAirborne = isAirborne
            return
        }

        val hardReset = prepareResetState(isFirst, mirrorFlipped, deltaMs, isAirborne)

        val invW = 1f / frame.imageWidth.toFloat()
        val invH = 1f / frame.imageHeight.toFloat()

        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = false
            rawValid[i] = false
            rawNormZ[i] = 0f
        }

        val landmarks = frame.landmarks
        val entries = BodyLandmark.entries
        for (i in 0 until entries.size) {
            val lm = entries[i]
            val pt = landmarks[lm] ?: continue
            if (pt.confidence < minConfidence || !pt.x.isFinite() || !pt.y.isFinite()) continue
            val rawNx = pt.x * invW
            val rawNy = pt.y * invH
            if (!rawNx.isFinite() || !rawNy.isFinite()) continue
            val idx = lm.ordinal
            rawNormX[idx] = SkeletonCoordinateMapper.mapNormalizedX(rawNx, isLiveFrontCamera, frame.isMirrored)
            rawNormY[idx] = rawNy
            rawNormZ[idx] = if (pt.torsoNormalizedZ.isFinite()) pt.torsoNormalizedZ else 0f
            rawValid[idx] = true
        }

        finishSmoothingPass(ts, deltaMs, hardReset, isAirborne, effectiveMirrored)
    }

    /**
     * [UI-14] Zero-GC sub-frame 60 FPS pose interpolation between [frameA] and [frameB] at [timestampMs].
     * Blends normalized landmark coordinates directly into pre-allocated scratch buffers without allocating
     * any intermediate `PoseFrame` or `Map`.
     */
    fun updateInterpolated(
        frameA: PoseFrame,
        frameB: PoseFrame,
        timestampMs: Long,
        minConfidence: Float,
        isAirborne: Boolean,
        isLiveFrontCamera: Boolean = false
    ) {
        if (frameA.imageWidth <= 0 || frameA.imageHeight <= 0 || frameA.landmarks.isEmpty()) {
            update(frameB, minConfidence, isAirborne, isLiveFrontCamera)
            return
        }
        if (frameB.imageWidth <= 0 || frameB.imageHeight <= 0 || frameB.landmarks.isEmpty() || frameA === frameB) {
            update(frameA, minConfidence, isAirborne, isLiveFrontCamera)
            return
        }

        val spanMs = (frameB.timestampMs - frameA.timestampMs).toFloat()
        val blendT = if (spanMs > 0.5f) {
            ((timestampMs - frameA.timestampMs).toFloat() / spanMs).coerceIn(0f, 1f)
        } else {
            0f
        }

        val mirrorA = SkeletonCoordinateMapper.shouldMirrorX(isLiveFrontCamera, frameA.isMirrored)
        val mirrorB = SkeletonCoordinateMapper.shouldMirrorX(isLiveFrontCamera, frameB.isMirrored)
        if (mirrorA != mirrorB) {
            update(if (blendT <= 0.5f) frameA else frameB, minConfidence, isAirborne, isLiveFrontCamera)
            return
        }
        val effectiveMirrored = mirrorA
        val isFirst = (lastTimestampMs == Long.MIN_VALUE)
        val mirrorFlipped = !isFirst && (effectiveMirrored != lastMirrored)
        val deltaMs = if (isFirst) 0L else (timestampMs - lastTimestampMs)

        if (!isFirst && !mirrorFlipped && deltaMs == 0L) {
            if (lastAirborne && !isAirborne) {
                clearTrail()
            }
            lastAirborne = isAirborne
            return
        }

        val hardReset = prepareResetState(isFirst, mirrorFlipped, deltaMs, isAirborne)

        val invWa = 1f / frameA.imageWidth.toFloat()
        val invHa = 1f / frameA.imageHeight.toFloat()
        val invWb = 1f / frameB.imageWidth.toFloat()
        val invHb = 1f / frameB.imageHeight.toFloat()

        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = false
            rawValid[i] = false
            rawNormZ[i] = 0f
        }

        val lmA = frameA.landmarks
        val lmB = frameB.landmarks
        val entries = BodyLandmark.entries
        for (i in 0 until entries.size) {
            val lm = entries[i]
            val ptA = lmA[lm]?.takeIf { it.confidence >= minConfidence && it.x.isFinite() && it.y.isFinite() }
            val ptB = lmB[lm]?.takeIf { it.confidence >= minConfidence && it.x.isFinite() && it.y.isFinite() }
            val idx = lm.ordinal
            when {
                ptA != null && ptB != null -> {
                    val ax = SkeletonCoordinateMapper.mapNormalizedX(ptA.x * invWa, isLiveFrontCamera, frameA.isMirrored)
                    val ay = ptA.y * invHa
                    val bx = SkeletonCoordinateMapper.mapNormalizedX(ptB.x * invWb, isLiveFrontCamera, frameB.isMirrored)
                    val by = ptB.y * invHb
                    val az = if (ptA.torsoNormalizedZ.isFinite()) ptA.torsoNormalizedZ else 0f
                    val bz = if (ptB.torsoNormalizedZ.isFinite()) ptB.torsoNormalizedZ else 0f
                    val nx = ax + (bx - ax) * blendT
                    val ny = ay + (by - ay) * blendT
                    if (nx.isFinite() && ny.isFinite()) {
                        rawNormX[idx] = nx
                        rawNormY[idx] = ny
                        rawNormZ[idx] = az + (bz - az) * blendT
                        rawValid[idx] = true
                    }
                }
                ptA != null && blendT <= 0.5f -> {
                    val ax = SkeletonCoordinateMapper.mapNormalizedX(ptA.x * invWa, isLiveFrontCamera, frameA.isMirrored)
                    val ay = ptA.y * invHa
                    if (ax.isFinite() && ay.isFinite()) {
                        rawNormX[idx] = ax
                        rawNormY[idx] = ay
                        rawNormZ[idx] = if (ptA.torsoNormalizedZ.isFinite()) ptA.torsoNormalizedZ else 0f
                        rawValid[idx] = true
                    }
                }
                ptB != null && blendT > 0.5f -> {
                    val bx = SkeletonCoordinateMapper.mapNormalizedX(ptB.x * invWb, isLiveFrontCamera, frameB.isMirrored)
                    val by = ptB.y * invHb
                    if (bx.isFinite() && by.isFinite()) {
                        rawNormX[idx] = bx
                        rawNormY[idx] = by
                        rawNormZ[idx] = if (ptB.torsoNormalizedZ.isFinite()) ptB.torsoNormalizedZ else 0f
                        rawValid[idx] = true
                    }
                }
            }
        }

        finishSmoothingPass(timestampMs, deltaMs, hardReset, isAirborne, effectiveMirrored)
    }

    private fun prepareResetState(
        isFirst: Boolean,
        mirrorFlipped: Boolean,
        deltaMs: Long,
        isAirborne: Boolean
    ): Boolean {
        val hardReset = isFirst || mirrorFlipped || deltaMs < 0L || deltaMs > maxGapMs
        if (hardReset) {
            for (i in 0 until LANDMARK_COUNT) {
                prevValid[i] = false
                dxEma[i] = 0f
                dyEma[i] = 0f
            }
            continuityGuard.reset()
            clearTrail()
        }
        if (lastAirborne && !isAirborne) {
            clearTrail()
        }
        return hardReset
    }

    private fun finishSmoothingPass(
        ts: Long,
        deltaMs: Long,
        hardReset: Boolean,
        isAirborne: Boolean,
        effectiveMirrored: Boolean
    ) {
        // Chain-consistent anti limb-swap pass in normalized 0..1 space (zero-GC)
        continuityGuard.filterInPlace(rawNormX, rawNormY, rawValid)

        val safeAlpha = if (alpha.isFinite()) alpha.coerceIn(0f, 1f) else 0.58f
        val safeMinCutoff = if (oneEuroMinCutoff.isFinite()) oneEuroMinCutoff.coerceAtLeast(0.05f) else 1.8f
        val safeBeta = if (oneEuroBeta.isFinite()) oneEuroBeta.coerceAtLeast(0f) else 14.0f
        val safeDCutoff = if (oneEuroDCutoff.isFinite()) oneEuroDCutoff.coerceAtLeast(0.05f) else 1.0f

        val dtSec = if (deltaMs > 0L) (deltaMs.toFloat() / 1000f).coerceIn(0.008f, 0.25f) else (1f / 30f)
        val dAlpha = if (useOneEuro) oneEuroAlpha(dtSec, safeDCutoff) else 0f

        // Frame-rate independent EMA decay anchored to 30 FPS (33.33 ms)
        val effectiveEmaAlpha = when {
            safeAlpha >= 0.999f || safeAlpha <= 0f || hardReset || deltaMs <= 0L -> safeAlpha
            else -> (1.0 - (1.0 - safeAlpha.toDouble()).pow(deltaMs.toDouble() / REF_DT_MS))
                .toFloat()
                .coerceIn(0.05f, 1.0f)
        }

        for (idx in 0 until LANDMARK_COUNT) {
            if (!rawValid[idx]) continue
            val nx = rawNormX[idx]
            val ny = rawNormY[idx]
            val nz = rawNormZ[idx]
            // Invariant 3: Snap immediately on first frame or recovery from confidence dropout
            if (
                hardReset ||
                !prevValid[idx] ||
                !normX[idx].isFinite() ||
                !normY[idx].isFinite() ||
                !normZ[idx].isFinite()
            ) {
                normX[idx] = nx
                normY[idx] = ny
                normZ[idx] = nz
                dxEma[idx] = 0f
                dyEma[idx] = 0f
            } else if (useOneEuro) {
                val rawVx = (nx - normX[idx]) / dtSec
                val rawVy = (ny - normY[idx]) / dtSec
                val edx = flushDenormal(dxEma[idx] + dAlpha * (rawVx - dxEma[idx]))
                val edy = flushDenormal(dyEma[idx] + dAlpha * (rawVy - dyEma[idx]))
                dxEma[idx] = edx
                dyEma[idx] = edy
                val cutoffX = safeMinCutoff + safeBeta * abs(edx)
                val cutoffY = safeMinCutoff + safeBeta * abs(edy)
                val aX = oneEuroAlpha(dtSec, cutoffX)
                val aY = oneEuroAlpha(dtSec, cutoffY)
                normX[idx] = flushDenormal(normX[idx] + aX * (nx - normX[idx]))
                normY[idx] = flushDenormal(normY[idx] + aY * (ny - normY[idx]))
                normZ[idx] = flushDenormal(normZ[idx] + 0.35f * (nz - normZ[idx]))
            } else {
                normX[idx] = normX[idx] + effectiveEmaAlpha * (nx - normX[idx])
                normY[idx] = normY[idx] + effectiveEmaAlpha * (ny - normY[idx])
                normZ[idx] = normZ[idx] + effectiveEmaAlpha * (nz - normZ[idx])
            }
            valid[idx] = true
        }

        for (i in 0 until LANDMARK_COUNT) {
            prevValid[i] = valid[i]
        }

        // Push airborne kinetic trail points into pre-allocated ring buffer
        if (isAirborne) {
            for (j in 0 until TRAIL_JOINT_COUNT) {
                val lmIdx = TRAIL_INDICES[j]
                if (valid[lmIdx]) {
                    trailX[j][trailHead] = normX[lmIdx]
                    trailY[j][trailHead] = normY[lmIdx]
                    trailValid[j][trailHead] = true
                } else {
                    trailValid[j][trailHead] = false
                }
            }
            trailHead = (trailHead + 1) % TRAIL_CAPACITY
            if (trailCount < TRAIL_CAPACITY) trailCount++
        }

        lastTimestampMs = ts
        lastAirborne = isAirborne
        lastMirrored = effectiveMirrored
    }
}
