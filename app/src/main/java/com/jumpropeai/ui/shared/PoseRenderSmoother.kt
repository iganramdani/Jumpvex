package com.jumpropeai.ui.shared

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import kotlin.math.pow

/**
 * Pure-Kotlin, zero-GC render-space pose smoother and airborne kinetic motion trail buffer.
 *
 * Operates strictly in normalized source-image coordinates (`0f..1f`) so view resizes and
 * Full-Pose <-> Corner-PiP transitions never rubber-band limbs. Contains zero `android.graphics.*`
 * dependencies so all invariants are directly verifiable under JVM JUnit 4 unit tests.
 */
class PoseRenderSmoother(
    private val alpha: Float = 0.58f,
    private val maxGapMs: Long = 250L
) {
    companion object {
        private const val REF_DT_MS = 33.333332
        const val TRAIL_CAPACITY = 6
        const val TRAIL_JOINT_COUNT = 4 // L_ANKLE, R_ANKLE, L_WRIST, R_WRIST
        private val LANDMARK_COUNT = BodyLandmark.entries.size
        private val TRAIL_INDICES = intArrayOf(
            BodyLandmark.LEFT_ANKLE.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal,
            BodyLandmark.LEFT_WRIST.ordinal,
            BodyLandmark.RIGHT_WRIST.ordinal
        )
    }

    val normX = FloatArray(LANDMARK_COUNT)
    val normY = FloatArray(LANDMARK_COUNT)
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
    private val rawValid = BooleanArray(LANDMARK_COUNT)
    private val continuityGuard = KinematicContinuityGuard()

    val swapCorrectionCount: Int
        get() = continuityGuard.swapCorrectionCount

    fun reset() {
        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = false
            prevValid[i] = false
            rawValid[i] = false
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
     * Updates normalized smoothed coordinates and airborne trail for [frame].
     *
     * Invariants:
     * 1. Duplicate timestamps (`deltaMs == 0L`) with unchanged mirror state: skips EMA & trail push.
     * 2. Backward seek (`deltaMs < 0L`), large gap (`deltaMs > maxGapMs`), or mirror toggle: resets state & trail immediately.
     * 3. Joint re-appearance (`prevValid == false -> true`): snaps cleanly without blending stale coords.
     * 4. `isAirborne` transition `true -> false`: clears airborne kinetic trail immediately.
     * 5. Mirroring (`1f - x`) is strictly locked to Live front camera ([isLiveFrontCamera] && `frame.isMirrored`).
     * 6. [KinematicContinuityGuard] prevents sudden Left/Right limb swaps before EMA smoothing.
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

        // Invariant 1: Duplicate frame timestamp (same mirror state) -> do not advance EMA or push duplicate trail samples
        if (!isFirst && !mirrorFlipped && deltaMs == 0L) {
            if (lastAirborne && !isAirborne) {
                clearTrail()
            }
            lastAirborne = isAirborne
            return
        }

        // Invariant 2: Backward seek, large temporal gap, or front/back camera mirror flip -> full reset
        val hardReset = isFirst || mirrorFlipped || deltaMs < 0L || deltaMs > maxGapMs
        if (hardReset) {
            for (i in 0 until LANDMARK_COUNT) {
                prevValid[i] = false
            }
            continuityGuard.reset()
            clearTrail()
        }

        // Invariant 4: Clear airborne trail on landing transition
        if (lastAirborne && !isAirborne) {
            clearTrail()
        }

        val invW = 1f / frame.imageWidth.toFloat()
        val invH = 1f / frame.imageHeight.toFloat()

        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = false
            rawValid[i] = false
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
            rawValid[idx] = true
        }

        // Anti limb-swap pass in normalized 0..1 space (zero-GC)
        continuityGuard.filterInPlace(rawNormX, rawNormY, rawValid)

        // Frame-rate independent EMA decay anchored to 30 FPS (33.33 ms)
        val effectiveAlpha = when {
            alpha >= 0.999f || alpha <= 0f || hardReset || deltaMs <= 0L -> alpha
            else -> (1.0 - (1.0 - alpha.toDouble()).pow(deltaMs.toDouble() / REF_DT_MS))
                .toFloat()
                .coerceIn(0.05f, 1.0f)
        }

        for (idx in 0 until LANDMARK_COUNT) {
            if (!rawValid[idx]) continue
            val nx = rawNormX[idx]
            val ny = rawNormY[idx]
            // Invariant 3: Snap immediately on first frame or recovery from confidence dropout
            if (hardReset || !prevValid[idx] || !normX[idx].isFinite() || !normY[idx].isFinite()) {
                normX[idx] = nx
                normY[idx] = ny
            } else {
                normX[idx] = normX[idx] + effectiveAlpha * (nx - normX[idx])
                normY[idx] = normY[idx] + effectiveAlpha * (ny - normY[idx])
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
