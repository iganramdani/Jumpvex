package com.jumpropeai.ui.shared

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame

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

    fun reset() {
        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = false
            prevValid[i] = false
        }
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
     */
    fun update(frame: PoseFrame, minConfidence: Float, isAirborne: Boolean) {
        if (frame.imageWidth <= 0 || frame.imageHeight <= 0 || frame.landmarks.isEmpty()) {
            reset()
            return
        }

        val ts = frame.timestampMs
        val isFirst = (lastTimestampMs == Long.MIN_VALUE)
        val mirrorFlipped = !isFirst && (frame.isMirrored != lastMirrored)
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
        }

        val landmarks = frame.landmarks
        val entries = BodyLandmark.entries
        for (i in 0 until entries.size) {
            val lm = entries[i]
            val pt = landmarks[lm] ?: continue
            if (pt.confidence < minConfidence) continue
            val idx = lm.ordinal
            val rawX = if (frame.isMirrored) frame.imageWidth - pt.x else pt.x
            val nx = rawX * invW
            val ny = pt.y * invH

            // Invariant 3: Snap immediately on first frame or recovery from confidence dropout
            if (hardReset || !prevValid[idx]) {
                normX[idx] = nx
                normY[idx] = ny
            } else {
                normX[idx] = normX[idx] + alpha * (nx - normX[idx])
                normY[idx] = normY[idx] + alpha * (ny - normY[idx])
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
        lastMirrored = frame.isMirrored
    }
}
