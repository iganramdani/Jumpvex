package com.jumpropeai.ui.shared

import com.jumpropeai.ai.BodyLandmark
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Jumpvex Engine v19 ([UI-07]) — Pure-Kotlin, zero-GC coordinate mapping, mirroring lock,
 * and 14-point Core Kinetic Chain specification.
 *
 * - Core kinetic chain: 14 landmarks (shoulders, elbows, wrists, hips, knees, ankles, foot indices).
 *   Excludes face (`NOSE`) and finger landmarks.
 * - Mirroring lock: `1f - x` is applied strictly for Live front-camera frames only.
 *   Recorded video (Video Studio), rear camera, and export frames are never mirrored.
 * - `ContentScale.Fit` offset calculation writes `[scale, scaledW, scaledH, offsetX, offsetY]`
 *   into a caller-owned pre-allocated `FloatArray(5)` with zero per-frame allocations.
 */
object SkeletonCoordinateMapper {

    /** 14 core kinetic chain landmark ordinals (no face/nose, no fingers). */
    val CORE_CHAIN_INDICES: IntArray = intArrayOf(
        BodyLandmark.LEFT_SHOULDER.ordinal,
        BodyLandmark.RIGHT_SHOULDER.ordinal,
        BodyLandmark.LEFT_ELBOW.ordinal,
        BodyLandmark.RIGHT_ELBOW.ordinal,
        BodyLandmark.LEFT_WRIST.ordinal,
        BodyLandmark.RIGHT_WRIST.ordinal,
        BodyLandmark.LEFT_HIP.ordinal,
        BodyLandmark.RIGHT_HIP.ordinal,
        BodyLandmark.LEFT_KNEE.ordinal,
        BodyLandmark.RIGHT_KNEE.ordinal,
        BodyLandmark.LEFT_ANKLE.ordinal,
        BodyLandmark.RIGHT_ANKLE.ordinal,
        BodyLandmark.LEFT_FOOT_INDEX.ordinal,
        BodyLandmark.RIGHT_FOOT_INDEX.ordinal
    )

    /** Fast O(1) lookup table for whether a [BodyLandmark] ordinal belongs to the 14-point core chain. */
    val IS_CORE_CHAIN: BooleanArray = BooleanArray(BodyLandmark.entries.size).also { table ->
        for (idx in CORE_CHAIN_INDICES) {
            table[idx] = true
        }
    }

    /** Color-coding constants for [UI-07]: Left (#2EE59D), Right (#38BDF8), Asymmetry/Trip Alert (#FF3B5C). */
    const val LEFT_LIMB_COLOR: Int = 0xFF2EE59D.toInt()
    const val RIGHT_LIMB_COLOR: Int = 0xFF38BDF8.toInt()
    const val ALERT_ASYMMETRY_TRIP_COLOR: Int = 0xFFFF3B5C.toInt()

    /** 50% opacity for 3D Hologram Bot avatar rendering (`128 / 255`). */
    const val HOLOGRAM_AVATAR_OPACITY: Float = 0.50f
    const val HOLOGRAM_AVATAR_ALPHA: Int = 128

    // Output indices for computeContentScaleFitTransform(outTransform: FloatArray)
    const val IDX_SCALE = 0
    const val IDX_SCALED_WIDTH = 1
    const val IDX_SCALED_HEIGHT = 2
    const val IDX_OFFSET_X = 3
    const val IDX_OFFSET_Y = 4
    const val TRANSFORM_ARRAY_SIZE = 5

    /**
     * Mirroring lock: `1f - x` is enabled ONLY when BOTH [isLiveFrontCamera] and [frameIsMirrored]
     * are true. Video Studio playback, rear camera, and MP4 export must never mirror.
     */
    fun shouldMirrorX(isLiveFrontCamera: Boolean, frameIsMirrored: Boolean): Boolean =
        isLiveFrontCamera && frameIsMirrored

    /**
     * Maps a normalized X coordinate (`0f..1f`) applying the Live front-camera mirroring lock.
     */
    fun mapNormalizedX(
        rawNormX: Float,
        isLiveFrontCamera: Boolean,
        frameIsMirrored: Boolean
    ): Float = if (shouldMirrorX(isLiveFrontCamera, frameIsMirrored)) {
        1f - rawNormX
    } else {
        rawNormX
    }

    /**
     * Zero-GC `ContentScale.Fit` (or Fill when [fitCenter] is false) transform calculation.
     * Writes `[scale, scaledWidth, scaledHeight, offsetX, offsetY]` into [outTransform] (size >= 5).
     */
    fun computeTransform(
        imageWidth: Int,
        imageHeight: Int,
        destLeft: Float,
        destTop: Float,
        destWidth: Float,
        destHeight: Float,
        fitCenter: Boolean = true,
        outTransform: FloatArray
    ): Boolean {
        if (outTransform.size < TRANSFORM_ARRAY_SIZE) return false
        if (imageWidth <= 0 || imageHeight <= 0 || destWidth <= 0f || destHeight <= 0f) {
            outTransform[IDX_SCALE] = 0f
            outTransform[IDX_SCALED_WIDTH] = 0f
            outTransform[IDX_SCALED_HEIGHT] = 0f
            outTransform[IDX_OFFSET_X] = destLeft
            outTransform[IDX_OFFSET_Y] = destTop
            return false
        }
        val scaleX = destWidth / imageWidth.toFloat()
        val scaleY = destHeight / imageHeight.toFloat()
        val scale = if (fitCenter) min(scaleX, scaleY) else max(scaleX, scaleY)
        val scaledW = imageWidth * scale
        val scaledH = imageHeight * scale
        outTransform[IDX_SCALE] = scale
        outTransform[IDX_SCALED_WIDTH] = scaledW
        outTransform[IDX_SCALED_HEIGHT] = scaledH
        outTransform[IDX_OFFSET_X] = destLeft + (destWidth - scaledW) * 0.5f
        outTransform[IDX_OFFSET_Y] = destTop + (destHeight - scaledH) * 0.5f
        return true
    }
}

/**
 * Jumpvex Engine v19 ([UI-07]) — Zero-GC Kinematic Continuity Guard (Anti Limb-Swap).
 *
 * Detects and corrects sudden left/right landmark swaps caused by pose-detector crossing or
 * occlusion (e.g. criss-cross, side-profile, high-cadence double-unders) by comparing direct
 * vs. swapped displacement against the previous valid frame in normalized `0f..1f` space.
 */
class KinematicContinuityGuard(
    private val minJumpThreshold: Float = 0.06f,
    private val swapRatioThreshold: Float = 0.65f
) {
    companion object {
        private val LANDMARK_COUNT = BodyLandmark.entries.size

        // Symmetric Left/Right pairs in the 14-point core kinetic chain
        private val LEFT_PAIR_INDICES = intArrayOf(
            BodyLandmark.LEFT_SHOULDER.ordinal,
            BodyLandmark.LEFT_ELBOW.ordinal,
            BodyLandmark.LEFT_WRIST.ordinal,
            BodyLandmark.LEFT_HIP.ordinal,
            BodyLandmark.LEFT_KNEE.ordinal,
            BodyLandmark.LEFT_ANKLE.ordinal,
            BodyLandmark.LEFT_HEEL.ordinal,
            BodyLandmark.LEFT_FOOT_INDEX.ordinal
        )

        private val RIGHT_PAIR_INDICES = intArrayOf(
            BodyLandmark.RIGHT_SHOULDER.ordinal,
            BodyLandmark.RIGHT_ELBOW.ordinal,
            BodyLandmark.RIGHT_WRIST.ordinal,
            BodyLandmark.RIGHT_HIP.ordinal,
            BodyLandmark.RIGHT_KNEE.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal,
            BodyLandmark.RIGHT_HEEL.ordinal,
            BodyLandmark.RIGHT_FOOT_INDEX.ordinal
        )
    }

    private val prevX = FloatArray(LANDMARK_COUNT)
    private val prevY = FloatArray(LANDMARK_COUNT)
    private val prevValid = BooleanArray(LANDMARK_COUNT)

    var swapCorrectionCount: Int = 0
        private set

    fun reset() {
        for (i in 0 until LANDMARK_COUNT) {
            prevValid[i] = false
        }
        swapCorrectionCount = 0
    }

    /**
     * Inspects in-place normalized coordinates [rawX], [rawY], and [valid] for the current frame.
     * If a symmetric Left/Right limb pair exhibits a sudden swap relative to the previous frame,
     * swaps their coordinates back in-place to preserve kinematic continuity, then updates history.
     *
     * @return number of Left/Right pairs corrected in this frame.
     */
    fun filterInPlace(
        rawX: FloatArray,
        rawY: FloatArray,
        valid: BooleanArray
    ): Int {
        for (i in 0 until LANDMARK_COUNT) {
            if (valid[i] && (!rawX[i].isFinite() || !rawY[i].isFinite())) {
                valid[i] = false
            }
        }
        var correctedThisFrame = 0
        val pairCount = LEFT_PAIR_INDICES.size

        for (p in 0 until pairCount) {
            val l = LEFT_PAIR_INDICES[p]
            val r = RIGHT_PAIR_INDICES[p]
            if (valid[l] && valid[r] && prevValid[l] && prevValid[r]) {
                val dDirect = hypot((rawX[l] - prevX[l]).toDouble(), (rawY[l] - prevY[l]).toDouble()).toFloat() +
                    hypot((rawX[r] - prevX[r]).toDouble(), (rawY[r] - prevY[r]).toDouble()).toFloat()
                val dSwapped = hypot((rawX[r] - prevX[l]).toDouble(), (rawY[r] - prevY[l]).toDouble()).toFloat() +
                    hypot((rawX[l] - prevX[r]).toDouble(), (rawY[l] - prevY[r]).toDouble()).toFloat()

                if (dDirect.isFinite() && dSwapped.isFinite() && dDirect > minJumpThreshold && dSwapped < dDirect * swapRatioThreshold) {
                    val tmpX = rawX[l]
                    val tmpY = rawY[l]
                    rawX[l] = rawX[r]
                    rawY[l] = rawY[r]
                    rawX[r] = tmpX
                    rawY[r] = tmpY
                    correctedThisFrame++
                    swapCorrectionCount++
                }
            }
        }

        for (i in 0 until LANDMARK_COUNT) {
            if (valid[i]) {
                prevX[i] = rawX[i]
                prevY[i] = rawY[i]
                prevValid[i] = true
            } else {
                prevValid[i] = false
            }
        }

        return correctedThisFrame
    }
}
