package com.jumpropeai.ui.shared

import com.jumpropeai.ai.BodyLandmark
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Jumpvex Engine v20 ([UI-07] / [UI-14]) — Pure-Kotlin, zero-GC coordinate mapping, mirroring lock,
 * Top-Right Corner PiP layout, and 14-point Core Kinetic Chain specification.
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

    /** Halpe26 extended left-side detail landmark ordinals (eye, ear, heel, big toe, small toe). */
    val HALPE26_LEFT_DETAIL_INDICES: IntArray = intArrayOf(
        BodyLandmark.LEFT_EYE.ordinal,
        BodyLandmark.LEFT_EAR.ordinal,
        BodyLandmark.LEFT_HEEL.ordinal,
        BodyLandmark.LEFT_BIG_TOE.ordinal,
        BodyLandmark.LEFT_SMALL_TOE.ordinal
    )

    /** Halpe26 extended right-side detail landmark ordinals (eye, ear, heel, big toe, small toe). */
    val HALPE26_RIGHT_DETAIL_INDICES: IntArray = intArrayOf(
        BodyLandmark.RIGHT_EYE.ordinal,
        BodyLandmark.RIGHT_EAR.ordinal,
        BodyLandmark.RIGHT_HEEL.ordinal,
        BodyLandmark.RIGHT_BIG_TOE.ordinal,
        BodyLandmark.RIGHT_SMALL_TOE.ordinal
    )

    /** Halpe26 midline landmark ordinals (head, nose, neck, hip center). */
    val HALPE26_CENTER_INDICES: IntArray = intArrayOf(
        BodyLandmark.HEAD.ordinal,
        BodyLandmark.NOSE.ordinal,
        BodyLandmark.NECK.ordinal,
        BodyLandmark.HIP_CENTER.ordinal
    )

    /** Color-coding constants for [UI-07]: Left (#2EE59D), Right (#38BDF8), Asymmetry/Trip Alert (#FF3B5C). */
    const val LEFT_LIMB_COLOR: Int = 0xFF2EE59D.toInt()
    const val RIGHT_LIMB_COLOR: Int = 0xFF38BDF8.toInt()
    const val ALERT_ASYMMETRY_TRIP_COLOR: Int = 0xFFFF3B5C.toInt()

    /** 50% opacity for 3D Hologram Bot avatar rendering (`128 / 255`). */
    const val HOLOGRAM_AVATAR_OPACITY: Float = 0.50f
    const val HOLOGRAM_AVATAR_ALPHA: Int = 128

    // Output indices for computeTransform(outTransform: FloatArray)
    const val IDX_SCALE = 0
    const val IDX_SCALED_WIDTH = 1
    const val IDX_SCALED_HEIGHT = 2
    const val IDX_OFFSET_X = 3
    const val IDX_OFFSET_Y = 4
    const val TRANSFORM_ARRAY_SIZE = 5

    // Output indices for computeTopRightCornerPipRect(outRect: FloatArray)
    const val PIP_LEFT = 0
    const val PIP_TOP = 1
    const val PIP_RIGHT = 2
    const val PIP_BOTTOM = 3
    const val PIP_RECT_ARRAY_SIZE = 4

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
        if (
            imageWidth <= 0 ||
            imageHeight <= 0 ||
            !destLeft.isFinite() ||
            !destTop.isFinite() ||
            !destWidth.isFinite() ||
            !destHeight.isFinite() ||
            destWidth <= 0f ||
            destHeight <= 0f
        ) {
            outTransform[IDX_SCALE] = 0f
            outTransform[IDX_SCALED_WIDTH] = 0f
            outTransform[IDX_SCALED_HEIGHT] = 0f
            outTransform[IDX_OFFSET_X] = if (destLeft.isFinite()) destLeft else 0f
            outTransform[IDX_OFFSET_Y] = if (destTop.isFinite()) destTop else 0f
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

    /**
     * [UI-14] Shared Zero-GC Top-Right Corner Skeleton PiP layout for 1:1 parity between
     * `ShareCardDialog` preview (`WorkoutCardRenderer`) and Media3 MP4 export (`VideoWatermarkExporter`).
     *
     * Anchors the transparent skeleton box cleanly in the top-right corner, aligned with
     * [marginTop] and [marginRight], leaving the top-left `JV JUMPVEX` pill and bottom HUD deck
     * completely unobstructed.
     *
     * Writes `[left, top, right, bottom]` into [outRect] (size >= 4).
     */
    fun computeTopRightCornerPipRect(
        canvasWidth: Float,
        canvasHeight: Float,
        marginRight: Float,
        marginTop: Float,
        outRect: FloatArray
    ): Boolean {
        if (
            outRect.size < PIP_RECT_ARRAY_SIZE ||
            !canvasWidth.isFinite() ||
            !canvasHeight.isFinite() ||
            !marginRight.isFinite() ||
            !marginTop.isFinite() ||
            canvasWidth <= 1f ||
            canvasHeight <= 1f
        ) return false
        val edgePad = min(8f, min(canvasWidth, canvasHeight) * 0.10f)
        val maxRightMargin = (canvasWidth * 0.20f).coerceAtLeast(0f)
        val maxTopMargin = (canvasHeight * 0.25f).coerceAtLeast(0f)
        val safeRightMargin = marginRight.coerceIn(min(edgePad, maxRightMargin), maxRightMargin)
        val safeTopMargin = marginTop.coerceIn(min(edgePad, maxTopMargin), maxTopMargin)
        val maxPipW = (canvasWidth * 0.30f).coerceAtLeast(1f)
        val minPipW = min(maxPipW, 96f)
        val pipW = (canvasWidth * 0.24f).coerceIn(minPipW, maxPipW)
        val maxPipH = (canvasHeight * 0.34f).coerceAtLeast(min(32f, (canvasHeight - edgePad * 2f).coerceAtLeast(1f)))
        val pipH = (pipW * 1.40f).coerceAtMost(maxPipH)
        val right = (canvasWidth - safeRightMargin).coerceAtLeast(min(canvasWidth, pipW + edgePad))
        val left = (right - pipW).coerceAtLeast(edgePad)
        val top = safeTopMargin
        val bottom = (top + pipH).coerceAtMost((canvasHeight - edgePad).coerceAtLeast(top))
        outRect[PIP_LEFT] = left
        outRect[PIP_TOP] = top
        outRect[PIP_RIGHT] = right
        outRect[PIP_BOTTOM] = bottom
        return bottom > top && right > left
    }
}

/**
 * Jumpvex Engine v20 ([UI-07] / [UI-14]) — Zero-GC Chain-Consistent Kinematic Continuity Guard
 * (Anti Limb-Swap).
 *
 * Evaluates Left/Right pairs in parent-to-child anatomical chain order:
 * - Arm chain: Shoulder -> Elbow -> Wrist
 * - Leg/Foot chain: Hip -> Knee -> Ankle -> Heel / Foot Index / BigToe / SmallToe
 *
 * Combines frame-to-frame kinematic displacement with parent-bone length energy so crossed
 * forearms during criss-cross or crossed "X" feet are resolved cleanly as whole chains rather
 * than independent per-joint flips.
 */
class KinematicContinuityGuard(
    private val minJumpThreshold: Float = 0.06f,
    private val swapRatioThreshold: Float = 0.65f,
    private val boneEnergyWeight: Float = 0.55f
) {
    companion object {
        private val LANDMARK_COUNT = BodyLandmark.entries.size

        // Parent-to-child anatomical chain order (index 0..9)
        private val LEFT_PAIR_INDICES = intArrayOf(
            BodyLandmark.LEFT_SHOULDER.ordinal,
            BodyLandmark.LEFT_ELBOW.ordinal,
            BodyLandmark.LEFT_WRIST.ordinal,
            BodyLandmark.LEFT_HIP.ordinal,
            BodyLandmark.LEFT_KNEE.ordinal,
            BodyLandmark.LEFT_ANKLE.ordinal,
            BodyLandmark.LEFT_HEEL.ordinal,
            BodyLandmark.LEFT_FOOT_INDEX.ordinal,
            BodyLandmark.LEFT_BIG_TOE.ordinal,
            BodyLandmark.LEFT_SMALL_TOE.ordinal
        )

        private val RIGHT_PAIR_INDICES = intArrayOf(
            BodyLandmark.RIGHT_SHOULDER.ordinal,
            BodyLandmark.RIGHT_ELBOW.ordinal,
            BodyLandmark.RIGHT_WRIST.ordinal,
            BodyLandmark.RIGHT_HIP.ordinal,
            BodyLandmark.RIGHT_KNEE.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal,
            BodyLandmark.RIGHT_HEEL.ordinal,
            BodyLandmark.RIGHT_FOOT_INDEX.ordinal,
            BodyLandmark.RIGHT_BIG_TOE.ordinal,
            BodyLandmark.RIGHT_SMALL_TOE.ordinal
        )

        // Parent pair index in LEFT/RIGHT_PAIR_INDICES (-1 for chain roots: Shoulder, Hip)
        private val PARENT_PAIR_INDEX = intArrayOf(
            -1, // 0: Shoulder (root)
            0,  // 1: Elbow -> Shoulder
            1,  // 2: Wrist -> Elbow
            -1, // 3: Hip (root)
            3,  // 4: Knee -> Hip
            4,  // 5: Ankle -> Knee
            5,  // 6: Heel -> Ankle
            5,  // 7: Foot Index -> Ankle
            5,  // 8: BigToe -> Ankle
            5   // 9: SmallToe -> Ankle
        )
    }

    private val prevX = FloatArray(LANDMARK_COUNT)
    private val prevY = FloatArray(LANDMARK_COUNT)
    private val prevValid = BooleanArray(LANDMARK_COUNT)
    private val emaBoneLen = FloatArray(LEFT_PAIR_INDICES.size)
    private val hasBoneLen = BooleanArray(LEFT_PAIR_INDICES.size)
    private var peakShoulderSpan = 0f
    private var peakHipSpan = 0f

    var swapCorrectionCount: Int = 0
        private set

    fun reset() {
        for (i in 0 until LANDMARK_COUNT) {
            prevValid[i] = false
        }
        for (p in 0 until LEFT_PAIR_INDICES.size) {
            emaBoneLen[p] = 0f
            hasBoneLen[p] = false
        }
        peakShoulderSpan = 0f
        peakHipSpan = 0f
        swapCorrectionCount = 0
    }

    /**
     * Inspects in-place normalized coordinates [rawX], [rawY], and [valid] for the current frame.
     * Evaluates each pair in parent-to-child chain order, combining displacement continuity with
     * parent-bone length consistency to prevent diagonal arm stretch and crossed "X" shoes.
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

        // Detect near-profile (90/270 deg) frames during 360 spins using shoulder/hip 2D span narrowing.
        // Suppressing per-pair L/R swaps in profile prevents half-body twists.
        val lsIdx = LEFT_PAIR_INDICES[0]
        val rsIdx = RIGHT_PAIR_INDICES[0]
        val lhIdx = LEFT_PAIR_INDICES[3]
        val rhIdx = RIGHT_PAIR_INDICES[3]
        var inProfileTurn = false
        if (valid[lsIdx] && valid[rsIdx]) {
            val shSpan = abs(rawX[lsIdx] - rawX[rsIdx])
            if (shSpan.isFinite() && shSpan > 0.01f) {
                if (shSpan > peakShoulderSpan) {
                    peakShoulderSpan = shSpan
                } else {
                    peakShoulderSpan = peakShoulderSpan * 0.999f + shSpan * 0.001f
                }
                if (peakShoulderSpan > 0.06f && shSpan < peakShoulderSpan * 0.45f) {
                    inProfileTurn = true
                }
            }
        }
        if (!inProfileTurn && valid[lhIdx] && valid[rhIdx]) {
            val hipSpan = abs(rawX[lhIdx] - rawX[rhIdx])
            if (hipSpan.isFinite() && hipSpan > 0.01f) {
                if (hipSpan > peakHipSpan) {
                    peakHipSpan = hipSpan
                } else {
                    peakHipSpan = peakHipSpan * 0.999f + hipSpan * 0.001f
                }
                if (peakHipSpan > 0.05f && hipSpan < peakHipSpan * 0.45f) {
                    inProfileTurn = true
                }
            }
        }

        for (p in 0 until pairCount) {
            val l = LEFT_PAIR_INDICES[p]
            val r = RIGHT_PAIR_INDICES[p]
            if (valid[l] && valid[r] && prevValid[l] && prevValid[r]) {
                val dDirect = hypot((rawX[l] - prevX[l]).toDouble(), (rawY[l] - prevY[l]).toDouble()).toFloat() +
                    hypot((rawX[r] - prevX[r]).toDouble(), (rawY[r] - prevY[r]).toDouble()).toFloat()
                val dSwapped = hypot((rawX[r] - prevX[l]).toDouble(), (rawY[r] - prevY[l]).toDouble()).toFloat() +
                    hypot((rawX[l] - prevX[r]).toDouble(), (rawY[l] - prevY[r]).toDouble()).toFloat()

                // Chain-consistent parent-bone length energy (zero when parent is unavailable or root)
                var boneDirect = 0f
                var boneSwapped = 0f
                val parentPair = PARENT_PAIR_INDEX[p]
                if (parentPair >= 0 && hasBoneLen[p]) {
                    val pl = LEFT_PAIR_INDICES[parentPair]
                    val pr = RIGHT_PAIR_INDICES[parentPair]
                    if (valid[pl] && valid[pr]) {
                        val refLen = emaBoneLen[p]
                        val lenDirectL = hypot((rawX[l] - rawX[pl]).toDouble(), (rawY[l] - rawY[pl]).toDouble()).toFloat()
                        val lenDirectR = hypot((rawX[r] - rawX[pr]).toDouble(), (rawY[r] - rawY[pr]).toDouble()).toFloat()
                        val lenSwapL = hypot((rawX[r] - rawX[pl]).toDouble(), (rawY[r] - rawY[pl]).toDouble()).toFloat()
                        val lenSwapR = hypot((rawX[l] - rawX[pr]).toDouble(), (rawY[l] - rawY[pr]).toDouble()).toFloat()
                        boneDirect = abs(lenDirectL - refLen) + abs(lenDirectR - refLen)
                        boneSwapped = abs(lenSwapL - refLen) + abs(lenSwapR - refLen)
                    }
                }

                val costDirect = dDirect + boneEnergyWeight * boneDirect
                val costSwapped = dSwapped + boneEnergyWeight * boneSwapped

                if (
                    !inProfileTurn &&
                    costDirect.isFinite() &&
                    costSwapped.isFinite() &&
                    costDirect > minJumpThreshold &&
                    costSwapped < costDirect * swapRatioThreshold
                ) {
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

            // Update online calibrated parent-bone length (EMA) after chain-consistent resolution
            val parentPair = PARENT_PAIR_INDEX[p]
            if (parentPair >= 0) {
                val pl = LEFT_PAIR_INDICES[parentPair]
                val pr = RIGHT_PAIR_INDICES[parentPair]
                if (valid[l] && valid[r] && valid[pl] && valid[pr]) {
                    val lenL = hypot((rawX[l] - rawX[pl]).toDouble(), (rawY[l] - rawY[pl]).toDouble()).toFloat()
                    val lenR = hypot((rawX[r] - rawX[pr]).toDouble(), (rawY[r] - rawY[pr]).toDouble()).toFloat()
                    val meanLen = (lenL + lenR) * 0.5f
                    if (meanLen.isFinite() && meanLen > 0.005f && meanLen < 0.65f) {
                        emaBoneLen[p] = if (!hasBoneLen[p]) meanLen else emaBoneLen[p] * 0.85f + meanLen * 0.15f
                        hasBoneLen[p] = true
                    }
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
