package com.jumpropeai.ai.pose

import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import java.util.EnumMap
import kotlin.math.abs
import kotlin.math.max

/**
 * Canonical 17-landmark MediaPipe -> Jumpvex PoseFrame mapper.
 *
 * When ImageProcessingOptions.setRotationDegrees(rotationDegrees) is used with an unrotated
 * input Bitmap, MediaPipe projects returned normalized landmarks back into the unrotated input
 * coordinate space. rotateNormalizedToUpright projects them into upright (effW, effH) space.
 */
object MediaPipeLandmarkMapper {

    val MEDIAPIPE_LANDMARK_INDICES: Array<Pair<Int, BodyLandmark>> = arrayOf(
        0 to BodyLandmark.NOSE,
        11 to BodyLandmark.LEFT_SHOULDER,
        12 to BodyLandmark.RIGHT_SHOULDER,
        13 to BodyLandmark.LEFT_ELBOW,
        14 to BodyLandmark.RIGHT_ELBOW,
        15 to BodyLandmark.LEFT_WRIST,
        16 to BodyLandmark.RIGHT_WRIST,
        23 to BodyLandmark.LEFT_HIP,
        24 to BodyLandmark.RIGHT_HIP,
        25 to BodyLandmark.LEFT_KNEE,
        26 to BodyLandmark.RIGHT_KNEE,
        27 to BodyLandmark.LEFT_ANKLE,
        28 to BodyLandmark.RIGHT_ANKLE,
        29 to BodyLandmark.LEFT_HEEL,
        30 to BodyLandmark.RIGHT_HEEL,
        31 to BodyLandmark.LEFT_FOOT_INDEX,
        32 to BodyLandmark.RIGHT_FOOT_INDEX
    )

    /**
     * Projects unrotated normalized (rawX, rawY) into upright normalized (nx, ny) for clockwise
     * image rotation rotationDegrees in {0, 90, 180, 270}.
     */
    fun rotateNormalizedToUpright(rawX: Float, rawY: Float, rotationDegrees: Int): Pair<Float, Float> {
        val normRot = ((rotationDegrees % 360) + 360) % 360
        return rotateUprightX(rawX, rawY, normRot) to rotateUprightY(rawX, rawY, normRot)
    }

    private fun rotateUprightX(rawX: Float, rawY: Float, normRot: Int): Float = when (normRot) {
        90 -> 1f - rawY
        180 -> 1f - rawX
        270 -> rawY
        else -> rawX
    }

    private fun rotateUprightY(rawX: Float, rawY: Float, normRot: Int): Float = when (normRot) {
        90 -> rawX
        180 -> 1f - rawY
        270 -> 1f - rawX
        else -> rawY
    }

    /** Returns true if every landmark in the first pose has finite x/y coordinates. */
    fun hasFiniteLandmarks(result: PoseLandmarkerResult?): Boolean {
        val poseList = result?.landmarks()
        if (poseList.isNullOrEmpty()) return true
        val lms = poseList[0]
        for (i in lms.indices) {
            val lm = lms[i]
            if (!lm.x().isFinite() || !lm.y().isFinite()) return false
        }
        return true
    }

    fun mapResultToPoseFrame(
        result: PoseLandmarkerResult?,
        timestampMs: Long,
        imageWidth: Int,
        imageHeight: Int,
        isMirrored: Boolean,
        capabilities: PoseCapabilities,
        rotationDegrees: Int = 0,
        inferenceMs: Float = 0f,
        preferredHipX: Float = Float.NaN,
        preferredHipY: Float = Float.NaN,
        preferredTorsoPx: Float = Float.NaN
    ): PoseFrame {
        val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        val poseList = result?.landmarks()
        if (poseList.isNullOrEmpty()) {
            return PoseFrame(map, timestampMs, imageWidth, imageHeight, isMirrored, capabilities, false, inferenceMs)
        }
        val widthF = max(imageWidth, 1).toFloat()
        val heightF = max(imageHeight, 1).toFloat()
        val normRot = ((rotationDegrees % 360) + 360) % 360

        var bestPoseIdx = 0
        if (poseList.size > 1 && preferredHipX.isFinite() && preferredHipY.isFinite()) {
            var bestCost = Float.POSITIVE_INFINITY
            val refTorso = if (preferredTorsoPx.isFinite() && preferredTorsoPx > PoseFrame.MIN_TORSO_PX) {
                preferredTorsoPx
            } else {
                max(heightF * 0.18f, PoseFrame.MIN_TORSO_PX)
            }
            for (pIdx in poseList.indices) {
                val cand = poseList[pIdx]
                if (cand.size < 33) continue
                val cHipX = 0.5f * (
                    rotateUprightX(cand[23].x(), cand[23].y(), normRot) +
                    rotateUprightX(cand[24].x(), cand[24].y(), normRot)
                ) * widthF
                val cHipY = 0.5f * (
                    rotateUprightY(cand[23].x(), cand[23].y(), normRot) +
                    rotateUprightY(cand[24].x(), cand[24].y(), normRot)
                ) * heightF
                val cShY = 0.5f * (
                    rotateUprightY(cand[11].x(), cand[11].y(), normRot) +
                    rotateUprightY(cand[12].x(), cand[12].y(), normRot)
                ) * heightF
                if (!cHipX.isFinite() || !cHipY.isFinite() || !cShY.isFinite()) continue
                val cTorso = max(abs(cHipY - cShY), PoseFrame.MIN_TORSO_PX)
                val dx = cHipX - preferredHipX
                val dy = cHipY - preferredHipY
                val distCost = kotlin.math.sqrt((dx * dx + dy * dy).toDouble()).toFloat() / refTorso
                val scaleCost = abs(cTorso - refTorso) / refTorso
                val totalCost = distCost + 0.8f * scaleCost
                if (totalCost < bestCost) {
                    bestCost = totalCost
                    bestPoseIdx = pIdx
                }
            }
        }
        val lms = poseList[bestPoseIdx]
        if (lms.size < 33) {
            return PoseFrame(map, timestampMs, imageWidth, imageHeight, isMirrored, capabilities, false, inferenceMs)
        }

        val lShY = rotateUprightY(lms[11].x(), lms[11].y(), normRot) * heightF
        val rShY = rotateUprightY(lms[12].x(), lms[12].y(), normRot) * heightF
        val lHipY = rotateUprightY(lms[23].x(), lms[23].y(), normRot) * heightF
        val rHipY = rotateUprightY(lms[24].x(), lms[24].y(), normRot) * heightF
        val torsoSpan = if (lShY.isFinite() && rShY.isFinite() && lHipY.isFinite() && rHipY.isFinite()) {
            abs(0.5f * (lHipY + rHipY) - 0.5f * (lShY + rShY))
        } else {
            PoseFrame.MIN_TORSO_PX
        }
        val torsoPx = if (torsoSpan.isFinite()) max(torsoSpan, PoseFrame.MIN_TORSO_PX) else PoseFrame.MIN_TORSO_PX

        for ((mpIdx, bodyLm) in MEDIAPIPE_LANDMARK_INDICES) {
            val lm = lms[mpIdx]
            val rawX = lm.x()
            val rawY = lm.y()
            if (!rawX.isFinite() || !rawY.isFinite()) continue
            val rotX = rotateUprightX(rawX, rawY, normRot)
            val rotY = rotateUprightY(rawX, rawY, normRot)
            val nx = rotX.coerceIn(-0.2f, 1.2f)
            val ny = rotY.coerceIn(-0.2f, 1.2f)
            val px = nx * widthF
            val py = ny * heightF
            val rawZ = lm.z()
            val rawZPx = if (rawZ.isFinite()) rawZ * widthF else 0f
            val torsoZ = if (rawZPx.isFinite()) (rawZPx / torsoPx).coerceIn(-3f, 3f) else 0f
            val rawVis = lm.visibility().orElse(0.85f)
            val vis = if (rawVis.isFinite()) rawVis.coerceIn(0f, 1f) else 0f
            val rawPres = lm.presence().orElse(0.85f)
            val pres = if (rawPres.isFinite()) rawPres.coerceIn(0f, 1f) else 0f
            val conf = (vis * pres).coerceIn(0f, 1f)
            map[bodyLm] = LandmarkPoint(
                x = px,
                y = py,
                confidence = conf,
                z = rawZPx,
                normalizedX = nx,
                normalizedY = ny,
                torsoNormalizedZ = if (capabilities.hasWorld3D) torsoZ else 0f
            )
        }

        return PoseFrame(
            landmarks = map,
            timestampMs = timestampMs,
            imageWidth = imageWidth,
            imageHeight = imageHeight,
            isMirrored = isMirrored,
            capabilities = capabilities,
            isIdleSkipped = false,
            inferenceMs = inferenceMs
        )
    }
}
