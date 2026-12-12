package com.jumpropeai.ai.pose

import com.google.mlkit.vision.pose.Pose
import com.google.mlkit.vision.pose.PoseLandmark
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import java.util.EnumMap
import kotlin.math.max

/**
 * Canonical 17-landmark ML Kit Pose Fast -> Jumpvex PoseFrame mapper.
 *
 * ML Kit returns position.x / position.y already in upright rotated pixel coordinates
 * (0..effW, 0..effH). This mapper populates normalizedX, normalizedY, and confidence
 * identically to MediaPipeLandmarkMapper.
 */
object MlKitLandmarkMapper {

    val MLKIT_LANDMARK_TYPES: Array<Pair<Int, BodyLandmark>> = arrayOf(
        PoseLandmark.NOSE to BodyLandmark.NOSE,
        PoseLandmark.LEFT_SHOULDER to BodyLandmark.LEFT_SHOULDER,
        PoseLandmark.RIGHT_SHOULDER to BodyLandmark.RIGHT_SHOULDER,
        PoseLandmark.LEFT_ELBOW to BodyLandmark.LEFT_ELBOW,
        PoseLandmark.RIGHT_ELBOW to BodyLandmark.RIGHT_ELBOW,
        PoseLandmark.LEFT_WRIST to BodyLandmark.LEFT_WRIST,
        PoseLandmark.RIGHT_WRIST to BodyLandmark.RIGHT_WRIST,
        PoseLandmark.LEFT_HIP to BodyLandmark.LEFT_HIP,
        PoseLandmark.RIGHT_HIP to BodyLandmark.RIGHT_HIP,
        PoseLandmark.LEFT_KNEE to BodyLandmark.LEFT_KNEE,
        PoseLandmark.RIGHT_KNEE to BodyLandmark.RIGHT_KNEE,
        PoseLandmark.LEFT_ANKLE to BodyLandmark.LEFT_ANKLE,
        PoseLandmark.RIGHT_ANKLE to BodyLandmark.RIGHT_ANKLE,
        PoseLandmark.LEFT_HEEL to BodyLandmark.LEFT_HEEL,
        PoseLandmark.RIGHT_HEEL to BodyLandmark.RIGHT_HEEL,
        PoseLandmark.LEFT_FOOT_INDEX to BodyLandmark.LEFT_FOOT_INDEX,
        PoseLandmark.RIGHT_FOOT_INDEX to BodyLandmark.RIGHT_FOOT_INDEX
    )

    data class RawPoint(val x: Float, val y: Float, val z: Float, val inFrameLikelihood: Float)

    fun mapPoseToPoseFrame(
        pose: Pose?,
        timestampMs: Long,
        imageWidth: Int,
        imageHeight: Int,
        isMirrored: Boolean,
        capabilities: PoseCapabilities,
        inferenceMs: Float = 0f
    ): PoseFrame {
        if (pose == null || pose.allPoseLandmarks.isEmpty()) {
            return PoseFrame(emptyMap(), timestampMs, imageWidth, imageHeight, isMirrored, capabilities, false, inferenceMs)
        }
        val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        val widthF = max(imageWidth, 1).toFloat()
        val heightF = max(imageHeight, 1).toFloat()

        for ((mlType, bodyLm) in MLKIT_LANDMARK_TYPES) {
            val lm = pose.getPoseLandmark(mlType) ?: continue
            val pos3d = lm.position3D
            val rawX = pos3d.x
            val rawY = pos3d.y
            if (!rawX.isFinite() || !rawY.isFinite()) continue
            val rawZ = pos3d.z
            val safeZ = if (rawZ.isFinite()) rawZ else 0f
            val likelihood = lm.inFrameLikelihood
            val conf = if (likelihood.isFinite()) likelihood.coerceIn(0f, 1f) else 0f
            val nx = (rawX / widthF).coerceIn(-0.2f, 1.2f)
            val ny = (rawY / heightF).coerceIn(-0.2f, 1.2f)
            map[bodyLm] = LandmarkPoint(
                x = rawX,
                y = rawY,
                confidence = conf,
                z = safeZ,
                normalizedX = nx,
                normalizedY = ny,
                torsoNormalizedZ = 0f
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

    /** Pure-Kotlin mapping helper for JVM unit testing without GMS runtime. */
    fun mapRawPointsToPoseFrame(
        rawPoints: Map<BodyLandmark, RawPoint>,
        timestampMs: Long,
        imageWidth: Int,
        imageHeight: Int,
        isMirrored: Boolean,
        capabilities: PoseCapabilities,
        inferenceMs: Float = 0f
    ): PoseFrame {
        val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        if (rawPoints.isEmpty()) {
            return PoseFrame(map, timestampMs, imageWidth, imageHeight, isMirrored, capabilities, false, inferenceMs)
        }
        val widthF = max(imageWidth, 1).toFloat()
        val heightF = max(imageHeight, 1).toFloat()

        for ((bodyLm, pt) in rawPoints) {
            if (!pt.x.isFinite() || !pt.y.isFinite()) continue
            val safeZ = if (pt.z.isFinite()) pt.z else 0f
            val nx = (pt.x / widthF).coerceIn(-0.2f, 1.2f)
            val ny = (pt.y / heightF).coerceIn(-0.2f, 1.2f)
            val conf = if (pt.inFrameLikelihood.isFinite()) pt.inFrameLikelihood.coerceIn(0f, 1f) else 0f
            map[bodyLm] = LandmarkPoint(
                x = pt.x,
                y = pt.y,
                confidence = conf,
                z = safeZ,
                normalizedX = nx,
                normalizedY = ny,
                torsoNormalizedZ = 0f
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
