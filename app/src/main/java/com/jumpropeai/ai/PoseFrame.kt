package com.jumpropeai.ai

import com.jumpropeai.ai.pose.PoseCapabilities

enum class BodyLandmark {
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    LEFT_HEEL,
    RIGHT_HEEL,
    LEFT_FOOT_INDEX,
    RIGHT_FOOT_INDEX,
    // Halpe26 extended keypoints (appended after ordinal 16 to preserve legacy 17-landmark JVF8 ABI)
    LEFT_EYE,
    RIGHT_EYE,
    LEFT_EAR,
    RIGHT_EAR,
    HEAD,
    NECK,
    HIP_CENTER,
    LEFT_BIG_TOE,
    RIGHT_BIG_TOE,
    LEFT_SMALL_TOE,
    RIGHT_SMALL_TOE
}

data class LandmarkPoint(
    val x: Float,
    val y: Float,
    val confidence: Float,
    val z: Float = 0f,
    val normalizedX: Float = 0f,
    val normalizedY: Float = 0f,
    val torsoNormalizedZ: Float = 0f
)

data class PoseFrame(
    val landmarks: Map<BodyLandmark, LandmarkPoint>,
    val timestampMs: Long,
    val imageWidth: Int,
    val imageHeight: Int,
    val isMirrored: Boolean,
    val capabilities: PoseCapabilities = PoseCapabilities.DEFAULT,
    val isIdleSkipped: Boolean = false,
    val inferenceMs: Float = 0f
) {
    companion object {
        const val MIN_TORSO_PX: Float = 24f

        /**
         * Canonical 26-keypoint Halpe26 skeleton bone connections (Nose..Ankles + Head=17, Neck=18,
         * HipCenter=19, L/R BigToe=20/21, L/R SmallToe=22/23, L/R Heel=24/25).
         */
        val HALPE26_SKELETON_CONNECTIONS: List<Pair<BodyLandmark, BodyLandmark>> = listOf(
            // Head & face
            BodyLandmark.HEAD to BodyLandmark.NECK,
            BodyLandmark.HEAD to BodyLandmark.NOSE,
            BodyLandmark.NOSE to BodyLandmark.LEFT_EYE,
            BodyLandmark.NOSE to BodyLandmark.RIGHT_EYE,
            BodyLandmark.LEFT_EYE to BodyLandmark.LEFT_EAR,
            BodyLandmark.RIGHT_EYE to BodyLandmark.RIGHT_EAR,
            // Spine & torso
            BodyLandmark.NECK to BodyLandmark.LEFT_SHOULDER,
            BodyLandmark.NECK to BodyLandmark.RIGHT_SHOULDER,
            BodyLandmark.NECK to BodyLandmark.HIP_CENTER,
            BodyLandmark.LEFT_SHOULDER to BodyLandmark.RIGHT_SHOULDER,
            BodyLandmark.LEFT_SHOULDER to BodyLandmark.LEFT_HIP,
            BodyLandmark.RIGHT_SHOULDER to BodyLandmark.RIGHT_HIP,
            BodyLandmark.HIP_CENTER to BodyLandmark.LEFT_HIP,
            BodyLandmark.HIP_CENTER to BodyLandmark.RIGHT_HIP,
            BodyLandmark.LEFT_HIP to BodyLandmark.RIGHT_HIP,
            // Arms
            BodyLandmark.LEFT_SHOULDER to BodyLandmark.LEFT_ELBOW,
            BodyLandmark.LEFT_ELBOW to BodyLandmark.LEFT_WRIST,
            BodyLandmark.RIGHT_SHOULDER to BodyLandmark.RIGHT_ELBOW,
            BodyLandmark.RIGHT_ELBOW to BodyLandmark.RIGHT_WRIST,
            // Legs
            BodyLandmark.LEFT_HIP to BodyLandmark.LEFT_KNEE,
            BodyLandmark.LEFT_KNEE to BodyLandmark.LEFT_ANKLE,
            BodyLandmark.RIGHT_HIP to BodyLandmark.RIGHT_KNEE,
            BodyLandmark.RIGHT_KNEE to BodyLandmark.RIGHT_ANKLE,
            // Full Halpe26 feet (BigToe, SmallToe, Heel)
            BodyLandmark.LEFT_ANKLE to BodyLandmark.LEFT_HEEL,
            BodyLandmark.LEFT_ANKLE to BodyLandmark.LEFT_BIG_TOE,
            BodyLandmark.LEFT_ANKLE to BodyLandmark.LEFT_SMALL_TOE,
            BodyLandmark.LEFT_HEEL to BodyLandmark.LEFT_BIG_TOE,
            BodyLandmark.LEFT_HEEL to BodyLandmark.LEFT_SMALL_TOE,
            BodyLandmark.LEFT_BIG_TOE to BodyLandmark.LEFT_SMALL_TOE,
            BodyLandmark.RIGHT_ANKLE to BodyLandmark.RIGHT_HEEL,
            BodyLandmark.RIGHT_ANKLE to BodyLandmark.RIGHT_BIG_TOE,
            BodyLandmark.RIGHT_ANKLE to BodyLandmark.RIGHT_SMALL_TOE,
            BodyLandmark.RIGHT_HEEL to BodyLandmark.RIGHT_BIG_TOE,
            BodyLandmark.RIGHT_HEEL to BodyLandmark.RIGHT_SMALL_TOE,
            BodyLandmark.RIGHT_BIG_TOE to BodyLandmark.RIGHT_SMALL_TOE
        )

        val SKELETON_CONNECTIONS: List<Pair<BodyLandmark, BodyLandmark>> = HALPE26_SKELETON_CONNECTIONS + listOf(
            BodyLandmark.LEFT_ANKLE to BodyLandmark.LEFT_FOOT_INDEX,
            BodyLandmark.LEFT_HEEL to BodyLandmark.LEFT_FOOT_INDEX,
            BodyLandmark.RIGHT_ANKLE to BodyLandmark.RIGHT_FOOT_INDEX,
            BodyLandmark.RIGHT_HEEL to BodyLandmark.RIGHT_FOOT_INDEX
        )
    }
}
