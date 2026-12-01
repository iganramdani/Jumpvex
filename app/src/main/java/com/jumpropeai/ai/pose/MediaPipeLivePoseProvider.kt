package com.jumpropeai.ai.pose

import android.content.Context
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import java.util.EnumMap
import kotlin.math.abs
import kotlin.math.max

/**
 * AI Engine v18 — Tier-1 Live Camera Pose Provider (`MediaPipe Pose Landmarker Lite`).
 *
 * Runs XNNPACK CPU (`arm64-v8a`) with 33 BlazePose landmarks (including `HEEL`, `FOOT_INDEX`,
 * and `torsoNormalizedZ`) at ~18–26 ms/frame target on Redmi Note 9 (Helio G85).
 */
class MediaPipeLivePoseProvider(
    context: Context,
    modelAssetPath: String = DEFAULT_MODEL_ASSET
) : PoseProvider {

    companion object {
        const val DEFAULT_MODEL_ASSET = "models/pose_landmarker_lite.task"

        /** Mapping from MediaPipe 33-landmark indices to Jumpvex 17 canonical `BodyLandmark`s. */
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

        fun mapResultToPoseFrame(
            result: PoseLandmarkerResult?,
            timestampMs: Long,
            imageWidth: Int,
            imageHeight: Int,
            isMirrored: Boolean,
            capabilities: PoseCapabilities
        ): PoseFrame {
            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            val poseList = result?.landmarks()
            if (poseList.isNullOrEmpty()) {
                return PoseFrame(map, timestampMs, imageWidth, imageHeight, isMirrored, capabilities)
            }
            val lms = poseList[0]
            if (lms.size < 33) {
                return PoseFrame(map, timestampMs, imageWidth, imageHeight, isMirrored, capabilities)
            }

            // Compute torso pixel scale for stable torsoNormalizedZ (preventing NaN/Inf on crouch)
            val lShY = lms[11].y() * imageHeight
            val rShY = lms[12].y() * imageHeight
            val lHipY = lms[23].y() * imageHeight
            val rHipY = lms[24].y() * imageHeight
            val torsoPx = max(abs(0.5f * (lHipY + rHipY) - 0.5f * (lShY + rShY)), PoseFrame.MIN_TORSO_PX)
            val widthF = max(imageWidth, 1).toFloat()
            val heightF = max(imageHeight, 1).toFloat()

            for ((mpIdx, bodyLm) in MEDIAPIPE_LANDMARK_INDICES) {
                val lm = lms[mpIdx]
                val nx = lm.x().coerceIn(-0.2f, 1.2f)
                val ny = lm.y().coerceIn(-0.2f, 1.2f)
                val px = nx * widthF
                val py = ny * heightF
                val rawZPx = lm.z() * widthF
                val torsoZ = (rawZPx / torsoPx).coerceIn(-3f, 3f)
                val vis = lm.visibility().orElse(0.85f)
                val pres = lm.presence().orElse(0.85f)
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
                capabilities = capabilities
            )
        }
    }

    override val capabilities: PoseCapabilities = PoseCapabilities(
        hasFootTriangle = true,
        hasWorld3D = true,
        maxFpsTarget = 30,
        backendName = "MEDIAPIPE_LITE_CPU"
    )

    private val landmarker: PoseLandmarker
    private var lastTimestampMs = -1L
    private var closed = false

    init {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(modelAssetPath)
            .setDelegate(Delegate.CPU)
            .build()
        val options = PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.VIDEO)
            .setNumPoses(1)
            .setMinPoseDetectionConfidence(0.45f)
            .setMinPosePresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.45f)
            .build()
        landmarker = PoseLandmarker.createFromOptions(context.applicationContext, options)
    }

    override fun detect(frame: FrameInput): PoseFrame {
        if (closed) {
            return PoseFrame(emptyMap(), frame.timestampNs / 1_000_000L, frame.width, frame.height, frame.isMirrored, capabilities)
        }
        var tsMs = frame.timestampNs / 1_000_000L
        if (tsMs <= lastTimestampMs) tsMs = lastTimestampMs + 1L
        lastTimestampMs = tsMs

        val mpImage = BitmapImageBuilder(frame.bitmap).build()
        val result = landmarker.detectForVideo(mpImage, tsMs)
        return mapResultToPoseFrame(
            result = result,
            timestampMs = tsMs,
            imageWidth = frame.width,
            imageHeight = frame.height,
            isMirrored = frame.isMirrored,
            capabilities = capabilities
        )
    }

    override fun close() {
        if (!closed) {
            closed = true
            runCatching { landmarker.close() }
        }
    }
}
