package com.jumpropeai.ai.pose

import android.content.Context
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.jumpropeai.ai.PoseFrame

/**
 * AI Engine v18 — Ephemeral Tier-2 Video Studio Pose Provider (`MediaPipe Pose Landmarker Heavy`).
 *
 * Lifecycle invariant:
 * - Instantiated ephemerally per Video Studio analysis job inside `NativeRuntimeGuard`.
 * - Closed immediately (`close()`) BEFORE `StudioOnnxTemporalCore` is opened, ensuring MediaPipe
 *   and ONNX Runtime native buffers never overlap in RAM on 3–4 GB Helio G85 devices.
 * - Includes automatic 30 FPS pose stride enforcement on 60 FPS videos if inference exceeds
 *   `50 ms/frame` on-device (while keeping 60 FPS optical-flow + 200 Hz audio at full rate).
 */
class StudioPoseProvider(
    context: Context,
    useHeavyModel: Boolean = true
) : PoseProvider {

    companion object {
        const val HEAVY_MODEL_ASSET = "models/pose_landmarker_heavy.task"
        const val LITE_MODEL_ASSET = "models/pose_landmarker_lite.task"
        const val HELIO_G85_60FPS_STRIDE_THRESHOLD_MS = 50.0
    }

    override val capabilities: PoseCapabilities = PoseCapabilities(
        hasFootTriangle = true,
        hasWorld3D = true,
        maxFpsTarget = 60,
        backendName = if (useHeavyModel) "MEDIAPIPE_HEAVY_CPU" else "MEDIAPIPE_LITE_STUDIO_CPU"
    )

    private val landmarker: PoseLandmarker
    private var lastTimestampMs = -1L
    private var lastPoseFrame: PoseFrame? = null
    private var emaPoseMs = 0.0
    private var frameCounter = 0
    private var closed = false

    /** True once on-device inference exceeds 50 ms/frame on >= 50 FPS video, striding pose to 30 FPS. */
    var isPoseStridedTo30Fps: Boolean = false
        private set

    init {
        val modelAsset = if (useHeavyModel) HEAVY_MODEL_ASSET else LITE_MODEL_ASSET
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(modelAsset)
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

    /**
     * Runs Studio Pose detection with optional automatic 2x pose stride on 60 FPS clips when
     * on-device latency exceeds 50 ms/frame (meeting the `<= 3x` video duration SLA on Helio G85).
     */
    fun detectWithSla(frame: FrameInput, sourceFps: Float): PoseFrame {
        frameCounter++
        val tsMs = (frame.timestampNs / 1_000_000L).let { if (it <= lastTimestampMs) lastTimestampMs + 1L else it }
        if (sourceFps >= 50f && isPoseStridedTo30Fps && (frameCounter and 1) == 0 && lastPoseFrame != null) {
            lastTimestampMs = tsMs
            return lastPoseFrame!!.copy(timestampMs = tsMs)
        }
        val t0 = System.nanoTime()
        val pose = detect(frame)
        val dtMs = (System.nanoTime() - t0) / 1_000_000.0
        emaPoseMs = if (emaPoseMs == 0.0) dtMs else emaPoseMs * 0.85 + dtMs * 0.15
        if (sourceFps >= 50f && frameCounter >= 12 && emaPoseMs > HELIO_G85_60FPS_STRIDE_THRESHOLD_MS) {
            isPoseStridedTo30Fps = true
        }
        lastPoseFrame = pose
        return pose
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
        val pose = MediaPipeLivePoseProvider.mapResultToPoseFrame(
            result = result,
            timestampMs = tsMs,
            imageWidth = frame.width,
            imageHeight = frame.height,
            isMirrored = frame.isMirrored,
            capabilities = capabilities
        )
        lastPoseFrame = pose
        return pose
    }

    override fun close() {
        if (!closed) {
            closed = true
            runCatching { landmarker.close() }
        }
    }
}
