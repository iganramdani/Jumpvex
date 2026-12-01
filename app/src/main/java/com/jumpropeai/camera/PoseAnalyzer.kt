package com.jumpropeai.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.pose.FrameInput
import com.jumpropeai.ai.pose.MediaPipeLivePoseProvider
import com.jumpropeai.ai.pose.NativeRuntimeGuard

/**
 * AI Engine v18 — CameraX `ImageAnalysis.Analyzer` backed by `MediaPipeLivePoseProvider`
 * (`pose_landmarker_lite.task`, XNNPACK CPU, `arm64-v8a`, 33 BlazePose landmarks + 3D `torsoNormalizedZ`).
 *
 * Supports tiered thermal modality shedding:
 * - Full 30 FPS during active sessions.
 * - Under `WARM`/`HOT` thermal load or idle setup, skips alternating pose frames (~15 FPS) while
 *   keeping 200 Hz audio DSP at full rate.
 */
class PoseAnalyzer(
    context: Context,
    private val isFrontCameraProvider: () -> Boolean,
    private val isSessionRunningProvider: () -> Boolean,
    private val isDynamicEcoLowFpsProvider: () -> Boolean,
    private val onPoseFrame: (PoseFrame) -> Unit
) : ImageAnalysis.Analyzer {

    private val provider = MediaPipeLivePoseProvider(context.applicationContext)
    private var frameSkipCounter = 0
    private val rotateMatrix = Matrix()

    @Volatile
    var lastPoseInferenceMs: Float = 0f
        private set

    override fun analyze(imageProxy: ImageProxy) {
        try {
            val shouldThrottle = !isSessionRunningProvider() || isDynamicEcoLowFpsProvider()
            if (shouldThrottle) {
                frameSkipCounter++
                if ((frameSkipCounter and 1) != 0) {
                    return
                }
            }

            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            val rawBitmap = imageProxy.toBitmap()
            val uprightBitmap = if (rotationDegrees != 0) {
                rotateMatrix.reset()
                rotateMatrix.postRotate(rotationDegrees.toFloat())
                val rotated = Bitmap.createBitmap(
                    rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, rotateMatrix, false
                )
                rawBitmap.recycle()
                rotated
            } else {
                rawBitmap
            }

            val isMirrored = isFrontCameraProvider()
            val timestampNs = SystemClock.elapsedRealtimeNanos()
            val frameInput = FrameInput(
                timestampNs = timestampNs,
                width = uprightBitmap.width,
                height = uprightBitmap.height,
                rotationDegrees = rotationDegrees,
                isMirrored = isMirrored,
                bitmap = uprightBitmap
            )

            val t0 = System.nanoTime()
            val frame = NativeRuntimeGuard.withNativeLock("LIVE_MEDIAPIPE") {
                provider.detect(frameInput)
            }
            lastPoseInferenceMs = (System.nanoTime() - t0) / 1_000_000f
            uprightBitmap.recycle()
            onPoseFrame(frame)
        } finally {
            imageProxy.close()
        }
    }

    fun close() {
        NativeRuntimeGuard.withNativeLock("LIVE_MEDIAPIPE_CLOSE") {
            provider.close()
        }
    }
}
