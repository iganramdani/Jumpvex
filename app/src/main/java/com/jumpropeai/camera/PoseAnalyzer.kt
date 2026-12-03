package com.jumpropeai.camera

import android.content.Context
import android.os.SystemClock
import androidx.annotation.OptIn
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.pose.FrameInput
import com.jumpropeai.ai.pose.NativeRuntimeGuard
import com.jumpropeai.ai.pose.PoseProfile
import com.jumpropeai.ai.pose.PoseProvider
import com.jumpropeai.ai.pose.PoseProviderFactory
import com.jumpropeai.sync.MonotonicClockSync

/**
 * AI Engine v18.1 — Zero-Copy CameraX `ImageAnalysis.Analyzer` backed by `MlKitFastPoseProvider`
 * (`STREAM_MODE`, native `MediaImage` zero-copy — no per-frame `Bitmap` allocation or CPU rotation).
 *
 * Supports tiered thermal modality shedding:
 * - Full 24–30 FPS during active sessions.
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

    private val provider: PoseProvider = PoseProviderFactory.create(context.applicationContext, PoseProfile.LIVE_FAST)
    private val clockSync = MonotonicClockSync()
    private var frameSkipCounter = 0

    @Volatile
    var lastPoseInferenceMs: Float = 0f
        private set

    @OptIn(ExperimentalGetImage::class)
    override fun analyze(imageProxy: ImageProxy) {
        try {
            val shouldThrottle = !isSessionRunningProvider() || isDynamicEcoLowFpsProvider()
            if (shouldThrottle) {
                frameSkipCounter++
                if ((frameSkipCounter and 1) != 0) {
                    return
                }
            }

            val mediaImage = imageProxy.image ?: return
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            val rawW = imageProxy.width
            val rawH = imageProxy.height
            val normRot = ((rotationDegrees % 360) + 360) % 360
            val effW = if (normRot == 90 || normRot == 270) rawH else rawW
            val effH = if (normRot == 90 || normRot == 270) rawW else rawH

            val isMirrored = isFrontCameraProvider()
            val timestampNs = clockSync.resolveCameraTimestampNs(
                imageTimestampNs = imageProxy.imageInfo.timestamp,
                elapsedRealtimeNs = SystemClock.elapsedRealtimeNanos()
            )
            val frameInput = FrameInput(
                timestampNs = timestampNs,
                width = effW,
                height = effH,
                rotationDegrees = normRot,
                isMirrored = isMirrored,
                bitmap = null,
                nv21 = null,
                rawWidth = rawW,
                rawHeight = rawH,
                mediaImage = mediaImage
            )

            val t0 = System.nanoTime()
            val frame = NativeRuntimeGuard.withNativeLock("LIVE_MLKIT") {
                provider.detect(frameInput)
            }
            val dtMs = (System.nanoTime() - t0) / 1_000_000f
            lastPoseInferenceMs = dtMs
            val enrichedFrame = if (frame.inferenceMs <= 0f) frame.copy(inferenceMs = dtMs) else frame
            onPoseFrame(enrichedFrame)
        } finally {
            imageProxy.close()
        }
    }

    fun close() {
        NativeRuntimeGuard.withNativeLock("LIVE_MLKIT_CLOSE") {
            provider.close()
        }
    }
}
