package com.jumpropeai.camera

import android.content.Context
import android.os.SystemClock
import androidx.annotation.OptIn
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.jumpropeai.ai.OpticalRopeTracker
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.pose.FrameInput
import com.jumpropeai.ai.pose.NativeRuntimeGuard
import com.jumpropeai.ai.pose.PoseProfile
import com.jumpropeai.ai.pose.PoseProvider
import com.jumpropeai.ai.pose.PoseProviderFactory
import com.jumpropeai.ai.pose.ProBiomechanicalPoseLock
import com.jumpropeai.debug.DevBlackBox
import com.jumpropeai.sync.MonotonicClockSync
import java.util.concurrent.atomic.AtomicBoolean

/**
 * AI Engine v18.1 — Zero-Copy CameraX `ImageAnalysis.Analyzer` backed by `MlKitFastPoseProvider`
 * (`STREAM_MODE`, native `MediaImage` zero-copy — no per-frame `Bitmap` allocation or CPU rotation).
 *
 * Processes each CameraX frame. Thermal policy throttles secondary UI publishing downstream.
 */
class PoseAnalyzer(
    context: Context,
    private val isFrontCameraProvider: () -> Boolean,
    private val onPoseFrame: (PoseFrame) -> Unit,
    private val onOpticalRopeEnergy: ((kneeAnkleEnergy: Float, subFootRopeEnergy: Float) -> Unit)? = null,
    private val isAirborneProvider: () -> Boolean = { false }
) : ImageAnalysis.Analyzer {

    private val provider: PoseProvider = PoseProviderFactory.create(context.applicationContext, PoseProfile.LIVE_FAST)
    private val clockSync = MonotonicClockSync()
    private val opticalRopeTracker = OpticalRopeTracker()
    private val subjectGuard = ProBiomechanicalPoseLock.SubjectIdentityGuard()
    private val closed = AtomicBoolean(false)
    private var lastMirrored: Boolean? = null

    @Volatile
    var lastPoseInferenceMs: Float = 0f
        private set

    @OptIn(ExperimentalGetImage::class)
    override fun analyze(imageProxy: ImageProxy) {
        try {
            if (closed.get()) return
            val mediaImage = imageProxy.image ?: return
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            val rawW = imageProxy.width
            val rawH = imageProxy.height
            val normRot = ((rotationDegrees % 360) + 360) % 360
            val effW = if (normRot == 90 || normRot == 270) rawH else rawW
            val effH = if (normRot == 90 || normRot == 270) rawW else rawH

            val isMirrored = isFrontCameraProvider()
            if (lastMirrored != null && lastMirrored != isMirrored) {
                opticalRopeTracker.reset()
                subjectGuard.reset()
            }
            lastMirrored = isMirrored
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
                if (closed.get()) return@withNativeLock null
                provider.detect(frameInput)
            } ?: return
            if (closed.get()) return
            val dtMs = (System.nanoTime() - t0) / 1_000_000f
            lastPoseInferenceMs = dtMs
            val rawEnriched = if (frame.inferenceMs <= 0f) frame.copy(inferenceMs = dtMs) else frame
            val enrichedFrame = subjectGuard.filter(rawEnriched)
            val optCb = onOpticalRopeEnergy
            if (optCb != null && !closed.get() && enrichedFrame.landmarks.isNotEmpty() && mediaImage.planes.isNotEmpty()) {
                val yPlane = mediaImage.planes[0]
                val optSig = opticalRopeTracker.processLumaPlane(
                    yBuffer = yPlane.buffer,
                    rowStride = yPlane.rowStride,
                    pixelStride = yPlane.pixelStride,
                    imgW = rawW,
                    imgH = rawH,
                    rotationDegrees = normRot,
                    effW = effW,
                    effH = effH,
                    poseFrame = enrichedFrame,
                    isAirborne = isAirborneProvider(),
                    // MlKitLandmarkMapper keeps un-mirrored upright sensor coordinates that match yBuffer;
                    // PoseFrame.isMirrored is UI render metadata only, so do not flip X during luma sampling.
                    isMirrored = false
                )
                optCb(0f, OpticalRopeTracker.normalizedCh19Energy(optSig))
            }
            if (!closed.get()) {
                onPoseFrame(enrichedFrame)
            }
        } finally {
            imageProxy.close()
        }
    }

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        val guardFrames = subjectGuard.framesProcessed
        if (guardFrames > 0) {
            DevBlackBox.logQuick(
                pipe = "LIVE",
                event = "subject_guard",
                k1 = "frames",
                v1 = guardFrames,
                k2 = "glitchesBlocked",
                v2 = subjectGuard.glitchesBlocked,
                k3 = "relocks",
                v3 = subjectGuard.relockCount
            )
        }
        NativeRuntimeGuard.withNativeLock("LIVE_MLKIT_CLOSE") {
            provider.close()
        }
    }
}
