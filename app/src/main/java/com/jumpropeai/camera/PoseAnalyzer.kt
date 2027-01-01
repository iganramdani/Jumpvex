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
import com.jumpropeai.ai.pose.ProBiomechanicalPoseLock
import com.jumpropeai.ai.pose.RtmPoseOnnxProvider
import com.jumpropeai.debug.DevBlackBox
import com.jumpropeai.sync.MonotonicClockSync
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Unified Halpe26 CameraX `ImageAnalysis.Analyzer` backed by `RtmPoseOnnxProvider`
 * (`rtmpose_t_halpe26.onnx`, Rust `PoseRoi` tracker, `bgrOrder = false`, Zero-GC `MediaImage` path).
 *
 * Lazily initializes `RtmPoseOnnxProvider` off the Main thread on the first active `analyze()`
 * frame under `NativeRuntimeGuard.tryWithNativeLock`, and releases it immediately via
 * `releaseProvider()` when the camera becomes inactive to preserve 4 GB RAM headroom.
 */
class PoseAnalyzer(
    context: Context,
    private val isFrontCameraProvider: () -> Boolean,
    private val onPoseFrame: (PoseFrame) -> Unit,
    private val onOpticalRopeEnergy: ((kneeAnkleEnergy: Float, subFootRopeEnergy: Float) -> Unit)? = null,
    private val isAirborneProvider: () -> Boolean = { false }
) : ImageAnalysis.Analyzer {

    private val appContext: Context = context.applicationContext
    private val providerLock = Any()

    @Volatile
    private var provider: RtmPoseOnnxProvider? = null
    private var needsTrackerReset = false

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

            var dtMs = 0f
            var shouldResetLocalTrackers = false
            val frame = NativeRuntimeGuard.tryWithNativeLock("LIVE_RTMPOSE") {
                synchronized(providerLock) {
                    if (closed.get()) {
                        null
                    } else {
                        val activeProvider = provider ?: RtmPoseOnnxProvider(
                            context = appContext,
                            flipTtaEnabled = false,
                            intraOpThreads = 2
                        ).also { provider = it }
                        if (needsTrackerReset || (lastMirrored != null && lastMirrored != isMirrored)) {
                            activeProvider.resetRoiTracker()
                            shouldResetLocalTrackers = true
                            needsTrackerReset = false
                        }
                        lastMirrored = isMirrored
                        val t0 = System.nanoTime()
                        val detected = activeProvider.detect(frameInput)
                        dtMs = (System.nanoTime() - t0) / 1_000_000f
                        detected
                    }
                }
            } ?: return
            if (closed.get()) return
            if (shouldResetLocalTrackers) {
                opticalRopeTracker.reset()
                subjectGuard.reset()
            }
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
                    // RtmPoseOnnxProvider keeps un-mirrored upright sensor coordinates that match yBuffer;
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

    /**
     * Releases the live `RtmPoseOnnxProvider` (`~45 MB` native RAM) whenever camera analysis is
     * paused or unbound (`AUDIO_ONLY`, `POCKET_IMU`, Video Studio, Heart Rate dialog, dispose).
     * Safe to invoke from `analysisExecutor` or any thread without blocking on Studio's native lock.
     */
    fun releaseProvider() {
        synchronized(providerLock) {
            val activeProvider = provider
            provider = null
            lastMirrored = null
            needsTrackerReset = true
            if (activeProvider != null) {
                runCatching { activeProvider.close() }
            }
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
        releaseProvider()
    }
}
