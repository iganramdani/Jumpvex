package com.jumpropeai.ai.pose

import android.content.Context
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.jumpropeai.ai.PoseFrame
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * AI Engine v18.1 — Ephemeral Tier-2 Video Studio Heavy VAR Pose Provider (`pose_landmarker_full.task`, 9 MB).
 *
 * Lifecycle & Thread-Safety Invariants:
 * - Owns a dedicated single-thread `ExecutorService` (`"Jumpvex-MP-Full"`) so MediaPipe `Delegate.GPU`
 *   creation, `detectForVideo()`, and `close()` always execute on the exact same thread (strict Mali-G52 EGL affinity).
 * - Two-stage GPU -> CPU fallback: catches failures both during `createFromOptions(Delegate.GPU)` AND on
 *   any frame until the first non-empty finite-landmark pose result, then trips a process-wide circuit breaker.
 * - `NativeRuntimeGuard` must be acquired strictly on the caller side (never inside the executor) to avoid lock-ordering deadlocks.
 * - Closed immediately after Video Studio decode drains (before `NeuralVarEngine.evaluateOfflineSequence`).
 */
class StudioPoseProvider(
    context: Context,
    private val modelAssetPath: String = FULL_MODEL_ASSET,
    private val forceCpuOnly: Boolean = false
) : PoseProvider {

    companion object {
        private const val TAG = "StudioPoseProvider"
        const val FULL_MODEL_ASSET = "models/pose_landmarker_full.task"

        @Volatile
        var gpuDelegateFailedInProcess: Boolean = false
            private set

        @Volatile
        var lastProcessGpuFallbackReason: String? = null
            private set
    }

    private val appContext: Context = context.applicationContext
    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "Jumpvex-MP-Full").apply { isDaemon = true }
    }
    private val closed = AtomicBoolean(false)

    @Volatile
    private var landmarker: PoseLandmarker? = null

    @Volatile
    private var activeCapabilities: PoseCapabilities

    @Volatile
    private var usingGpuDelegate: Boolean = false

    @Volatile
    private var gpuFirstNonEmptyVerified: Boolean = false

    private var lastTimestampMs: Long = -1L

    override val capabilities: PoseCapabilities
        get() = activeCapabilities

    val isGpuFallback: Boolean
        get() = !usingGpuDelegate

    val fallbackReason: String?
        get() = activeCapabilities.fallbackReason

    init {
        activeCapabilities = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = true,
            maxFpsTarget = 60,
            backendName = "MEDIAPIPE_FULL_GPU"
        )
        // Create landmarker strictly on the dedicated single-thread executor for EGL affinity
        val initFuture: Future<*> = executor.submit {
            initLandmarkerOnPoseThread()
        }
        try {
            initFuture.get(15L, TimeUnit.SECONDS)
        } catch (t: Throwable) {
            executor.shutdownNow()
            throw RuntimeException("Failed to initialize StudioPoseProvider: ${t.message}", t)
        }
    }

    private fun buildOptions(delegate: Delegate): PoseLandmarker.PoseLandmarkerOptions {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(modelAssetPath)
            .setDelegate(delegate)
            .build()
        return PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.VIDEO)
            .setNumPoses(1)
            .setMinPoseDetectionConfidence(0.45f)
            .setMinPosePresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.45f)
            .build()
    }

    private fun initLandmarkerOnPoseThread() {
        if (forceCpuOnly) {
            rebuildCpuOnPoseThread("parallel_cpu_worker")
            return
        }
        val gpuDecision = SocGpuBlacklist.evaluateCurrentDevice()
        if (gpuDecision.forceCpuXnnpack) {
            val reason = "soc_gpu_blacklist:${gpuDecision.reason ?: "blacklisted"}"
            Log.i(TAG, "Bypassing GPU delegate via SoC blacklist ($reason)")
            gpuDelegateFailedInProcess = true
            lastProcessGpuFallbackReason = reason
            rebuildCpuOnPoseThread(reason)
            return
        }
        if (!gpuDelegateFailedInProcess) {
            try {
                landmarker = PoseLandmarker.createFromOptions(appContext, buildOptions(Delegate.GPU))
                usingGpuDelegate = true
                gpuFirstNonEmptyVerified = false
                activeCapabilities = PoseCapabilities(
                    hasFootTriangle = true,
                    hasWorld3D = true,
                    maxFpsTarget = 60,
                    backendName = "MEDIAPIPE_FULL_GPU",
                    fallbackReason = null
                )
                return
            } catch (t: Throwable) {
                val reason = "init_gpu_failed:${t.javaClass.simpleName}:${t.message}"
                Log.w(TAG, "GPU delegate init failed; falling back to CPU ($reason)")
                gpuDelegateFailedInProcess = true
                lastProcessGpuFallbackReason = reason
            }
        }
        rebuildCpuOnPoseThread(lastProcessGpuFallbackReason ?: "gpu_circuit_breaker")
    }

    private fun rebuildCpuOnPoseThread(reason: String) {
        runCatching { landmarker?.close() }
        landmarker = PoseLandmarker.createFromOptions(appContext, buildOptions(Delegate.CPU))
        usingGpuDelegate = false
        gpuFirstNonEmptyVerified = true
        lastTimestampMs = -1L
        activeCapabilities = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = true,
            maxFpsTarget = 60,
            backendName = "MEDIAPIPE_FULL_CPU_FALLBACK",
            fallbackReason = reason
        )
    }

    override fun detect(frame: FrameInput): PoseFrame {
        val rawTsMs = frame.timestampNs / 1_000_000L
        if (closed.get()) {
            return PoseFrame(emptyMap(), rawTsMs, frame.width, frame.height, frame.isMirrored, activeCapabilities)
        }
        val bmp = frame.bitmap
            ?: return PoseFrame(emptyMap(), rawTsMs, frame.width, frame.height, frame.isMirrored, activeCapabilities)

        return try {
            executor.submit<PoseFrame> {
                detectOnPoseThread(frame, bmp, rawTsMs)
            }.get(10L, TimeUnit.SECONDS)
        } catch (t: Throwable) {
            Log.w(TAG, "StudioPoseProvider detect interrupted/failed: ${t.javaClass.simpleName}: ${t.message}")
            PoseFrame(emptyMap(), rawTsMs, frame.width, frame.height, frame.isMirrored, activeCapabilities)
        }
    }

    private fun detectOnPoseThread(frame: FrameInput, bmp: android.graphics.Bitmap, rawTsMs: Long): PoseFrame {
        if (closed.get()) {
            return PoseFrame(emptyMap(), rawTsMs, frame.width, frame.height, frame.isMirrored, activeCapabilities)
        }
        val t0 = System.nanoTime()
        var tsMs = rawTsMs
        if (tsMs <= lastTimestampMs) tsMs = lastTimestampMs + 1L
        lastTimestampMs = tsMs

        val mpImage = BitmapImageBuilder(bmp).build()
        val normRot = ((frame.rotationDegrees % 360) + 360) % 360
        val imgOpts = if (normRot != 0) {
            ImageProcessingOptions.builder().setRotationDegrees(normRot).build()
        } else {
            null
        }

        val currentLandmarker = landmarker
            ?: return PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, activeCapabilities)

        val result = try {
            val res = if (imgOpts != null) {
                currentLandmarker.detectForVideo(mpImage, imgOpts, tsMs)
            } else {
                currentLandmarker.detectForVideo(mpImage, tsMs)
            }
            if (usingGpuDelegate && !gpuFirstNonEmptyVerified) {
                if (!MediaPipeLandmarkMapper.hasFiniteLandmarks(res)) {
                    throw IllegalStateException("non_finite_gpu_landmarks")
                }
                if (!res?.landmarks().isNullOrEmpty()) {
                    gpuFirstNonEmptyVerified = true
                }
            }
            res
        } catch (t: Throwable) {
            if (usingGpuDelegate) {
                val reason = "runtime_gpu_failed:${t.javaClass.simpleName}:${t.message}"
                Log.w(TAG, "GPU delegate failed at runtime; switching to CPU ($reason)")
                gpuDelegateFailedInProcess = true
                lastProcessGpuFallbackReason = reason
                rebuildCpuOnPoseThread(reason)
                lastTimestampMs = tsMs
                val cpuLm = landmarker
                if (cpuLm != null) {
                    if (imgOpts != null) cpuLm.detectForVideo(mpImage, imgOpts, tsMs)
                    else cpuLm.detectForVideo(mpImage, tsMs)
                } else {
                    null
                }
            } else {
                Log.w(TAG, "CPU detectForVideo failed: ${t.javaClass.simpleName}: ${t.message}")
                null
            }
        }

        val dtMs = (System.nanoTime() - t0) / 1_000_000f
        return MediaPipeLandmarkMapper.mapResultToPoseFrame(
            result = result,
            timestampMs = tsMs,
            imageWidth = frame.width,
            imageHeight = frame.height,
            isMirrored = frame.isMirrored,
            capabilities = activeCapabilities,
            rotationDegrees = normRot,
            inferenceMs = dtMs
        )
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            runCatching {
                executor.submit {
                    runCatching { landmarker?.close() }
                    landmarker = null
                }.get(3L, TimeUnit.SECONDS)
            }
            runCatching { executor.shutdown() }
        }
    }
}
