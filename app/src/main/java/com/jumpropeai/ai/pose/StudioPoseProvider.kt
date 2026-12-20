package com.jumpropeai.ai.pose

import android.content.Context
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.debug.DevBlackBox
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
    private val forceCpuOnly: Boolean = false,
    private val proPrecisionEnabled: Boolean = false,
    private val flipTtaEnabled: Boolean = false,
    private val dynamicCropEnabled: Boolean = false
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

        @Volatile
        private var cachedGlRenderer: String? = null

        /**
         * [SIG-11] Probes actual `GLES20.glGetString(GLES20.GL_RENDERER)` via a lightweight 1x1
         * EGL14 pbuffer context so `SocGpuBlacklist` accurately detects Mali-G52 / Adreno 5xx/610
         * GPUs. Falls back safely to `""` on JVM/Robolectric unit tests where EGL14 is unavailable.
         */
        internal fun probeGlRendererSafely(): String {
            cachedGlRenderer?.let { return it }
            val probed = runCatching {
                var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
                var surface: EGLSurface = EGL14.EGL_NO_SURFACE
                var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
                try {
                    display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
                    if (display == EGL14.EGL_NO_DISPLAY) return@runCatching ""
                    val version = IntArray(2)
                    if (!EGL14.eglInitialize(display, version, 0, version, 1)) return@runCatching ""

                    val configAttribs = intArrayOf(
                        EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                        EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                        EGL14.EGL_RED_SIZE, 8,
                        EGL14.EGL_GREEN_SIZE, 8,
                        EGL14.EGL_BLUE_SIZE, 8,
                        EGL14.EGL_NONE
                    )
                    val configs = arrayOfNulls<EGLConfig>(1)
                    val numConfigs = IntArray(1)
                    if (!EGL14.eglChooseConfig(display, configAttribs, 0, configs, 0, 1, numConfigs, 0) ||
                        numConfigs[0] <= 0 || configs[0] == null
                    ) {
                        return@runCatching ""
                    }
                    val chosenConfig = configs[0]!!

                    val surfaceAttribs = intArrayOf(
                        EGL14.EGL_WIDTH, 1,
                        EGL14.EGL_HEIGHT, 1,
                        EGL14.EGL_NONE
                    )
                    surface = EGL14.eglCreatePbufferSurface(display, chosenConfig, surfaceAttribs, 0)
                    if (surface == EGL14.EGL_NO_SURFACE) return@runCatching ""

                    val contextAttribs = intArrayOf(
                        EGL14.EGL_CONTEXT_CLIENT_VERSION, 2,
                        EGL14.EGL_NONE
                    )
                    eglContext = EGL14.eglCreateContext(display, chosenConfig, EGL14.EGL_NO_CONTEXT, contextAttribs, 0)
                    if (eglContext == EGL14.EGL_NO_CONTEXT) return@runCatching ""

                    if (!EGL14.eglMakeCurrent(display, surface, surface, eglContext)) {
                        return@runCatching ""
                    }
                    GLES20.glGetString(GLES20.GL_RENDERER)?.trim().orEmpty()
                } finally {
                    if (display != EGL14.EGL_NO_DISPLAY) {
                        runCatching {
                            EGL14.eglMakeCurrent(
                                display,
                                EGL14.EGL_NO_SURFACE,
                                EGL14.EGL_NO_SURFACE,
                                EGL14.EGL_NO_CONTEXT
                            )
                        }
                        if (surface != EGL14.EGL_NO_SURFACE) {
                            runCatching { EGL14.eglDestroySurface(display, surface) }
                        }
                        if (eglContext != EGL14.EGL_NO_CONTEXT) {
                            runCatching { EGL14.eglDestroyContext(display, eglContext) }
                        }
                        runCatching { EGL14.eglTerminate(display) }
                    }
                }
            }.getOrDefault("")
            cachedGlRenderer = probed
            return probed
        }
    }

    private val appContext: Context = context.applicationContext
    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "Jumpvex-MP-Full").apply { isDaemon = true }
    }
    private val closed = AtomicBoolean(false)
    private val closeLock = Any()

    @Volatile
    private var landmarker: PoseLandmarker? = null

    @Volatile
    private var rtmPoseProvider: RtmPoseOnnxProvider? = null

    private val personCropper = ProBiomechanicalPoseLock.DynamicPersonCropper()
    private val subjectGuard = ProBiomechanicalPoseLock.SubjectIdentityGuard()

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
            closed.set(true)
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
            .setNumPoses(if (delegate == Delegate.GPU) 2 else 1)
            .setMinPoseDetectionConfidence(0.45f)
            .setMinPosePresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.45f)
            .build()
    }

    private fun initLandmarkerOnPoseThread() {
        if (proPrecisionEnabled) {
            val candidate = RtmPoseOnnxProvider(
                context = appContext,
                flipTtaEnabled = flipTtaEnabled
            )
            if (candidate.isAvailable()) {
                rtmPoseProvider = candidate
                usingGpuDelegate = false
                gpuFirstNonEmptyVerified = true
                activeCapabilities = candidate.capabilities
                Log.i(TAG, "RTMPose-m ONNX active (${activeCapabilities.backendName})")
                return
            } else {
                Log.i(TAG, "RTMPose-m ONNX unavailable (${candidate.unavailabilityReason()}); falling back to MediaPipe Full")
                runCatching { candidate.close() }
            }
        }
        if (forceCpuOnly) {
            rebuildCpuOnPoseThread("parallel_cpu_worker")
            return
        }
        val probedRenderer = probeGlRendererSafely()
        val gpuDecision = SocGpuBlacklist.evaluateCurrentDevice(renderer = probedRenderer)
        if (gpuDecision.forceCpuXnnpack) {
            val reason = "soc_gpu_blacklist:${gpuDecision.reason ?: "blacklisted"}"
            Log.i(TAG, "Bypassing GPU delegate via SoC blacklist ($reason, renderer='$probedRenderer')")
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

        val normRot = ((frame.rotationDegrees % 360) + 360) % 360
        val activeCrop = if (dynamicCropEnabled && normRot == 0 && bmp.width == frame.width && bmp.height == frame.height) {
            personCropper.currentCrop()
        } else {
            null
        }

        val activeRtm = rtmPoseProvider
        if (activeRtm != null && activeRtm.isAvailable()) {
            val rtmPose = if (activeCrop != null &&
                activeCrop.width > 0 && activeCrop.height > 0 &&
                activeCrop.left >= 0 && activeCrop.top >= 0 &&
                activeCrop.right <= bmp.width && activeCrop.bottom <= bmp.height
            ) {
                val croppedBmp = android.graphics.Bitmap.createBitmap(
                    bmp, activeCrop.left, activeCrop.top, activeCrop.width, activeCrop.height
                )
                try {
                    val subFrame = frame.copy(
                        width = activeCrop.width,
                        height = activeCrop.height,
                        bitmap = croppedBmp
                    )
                    val detected = activeRtm.detect(subFrame)
                    if (detected.landmarks.isNotEmpty()) {
                        ProBiomechanicalPoseLock.DynamicPersonCropper.remapPoseFrameToFullImage(
                            detected, activeCrop, frame.width, frame.height
                        )
                    } else {
                        personCropper.reset()
                        activeRtm.detect(frame)
                    }
                } finally {
                    croppedBmp.recycle()
                }
            } else {
                activeRtm.detect(frame)
            }
            if (dynamicCropEnabled && normRot == 0 && rtmPose.landmarks.isNotEmpty()) {
                personCropper.update(rtmPose, frame.width, frame.height)
            }
            return rtmPose
        }

        if (activeCrop != null &&
            activeCrop.width > 0 && activeCrop.height > 0 &&
            activeCrop.left >= 0 && activeCrop.top >= 0 &&
            activeCrop.right <= bmp.width && activeCrop.bottom <= bmp.height
        ) {
            val croppedBmp = android.graphics.Bitmap.createBitmap(
                bmp, activeCrop.left, activeCrop.top, activeCrop.width, activeCrop.height
            )
            val croppedPose = try {
                detectMediaPipeOnBitmap(frame.copy(width = activeCrop.width, height = activeCrop.height), croppedBmp, tsMs, rawTsMs, 0, t0)
            } finally {
                croppedBmp.recycle()
            }
            if (croppedPose.landmarks.isNotEmpty()) {
                val remapped = ProBiomechanicalPoseLock.DynamicPersonCropper.remapPoseFrameToFullImage(
                    croppedPose, activeCrop, frame.width, frame.height
                )
                val guarded = subjectGuard.filter(remapped)
                personCropper.update(guarded, frame.width, frame.height)
                return guarded
            }
            personCropper.reset()
            tsMs = lastTimestampMs + 1L
            lastTimestampMs = tsMs
        }

        val fullPose = subjectGuard.filter(
            detectMediaPipeOnBitmap(
                frame, bmp, tsMs, rawTsMs, normRot, t0,
                preferredHipX = subjectGuard.lockedHipX,
                preferredHipY = subjectGuard.lockedHipY,
                preferredTorsoPx = subjectGuard.lockedTorsoPx
            )
        )
        if (dynamicCropEnabled && normRot == 0 && fullPose.landmarks.isNotEmpty()) {
            personCropper.update(fullPose, frame.width, frame.height)
        }
        return fullPose
    }

    private val cachedRotationOptions = arrayOfNulls<ImageProcessingOptions>(4)

    private fun getRotationOptions(normRot: Int): ImageProcessingOptions? {
        if (normRot == 0) return null
        val quadrant = when (normRot) {
            90 -> 1
            180 -> 2
            270 -> 3
            else -> return ImageProcessingOptions.builder().setRotationDegrees(normRot).build()
        }
        return cachedRotationOptions[quadrant]
            ?: ImageProcessingOptions.builder().setRotationDegrees(normRot).build().also {
                cachedRotationOptions[quadrant] = it
            }
    }

    private fun detectMediaPipeOnBitmap(
        frame: FrameInput,
        bmp: android.graphics.Bitmap,
        tsMs: Long,
        outputTsMs: Long,
        normRot: Int,
        t0: Long,
        preferredHipX: Float = Float.NaN,
        preferredHipY: Float = Float.NaN,
        preferredTorsoPx: Float = Float.NaN
    ): PoseFrame {
        val mpImage = BitmapImageBuilder(bmp).build()
        val imgOpts = getRotationOptions(normRot)

        val currentLandmarker = landmarker
            ?: return PoseFrame(emptyMap(), outputTsMs, frame.width, frame.height, frame.isMirrored, activeCapabilities)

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
                runCatching {
                    rebuildCpuOnPoseThread(reason)
                    lastTimestampMs = tsMs
                    val cpuLm = landmarker
                    if (cpuLm != null) {
                        if (imgOpts != null) cpuLm.detectForVideo(mpImage, imgOpts, tsMs)
                        else cpuLm.detectForVideo(mpImage, tsMs)
                    } else {
                        null
                    }
                }.onFailure { cpuErr ->
                    Log.w(TAG, "CPU fallback detectForVideo failed: ${cpuErr.javaClass.simpleName}: ${cpuErr.message}")
                }.getOrNull()
            } else {
                Log.w(TAG, "CPU detectForVideo failed: ${t.javaClass.simpleName}: ${t.message}")
                null
            }
        }

        val dtMs = (System.nanoTime() - t0) / 1_000_000f
        return MediaPipeLandmarkMapper.mapResultToPoseFrame(
            result = result,
            timestampMs = outputTsMs,
            imageWidth = frame.width,
            imageHeight = frame.height,
            isMirrored = frame.isMirrored,
            capabilities = activeCapabilities,
            rotationDegrees = normRot,
            inferenceMs = dtMs,
            preferredHipX = preferredHipX,
            preferredHipY = preferredHipY,
            preferredTorsoPx = preferredTorsoPx
        )
    }

    private fun releaseResourcesOnClose() {
        val lm: PoseLandmarker?
        val rtm: RtmPoseOnnxProvider?
        val guardFrames: Int
        val guardBlocked: Int
        val guardRelocks: Int
        synchronized(closeLock) {
            lm = landmarker
            landmarker = null
            rtm = rtmPoseProvider
            rtmPoseProvider = null
            guardFrames = subjectGuard.framesProcessed
            guardBlocked = subjectGuard.glitchesBlocked
            guardRelocks = subjectGuard.relockCount
            personCropper.reset()
            subjectGuard.reset()
        }
        if (guardFrames > 0) {
            DevBlackBox.logQuick(
                pipe = "STUDIO",
                event = "subject_guard",
                k1 = "frames",
                v1 = guardFrames,
                k2 = "glitchesBlocked",
                v2 = guardBlocked,
                k3 = "relocks",
                v3 = guardRelocks
            )
        }
        if (lm != null) {
            runCatching { lm.close() }
        }
        if (rtm != null) {
            runCatching { rtm.close() }
        }
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            val cleanClose = runCatching {
                executor.submit {
                    releaseResourcesOnClose()
                }.get(3L, TimeUnit.SECONDS)
                true
            }.getOrDefault(false)
            if (cleanClose) {
                runCatching { executor.shutdown() }
            } else {
                runCatching { executor.shutdownNow() }
                runCatching { executor.awaitTermination(500L, TimeUnit.MILLISECONDS) }
                releaseResourcesOnClose()
            }
        }
    }
}
