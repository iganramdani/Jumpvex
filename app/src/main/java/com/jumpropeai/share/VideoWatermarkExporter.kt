package com.jumpropeai.share

import com.jumpropeai.debug.DevBlackBox

import android.app.Activity
import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.PorterDuff
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import androidx.annotation.OptIn
import androidx.core.content.FileProvider
import androidx.media3.common.Effect
import androidx.media3.common.MediaItem
import androidx.media3.common.util.Size
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.BitmapOverlay
import androidx.media3.effect.OverlayEffect
import androidx.media3.effect.OverlaySettings
import androidx.media3.effect.Presentation
import androidx.media3.transformer.Composition
import androidx.media3.transformer.EditedMediaItem
import androidx.media3.transformer.Effects
import androidx.media3.transformer.ExportException
import androidx.media3.transformer.ExportResult
import androidx.media3.transformer.ProgressHolder
import androidx.media3.transformer.Transformer
import com.google.common.collect.ImmutableList
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.debug.SessionDiagnosticLogger
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import com.jumpropeai.ui.shared.SkeletonStyleRenderer
import com.jumpropeai.ui.shared.resolveBracketingPoseFrames
import com.jumpropeai.video.VideoTelemetryEvent
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

enum class ExportVisualMode(val label: String) {
    VIDEO_CLEAN("Clean"),
    VIDEO_FULL_POSE("Full Pose"),
    VIDEO_CORNER_SKELETON("Corner PiP"),
    SKELETON_ONLY("Skeleton Only")
}

enum class SkeletonBackdrop(val label: String, val colorInt: Int) {
    BLACK_000000("Black", Color.BLACK),
    CHROMA_GREEN_00FF00("Green Key", 0xFF00FF00.toInt())
}

data class VideoExportConfig(
    val visualMode: ExportVisualMode = ExportVisualMode.VIDEO_CLEAN,
    val skeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    val signatureGender: SignatureGender = SignatureGender.AUTO,
    val skeletonBackdrop: SkeletonBackdrop = SkeletonBackdrop.BLACK_000000,
    val showHud: Boolean = true,
    val muteAudio: Boolean = false,
    val hudPreset: HudPositionPreset = HudPositionPreset.BOTTOM_CARD,
    val resolutionPreset: ExportResolutionPreset = ExportResolutionPreset.FAST_SHARE_720P,
    val watermarkMode: WatermarkVisibilityMode = WatermarkVisibilityMode.INTRO_AND_MILESTONE,
    val trimToActiveSet: Boolean = false
)

/**
 * Hardware-accelerated video watermark & skeleton studio exporter powered by Jetpack Media3 Transformer (v19).
 */
object VideoWatermarkExporter {
    class ExportHandle internal constructor() {
        internal val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        @Volatile internal var cancelled = false
        internal val cancelAction = AtomicReference<(() -> Unit)?>(null)
        fun cancel() {
            cancelled = true
            cancelAction.getAndSet(null)?.invoke()
            scope.cancel()
        }
    }

    private const val MAX_OVERLAY_DIM = 1920
    private const val ACTIVE_SET_TRIM_PADDING_MS = 1_500L
    private const val CLEAN_MODE_REDRAW_BUCKET_US = 33_333L

    @Volatile
    private var studioTrimToActiveSetPreference: Boolean = false

    fun setStudioTrimToActiveSetPreference(enabled: Boolean) {
        studioTrimToActiveSetPreference = enabled
    }

    /**
     * Computes a non-destructive active-set trim window (`firstJump - paddingMs` to `lastJump + paddingMs`)
     * to remove tripod walk-in and walk-out idle footage while keeping `±1.5s` of breathing room.
     * Returns `null` when no meaningful trim can be applied.
     */
    internal fun computeActiveSetTrimWindowMs(
        telemetryEvents: List<VideoTelemetryEvent>,
        totalDurationMs: Long,
        paddingMs: Long = ACTIVE_SET_TRIM_PADDING_MS
    ): Pair<Long, Long>? {
        if (telemetryEvents.isEmpty() || totalDurationMs <= 1_000L) return null
        var firstJumpMs = Long.MAX_VALUE
        var lastJumpMs = Long.MIN_VALUE
        for (i in telemetryEvents.indices) {
            val ts = telemetryEvents[i].timestampMs
            if (ts < firstJumpMs) firstJumpMs = ts
            if (ts > lastJumpMs) lastJumpMs = ts
        }
        if (firstJumpMs == Long.MAX_VALUE || lastJumpMs == Long.MIN_VALUE) return null
        val safePad = paddingMs.coerceAtLeast(0L)
        val startMs = (firstJumpMs - safePad).coerceIn(0L, totalDurationMs)
        val endMs = (lastJumpMs + safePad).coerceIn(startMs, totalDurationMs)
        if (endMs - startMs < 500L) return null
        if (startMs <= 0L && endMs >= totalDurationMs) return null
        return startMs to endMs
    }

    /**
     * Zero-GC `O(log N)` binary search checking whether any sorted [VideoTelemetryEvent]
     * lies within `±windowMs` of [timestampMs].
     */
    internal fun hasEventNearMs(
        events: List<VideoTelemetryEvent>,
        timestampMs: Long,
        windowMs: Long = 110L
    ): Boolean {
        val n = events.size
        if (n == 0) return false
        var lo = 0
        var hi = n
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (events[mid].timestampMs < timestampMs) {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        if (lo < n && abs(events[lo].timestampMs - timestampMs) <= windowMs) return true
        if (lo > 0 && abs(events[lo - 1].timestampMs - timestampMs) <= windowMs) return true
        return false
    }

    private val cleanupExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "JumpvexExportCleanup").apply { isDaemon = true }
    }

    private fun deleteFileAsync(file: File) {
        runCatching {
            cleanupExecutor.execute {
                runCatching { if (file.exists()) file.delete() }
            }
        }
    }

    @OptIn(UnstableApi::class)
    fun exportDynamicTelemetryVideo(
        context: Context,
        sourceVideoUri: Uri,
        session: WorkoutSession,
        telemetryEvents: List<VideoTelemetryEvent>,
        totalDurationMs: Long,
        template: WatermarkTemplate,
        overlayScale: Float,
        poseFrames: List<PoseFrame> = emptyList(),
        exportConfig: VideoExportConfig = VideoExportConfig(),
        trimToActiveSet: Boolean = false,
        onProgress: (Int) -> Unit,
        onSuccess: (File, Boolean) -> Unit,
        onError: (String) -> Unit
    ): ExportHandle {
        val appContext = context.applicationContext
        val handle = ExportHandle()
        handle.scope.launch {
        try {
        val outDir = withContext(Dispatchers.IO) {
            SessionDiagnosticLogger.pruneStaleSharedCache(appContext)
            File(appContext.cacheDir, "shared_cards").apply { mkdirs() }
        }
        val mainHandler = Handler(Looper.getMainLooper())
        val modeSlug = when (exportConfig.visualMode) {
            ExportVisualMode.VIDEO_CLEAN -> "LiveHUD"
            ExportVisualMode.VIDEO_FULL_POSE -> "PoseHUD"
            ExportVisualMode.VIDEO_CORNER_SKELETON -> "CornerPiP"
            ExportVisualMode.SKELETON_ONLY -> if (exportConfig.skeletonBackdrop == SkeletonBackdrop.CHROMA_GREEN_00FF00) "SkeletonGreen" else "SkeletonBlack"
        }
        val resTag = if (exportConfig.resolutionPreset == ExportResolutionPreset.FAST_SHARE_720P) "720p" else "1080p"
        val effectiveTrimToActiveSet = trimToActiveSet || exportConfig.trimToActiveSet || studioTrimToActiveSetPreference
        val safeTotalDurationMs = totalDurationMs.coerceAtLeast(1000L)
        val trimWindow = if (effectiveTrimToActiveSet) {
            computeActiveSetTrimWindowMs(
                telemetryEvents = telemetryEvents,
                totalDurationMs = safeTotalDurationMs,
                paddingMs = ACTIVE_SET_TRIM_PADDING_MS
            )
        } else {
            null
        }
        val trimSlug = if (trimWindow != null) "_Trim" else ""
        val outFile = File(outDir, "Jumpvex_${modeSlug}_${resTag}${trimSlug}_${System.currentTimeMillis()}.mp4")

        val fallbackSize = withContext(Dispatchers.IO) { readVideoDisplaySize(appContext, sourceVideoUri) }
        val (targetW, targetH) = VideoExportPolicy.computeTargetExportDimensions(
            sourceW = fallbackSize.first,
            sourceH = fallbackSize.second,
            preset = exportConfig.resolutionPreset
        )
        val clipStartOffsetMs = trimWindow?.first ?: 0L
        val hudTotalDurationMs = if (trimWindow != null) {
            (trimWindow.second - trimWindow.first).coerceAtLeast(1000L)
        } else {
            safeTotalDurationMs
        }
        val hudEvents = if (trimWindow != null) {
            telemetryEvents.map { ev ->
                ev.copy(timestampMs = (ev.timestampMs - clipStartOffsetMs).coerceAtLeast(0L))
            }
        } else {
            telemetryEvents
        }
        val dynamicOverlay = DynamicTelemetryBitmapOverlay(
            appContext = appContext,
            session = session,
            events = telemetryEvents,
            hudEvents = hudEvents,
            poseFrames = poseFrames,
            exportConfig = exportConfig,
            hudTotalDurationMs = hudTotalDurationMs,
            clipStartOffsetMs = clipStartOffsetMs,
            template = template,
            userOverlayScale = overlayScale,
            fallbackVideoWidth = targetW,
            fallbackVideoHeight = targetH
        )
        val overlayEffect = OverlayEffect(ImmutableList.of(dynamicOverlay))
        val videoEffects = mutableListOf<Effect>()
        if (fallbackSize.first > 0 && fallbackSize.second > 0 &&
            (targetW != fallbackSize.first || targetH != fallbackSize.second)
        ) {
            videoEffects.add(
                Presentation.createForWidthAndHeight(
                    targetW,
                    targetH,
                    Presentation.LAYOUT_SCALE_TO_FIT
                )
            )
        }
        videoEffects.add(overlayEffect)
        val effects = Effects(emptyList(), videoEffects)

        val mediaItemBuilder = MediaItem.Builder().setUri(sourceVideoUri)
        if (trimWindow != null) {
            mediaItemBuilder.setClippingConfiguration(
                MediaItem.ClippingConfiguration.Builder()
                    .setStartPositionMs(trimWindow.first)
                    .setEndPositionMs(trimWindow.second)
                    .build()
            )
        }

        val removeAudio = exportConfig.muteAudio ||
            withContext(Dispatchers.IO) { !hasMuxableAacAudioTrack(appContext, sourceVideoUri) }
        val editedMediaItem = EditedMediaItem.Builder(mediaItemBuilder.build())
            .setRemoveAudio(removeAudio)
            .setEffects(effects)
            .build()

        if (handle.cancelled) return@launch
        runTransformerExport(
            context = appContext,
            editedMediaItem = editedMediaItem,
            outFile = outFile,
            mainHandler = mainHandler,
            onProgress = onProgress,
            onSuccess = onSuccess,
            onError = onError,
            handle = handle
        )
        } catch (ce: CancellationException) {
            throw ce
        } catch (_: OutOfMemoryError) {
            if (!handle.cancelled) onError("Out of memory while preparing video export")
        } catch (error: Exception) {
            if (!handle.cancelled) onError(error.localizedMessage ?: "Unable to prepare video export")
        }
        }
        return handle
    }

    /**
     * Pre-scans the container via [MediaExtractor] to verify an MP4-muxable AAC (`audio/mp4a-latm`)
     * track exists so Media3 Transformer never fails when exporting muted or non-AAC source clips.
     */
    private fun hasMuxableAacAudioTrack(context: Context, uri: Uri): Boolean {
        val extractor = MediaExtractor()
        return try {
            extractor.setDataSource(context, uri, null)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.equals("audio/mp4a-latm", ignoreCase = true)) {
                    return true
                }
            }
            false
        } catch (_: Exception) {
            false
        } finally {
            runCatching { extractor.release() }
        }
    }

    @OptIn(UnstableApi::class)
    fun exportWatermarkedVideo(
        context: Context,
        sourceVideoUri: Uri,
        watermarkBitmap: Bitmap,
        clipStartMs: Long? = null,
        clipEndMs: Long? = null,
        onProgress: (Int) -> Unit,
        onSuccess: (File, Boolean) -> Unit,
        onError: (String) -> Unit
    ): ExportHandle {
        val appContext = context.applicationContext
        val handle = ExportHandle()
        handle.scope.launch {
        try {
        val outDir = withContext(Dispatchers.IO) {
            SessionDiagnosticLogger.pruneStaleSharedCache(appContext)
            File(appContext.cacheDir, "shared_cards").apply { mkdirs() }
        }
        val mainHandler = Handler(Looper.getMainLooper())
        val prefix = if (clipStartMs != null && clipEndMs != null) "Jumpvex_Highlight_" else "Jumpvex_"
        val outFile = File(outDir, "${prefix}${System.currentTimeMillis()}.mp4")

        val fallbackSize = withContext(Dispatchers.IO) { readVideoDisplaySize(appContext, sourceVideoUri) }
        val bitmapOverlay = VideoFittedBitmapOverlay(
            sourceWatermark = watermarkBitmap,
            fallbackVideoWidth = fallbackSize.first,
            fallbackVideoHeight = fallbackSize.second
        )
        val overlayEffect = OverlayEffect(ImmutableList.of(bitmapOverlay))
        val effects = Effects(emptyList(), listOf(overlayEffect))

        val mediaItemBuilder = MediaItem.Builder().setUri(sourceVideoUri)
        if (clipStartMs != null && clipEndMs != null && clipEndMs > clipStartMs) {
            mediaItemBuilder.setClippingConfiguration(
                MediaItem.ClippingConfiguration.Builder()
                    .setStartPositionMs(clipStartMs.coerceAtLeast(0L))
                    .setEndPositionMs(clipEndMs)
                    .build()
            )
        }

        val removeAudio = withContext(Dispatchers.IO) { !hasMuxableAacAudioTrack(appContext, sourceVideoUri) }
        val editedMediaItem = EditedMediaItem.Builder(mediaItemBuilder.build())
            .setRemoveAudio(removeAudio)
            .setEffects(effects)
            .build()

        if (handle.cancelled) return@launch
        runTransformerExport(
            context = appContext,
            editedMediaItem = editedMediaItem,
            outFile = outFile,
            mainHandler = mainHandler,
            onProgress = onProgress,
            onSuccess = onSuccess,
            onError = onError,
            handle = handle
        )
        } catch (ce: CancellationException) {
            throw ce
        } catch (_: OutOfMemoryError) {
            if (!handle.cancelled) onError("Out of memory while preparing video export")
        } catch (error: Exception) {
            if (!handle.cancelled) onError(error.localizedMessage ?: "Unable to prepare video export")
        }
        }
        return handle
    }

    @OptIn(UnstableApi::class)
    private fun runTransformerExport(
        context: Context,
        editedMediaItem: EditedMediaItem,
        outFile: File,
        mainHandler: Handler,
        onProgress: (Int) -> Unit,
        onSuccess: (File, Boolean) -> Unit,
        onError: (String) -> Unit,
        handle: ExportHandle
    ) {
        val appContext = context.applicationContext
        val exportStartWallMs = System.currentTimeMillis()
        DevBlackBox.logQuick("EXPORT", "watermark_start", "file", outFile.name)
        val progressHolder = ProgressHolder()
        var isFinished = false
        var pollRunnableRef: Runnable? = null

        val transformer = Transformer.Builder(appContext)
            .addListener(object : Transformer.Listener {
                override fun onCompleted(composition: Composition, exportResult: ExportResult) {
                    isFinished = true
                    handle.cancelAction.set(null)
                    pollRunnableRef?.let { mainHandler.removeCallbacks(it) }
                    if (handle.cancelled) {
                        deleteFileAsync(outFile)
                        handle.scope.cancel()
                        return
                    }
                    handle.scope.launch(Dispatchers.IO) {
                        try {
                            if (handle.cancelled) return@launch
                            val savedToGallery = runCatching {
                                saveVideoToGallery(appContext, outFile) { handle.cancelled }
                            }.getOrDefault(false)
                            if (handle.cancelled) return@launch
                            DevBlackBox.logQuick(
                                "EXPORT", "watermark_done",
                                "wallMs", System.currentTimeMillis() - exportStartWallMs,
                                "bytes", outFile.length(),
                                "gallery", savedToGallery,
                                urgentFlush = true
                            )
                            withContext(Dispatchers.Main) {
                                if (handle.cancelled) return@withContext
                                onProgress(100)
                                onSuccess(outFile, savedToGallery)
                            }
                        } finally {
                            if (handle.cancelled) {
                                runCatching { outFile.delete() }
                            }
                            handle.scope.cancel()
                        }
                    }
                }

                override fun onError(
                    composition: Composition,
                    exportResult: ExportResult,
                    exportException: ExportException
                ) {
                    DevBlackBox.logError("EXPORT", "watermark_error", exportException)
                    isFinished = true
                    handle.cancelAction.set(null)
                    pollRunnableRef?.let { mainHandler.removeCallbacks(it) }
                    deleteFileAsync(outFile)
                    if (!handle.cancelled) {
                        onError(exportException.localizedMessage ?: "Failed to export video")
                    }
                    handle.scope.cancel()
                }
            })
            .build()

        val pollRunnable = object : Runnable {
            override fun run() {
                if (isFinished || handle.cancelled) return
                val state = transformer.getProgress(progressHolder)
                if (state == Transformer.PROGRESS_STATE_AVAILABLE) {
                    onProgress(progressHolder.progress.coerceIn(0, 99))
                }
                mainHandler.postDelayed(this, 200L)
            }
        }
        pollRunnableRef = pollRunnable

        handle.cancelAction.set {
            mainHandler.removeCallbacks(pollRunnable)
            mainHandler.post {
                mainHandler.removeCallbacks(pollRunnable)
                if (!isFinished) {
                    isFinished = true
                    transformer.cancel()
                    deleteFileAsync(outFile)
                }
            }
        }
        if (handle.cancelled) {
            handle.cancelAction.set(null)
            handle.scope.cancel()
            return
        }
        transformer.start(editedMediaItem, outFile.absolutePath)
        mainHandler.postDelayed(pollRunnable, 200L)
    }

    /**
     * Frame-accurate Dynamic Telemetry + Skeleton Studio Media3 [BitmapOverlay].
     *
     * Reuses a single capped (`<= 1080p`) [Bitmap], [Canvas], and [SkeletonStyleRenderer].
     * Renders frame-accurately at full video frame rate when skeleton overlay is active,
     * and quantizes clean HUD-only mode (`VIDEO_CLEAN`) to 30 Hz for faster mid-range exports.
     */
    @UnstableApi
    private class DynamicTelemetryBitmapOverlay(
        private val appContext: Context,
        private val session: WorkoutSession,
        private val events: List<VideoTelemetryEvent>,
        private val hudEvents: List<VideoTelemetryEvent>,
        private val poseFrames: List<PoseFrame>,
        private val exportConfig: VideoExportConfig,
        private val hudTotalDurationMs: Long,
        private val clipStartOffsetMs: Long,
        private val template: WatermarkTemplate,
        private val userOverlayScale: Float,
        private val fallbackVideoWidth: Int,
        private val fallbackVideoHeight: Int
    ) : BitmapOverlay() {

        private var configuredVideoSize: Size? = null
        private var reusableBitmap: Bitmap? = null
        private var reusableCanvas: Canvas? = null
        private val skeletonRenderer = SkeletonStyleRenderer()
        private val fullDestRect = RectF()
        private val cornerPipRect = RectF()
        private val cornerInnerRect = RectF()
        private val bracketIndices = IntArray(2)
        private val pipRectCoords = FloatArray(SkeletonCoordinateMapper.PIP_RECT_ARRAY_SIZE)
        private val cornerClipPath = Path()
        private val cornerBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(224, 6, 10, 19)
            style = Paint.Style.FILL
        }
        private val cornerBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(184, 32, 224, 200)
            style = Paint.Style.STROKE
        }
        private var overlaySettings: OverlaySettings = OverlaySettings.Builder()
            .setAlphaScale(1.0f)
            .build()
        private var lastRenderedBucket: Long = Long.MIN_VALUE

        private val isPoseActive: Boolean
            get() = exportConfig.visualMode != ExportVisualMode.VIDEO_CLEAN && poseFrames.isNotEmpty()

        override fun configure(videoSize: Size) {
            super.configure(videoSize)
            if (configuredVideoSize == videoSize && reusableBitmap != null) return
            configuredVideoSize = videoSize
            allocateCanvasForSize(videoSize.width, videoSize.height)
        }

        override fun getBitmap(presentationTimeUs: Long): Bitmap {
            val bmp = reusableBitmap?.takeIf { !it.isRecycled } ?: run {
                val w = configuredVideoSize?.width ?: fallbackVideoWidth
                val h = configuredVideoSize?.height ?: fallbackVideoHeight
                allocateCanvasForSize(w, h)
            }
            val canvas = reusableCanvas ?: Canvas(bmp).also { reusableCanvas = it }

            val clipRelTimeMs = (presentationTimeUs / 1000L).coerceAtLeast(0L)
            val timeMs = clipRelTimeMs + clipStartOffsetMs
            val bucket = if (isPoseActive) {
                presentationTimeUs
            } else {
                presentationTimeUs / CLEAN_MODE_REDRAW_BUCKET_US
            }
            if (bucket != lastRenderedBucket) {
                lastRenderedBucket = bucket

                // 1. Backdrop / Clear
                if (exportConfig.visualMode == ExportVisualMode.SKELETON_ONLY) {
                    canvas.drawColor(exportConfig.skeletonBackdrop.colorInt, PorterDuff.Mode.SRC)
                } else {
                    canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
                }

                // 2. Skeleton layer ([UI-14] 60 FPS sub-frame interpolation, graceful fade, Top-Right Transparent-Box PiP)
                if (isPoseActive) {
                    val poseFadeAlpha = resolveBracketingPoseFrames(
                        poseFrames = poseFrames,
                        timestampMs = timeMs,
                        outIndices = bracketIndices
                    )
                    if (poseFadeAlpha > 0.01f && bracketIndices[0] >= 0 && bracketIndices[1] >= 0) {
                        val frameA = poseFrames[bracketIndices[0]]
                        val frameB = poseFrames[bracketIndices[1]]
                        val isAirborne = hasEventNearMs(events, timeMs, windowMs = 110L)
                        val w = bmp.width.toFloat()
                        val h = bmp.height.toFloat()
                        when (exportConfig.visualMode) {
                            ExportVisualMode.VIDEO_FULL_POSE,
                            ExportVisualMode.SKELETON_ONLY -> {
                                fullDestRect.set(0f, 0f, w, h)
                                val avatarOpacity = if (exportConfig.visualMode == ExportVisualMode.SKELETON_ONLY) {
                                    1.0f
                                } else {
                                    SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY
                                }
                                skeletonRenderer.drawInterpolated(
                                    canvas = canvas,
                                    frameA = frameA,
                                    frameB = frameB,
                                    timestampMs = timeMs,
                                    destRect = fullDestRect,
                                    style = exportConfig.skeletonStyle,
                                    isAirborne = isAirborne,
                                    fitCenter = true,
                                    isLiveFrontCamera = false,
                                    hologramOpacity = avatarOpacity,
                                    signatureGender = exportConfig.signatureGender,
                                    fadeAlpha = poseFadeAlpha
                                )
                            }
                            ExportVisualMode.VIDEO_CORNER_SKELETON -> {
                                // [UI-14] Top-Right Transparent-Box Corner Skeleton PiP (100% solid skeleton, transparent box)
                                val hudLayout = computeEdgeAnchoredHudLayout(bmp.width, bmp.height, userOverlayScale)
                                if (SkeletonCoordinateMapper.computeTopRightCornerPipRect(
                                        canvasWidth = w,
                                        canvasHeight = h,
                                        marginRight = hudLayout.marginX,
                                        marginTop = hudLayout.marginTop,
                                        outRect = pipRectCoords
                                    )
                                ) {
                                    val left = pipRectCoords[SkeletonCoordinateMapper.PIP_LEFT]
                                    val top = pipRectCoords[SkeletonCoordinateMapper.PIP_TOP]
                                    val right = pipRectCoords[SkeletonCoordinateMapper.PIP_RIGHT]
                                    val bottom = pipRectCoords[SkeletonCoordinateMapper.PIP_BOTTOM]
                                    cornerPipRect.set(left, top, right, bottom)
                                    val cornerR = (w * 0.018f).coerceIn(8f, 24f)
                                    cornerBgPaint.alpha = (224f * poseFadeAlpha).toInt().coerceIn(0, 224)
                                    canvas.drawRoundRect(cornerPipRect, cornerR, cornerR, cornerBgPaint)
                                    val pad = (right - left) * 0.06f
                                    cornerInnerRect.set(left + pad, top + pad, right - pad, bottom - pad)
                                    cornerClipPath.rewind()
                                    cornerClipPath.addRoundRect(cornerPipRect, cornerR, cornerR, Path.Direction.CW)
                                    val pipClipSave = canvas.save()
                                    try {
                                        canvas.clipPath(cornerClipPath)
                                        skeletonRenderer.drawInterpolated(
                                            canvas = canvas,
                                            frameA = frameA,
                                            frameB = frameB,
                                            timestampMs = timeMs,
                                            destRect = cornerInnerRect,
                                            style = exportConfig.skeletonStyle,
                                            isAirborne = isAirborne,
                                            fitCenter = true,
                                            isLiveFrontCamera = false,
                                            hologramOpacity = 1.0f,
                                            signatureGender = exportConfig.signatureGender,
                                            fadeAlpha = poseFadeAlpha,
                                            autoFrameToDest = true
                                        )
                                    } finally {
                                        canvas.restoreToCount(pipClipSave)
                                    }
                                    cornerBorderPaint.strokeWidth = (w * 0.0022f).coerceIn(1.2f, 3.0f)
                                    cornerBorderPaint.alpha = (184f * poseFadeAlpha).toInt().coerceIn(0, 184)
                                    canvas.drawRoundRect(cornerPipRect, cornerR, cornerR, cornerBorderPaint)
                                }
                            }
                            ExportVisualMode.VIDEO_CLEAN -> Unit
                        }
                    } else {
                        skeletonRenderer.reset()
                    }
                }

                // 3. Optional Telemetry HUD (clearCanvas = false preserves backdrop + skeleton!)
                if (exportConfig.showHud) {
                    WorkoutCardRenderer.renderDynamicTelemetryFrame(
                        targetBitmap = bmp,
                        session = session,
                        events = hudEvents,
                        presentationTimeMs = clipRelTimeMs,
                        totalDurationMs = hudTotalDurationMs,
                        template = template,
                        overlayScale = userOverlayScale,
                        clearCanvas = false,
                        reusableCanvas = canvas,
                        hudPreset = exportConfig.hudPreset,
                        watermarkMode = exportConfig.watermarkMode
                    )
                }
            }
            return bmp
        }

        override fun getOverlaySettings(presentationTimeUs: Long): OverlaySettings = overlaySettings

        override fun release() {
            super.release()
            skeletonRenderer.reset()
            reusableBitmap?.let { if (!it.isRecycled) it.recycle() }
            reusableBitmap = null
            reusableCanvas = null
            lastRenderedBucket = Long.MIN_VALUE
        }

        private fun allocateCanvasForSize(videoW: Int, videoH: Int): Bitmap {
            val effW = if (videoW > 0) videoW else fallbackVideoWidth.coerceAtLeast(1)
            val effH = if (videoH > 0) videoH else fallbackVideoHeight.coerceAtLeast(1)
            val maxDim = exportConfig.resolutionPreset.maxLongEdgePx.coerceAtMost(MAX_OVERLAY_DIM)
            val maxSide = max(effW, effH)
            val downscale = if (maxSide > maxDim) maxDim.toFloat() / maxSide else 1.0f
            val canvasW = (effW * downscale).roundToInt().coerceAtLeast(1)
            val canvasH = (effH * downscale).roundToInt().coerceAtLeast(1)

            reusableBitmap?.let { old -> if (!old.isRecycled) old.recycle() }
            reusableBitmap = null
            val fresh = try {
                Bitmap.createBitmap(canvasW, canvasH, Bitmap.Config.ARGB_8888)
            } catch (_: OutOfMemoryError) {
                val halfW = (canvasW / 2).coerceAtLeast(1)
                val halfH = (canvasH / 2).coerceAtLeast(1)
                try {
                    Bitmap.createBitmap(halfW, halfH, Bitmap.Config.ARGB_8888)
                } catch (_: OutOfMemoryError) {
                    // Secondary OOM fallback: tiny 1x1 transparent canvas prevents Media3 GL thread crash
                    Bitmap.createBitmap(1, 1, Bitmap.Config.ARGB_8888)
                }
            }
            val scaleX = effW.toFloat() / fresh.width.toFloat().coerceAtLeast(1f)
            val scaleY = effH.toFloat() / fresh.height.toFloat().coerceAtLeast(1f)
            overlaySettings = OverlaySettings.Builder()
                .setAlphaScale(1.0f)
                .setScale(scaleX, scaleY)
                .build()
            reusableBitmap = fresh
            reusableCanvas = Canvas(fresh)
            lastRenderedBucket = Long.MIN_VALUE
            return fresh
        }
    }

    @UnstableApi
    private class VideoFittedBitmapOverlay(
        private val sourceWatermark: Bitmap,
        private val fallbackVideoWidth: Int,
        private val fallbackVideoHeight: Int
    ) : BitmapOverlay() {

        private var configuredVideoSize: Size? = null
        private var fittedBitmap: Bitmap? = null
        private var overlaySettings: OverlaySettings = OverlaySettings.Builder()
            .setAlphaScale(1.0f)
            .build()

        override fun configure(videoSize: Size) {
            super.configure(videoSize)
            if (configuredVideoSize == videoSize && fittedBitmap != null) return
            configuredVideoSize = videoSize
            rebuildFittedBitmap(videoSize.width, videoSize.height)
        }

        override fun getBitmap(presentationTimeUs: Long): Bitmap {
            fittedBitmap?.let { if (!it.isRecycled) return it }
            val w = configuredVideoSize?.width ?: fallbackVideoWidth
            val h = configuredVideoSize?.height ?: fallbackVideoHeight
            return rebuildFittedBitmap(w, h)
        }

        override fun getOverlaySettings(presentationTimeUs: Long): OverlaySettings = overlaySettings

        override fun release() {
            super.release()
            fittedBitmap?.let { bmp ->
                if (bmp !== sourceWatermark && !bmp.isRecycled) {
                    bmp.recycle()
                }
            }
            fittedBitmap = null
        }

        private fun rebuildFittedBitmap(videoW: Int, videoH: Int): Bitmap {
            if (videoW <= 0 || videoH <= 0) {
                overlaySettings = OverlaySettings.Builder().setAlphaScale(1.0f).build()
                fittedBitmap = sourceWatermark
                return sourceWatermark
            }

            val maxSide = max(videoW, videoH)
            val downscale = if (maxSide > MAX_OVERLAY_DIM) MAX_OVERLAY_DIM.toFloat() / maxSide else 1.0f
            val canvasW = (videoW * downscale).roundToInt().coerceAtLeast(1)
            val canvasH = (videoH * downscale).roundToInt().coerceAtLeast(1)

            val out = renderWatermarkIntoExactCanvas(sourceWatermark, canvasW, canvasH)

            val scaleX = videoW.toFloat() / out.width.toFloat().coerceAtLeast(1f)
            val scaleY = videoH.toFloat() / out.height.toFloat().coerceAtLeast(1f)
            overlaySettings = OverlaySettings.Builder()
                .setAlphaScale(1.0f)
                .setScale(scaleX, scaleY)
                .build()

            fittedBitmap?.let { old ->
                if (old !== sourceWatermark && old !== out && !old.isRecycled) {
                    old.recycle()
                }
            }
            fittedBitmap = out
            return out
        }
    }

    internal fun renderWatermarkIntoExactCanvas(
        watermark: Bitmap,
        canvasW: Int,
        canvasH: Int
    ): Bitmap {
        val out = try {
            Bitmap.createBitmap(canvasW, canvasH, Bitmap.Config.ARGB_8888)
        } catch (_: OutOfMemoryError) {
            try {
                Bitmap.createBitmap(
                    (canvasW / 2).coerceAtLeast(1),
                    (canvasH / 2).coerceAtLeast(1),
                    Bitmap.Config.ARGB_8888
                )
            } catch (_: OutOfMemoryError) {
                return watermark
            }
        }
        val outW = out.width
        val outH = out.height
        val canvas = Canvas(out)
        canvas.drawColor(Color.TRANSPARENT)

        val videoAspect = outW.toFloat() / outH.toFloat()
        val wmAspect = watermark.width.toFloat() / watermark.height.toFloat()

        val safeW = outW * 0.94f
        val safeH = outH * 0.94f
        val scale = minOf(safeW / watermark.width.toFloat(), safeH / watermark.height.toFloat())
        val drawW = watermark.width * scale
        val drawH = watermark.height * scale
        val left = (outW - drawW) / 2f
        val top = if (videoAspect < wmAspect) {
            (outH - drawH) * 0.56f
        } else {
            (outH - drawH) / 2f
        }

        canvas.drawBitmap(
            watermark,
            null,
            RectF(left, top, left + drawW, top + drawH),
            Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        )
        return out
    }

    private fun readVideoDisplaySize(context: Context, uri: Uri): Pair<Int, Int> {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, uri)
            val w = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
            val h = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
            val rot = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            if (rot == 90 || rot == 270) h to w else w to h
        } catch (_: Exception) {
            0 to 0
        } finally {
            runCatching { retriever.release() }
        }
    }

    fun shareVideoFile(context: Context, videoFile: File) {
        try {
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                videoFile
            )
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "video/mp4"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_TEXT, "Jump rope workout tracked with Jumpvex AI!")
                clipData = ClipData.newRawUri(null, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                if (context !is Activity) {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            }
            val chooser = Intent.createChooser(intent, "Share Workout Video").apply {
                if (context !is Activity) {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            }
            context.startActivity(chooser)
        } catch (e: Exception) {
            Log.w("VideoWatermarkExporter", "Failed to share exported video", e)
        }
    }

    private fun saveVideoToGallery(
        context: Context,
        videoFile: File,
        isCancelled: () -> Boolean = { false }
    ): Boolean {
        if (isCancelled()) return false
        val displayName = "Jumpvex_${System.currentTimeMillis()}.mp4"
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/Jumpvex")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val resolver = context.contentResolver
                val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return false
                try {
                    if (isCancelled()) {
                        throw CancellationException("Video export cancelled before gallery write")
                    }
                    val stream = resolver.openOutputStream(uri)
                        ?: throw java.io.IOException("Unable to open MediaStore output")
                    stream.use { out ->
                        FileInputStream(videoFile).use { input ->
                            val buf = ByteArray(64 * 1024)
                            while (true) {
                                if (isCancelled()) {
                                    throw CancellationException("Video export cancelled during gallery copy")
                                }
                                val read = input.read(buf)
                                if (read <= 0) break
                                out.write(buf, 0, read)
                            }
                            out.flush()
                        }
                    }
                    if (isCancelled()) {
                        throw CancellationException("Video export cancelled before gallery publish")
                    }
                    values.clear()
                    values.put(MediaStore.Video.Media.IS_PENDING, 0)
                    if (resolver.update(uri, values, null, null) <= 0) {
                        throw java.io.IOException("Unable to publish MediaStore video")
                    }
                    true
                } catch (_: Throwable) {
                    runCatching { resolver.delete(uri, null, null) }
                    false
                }
            } else {
                @Suppress("DEPRECATION")
                val dir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES),
                    "Jumpvex"
                )
                dir.mkdirs()
                val dest = File(dir, displayName)
                try {
                    FileInputStream(videoFile).use { input ->
                        FileOutputStream(dest).use { out ->
                            val buf = ByteArray(64 * 1024)
                            while (true) {
                                if (isCancelled()) {
                                    throw CancellationException("Video export cancelled during gallery copy")
                                }
                                val read = input.read(buf)
                                if (read <= 0) break
                                out.write(buf, 0, read)
                            }
                            out.flush()
                        }
                    }
                    if (isCancelled()) {
                        throw CancellationException("Video export cancelled before media scan")
                    }
                    MediaScannerConnection.scanFile(
                        context.applicationContext,
                        arrayOf(dest.absolutePath),
                        arrayOf("video/mp4"),
                        null
                    )
                    true
                } catch (_: Throwable) {
                    runCatching { dest.delete() }
                    false
                }
            }
        } catch (_: Throwable) {
            false
        }
    }
}
