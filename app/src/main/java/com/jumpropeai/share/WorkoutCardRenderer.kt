package com.jumpropeai.share

import android.app.Activity
import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.media.MediaScannerConnection
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import com.jumpropeai.ui.shared.SkeletonStyleRenderer
import com.jumpropeai.video.VideoTelemetryEvent
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

enum class CardTheme(val label: String) {
    DARK_POSTER("Dark Poster"),
    TRANSPARENT_STICKER("PNG Sticker"),
    PHOTO_BACKDROP("Photo Backdrop")
}

/**
 * Single unified Jumpvex watermark & telemetry identity ([UI-10]).
 * Replaces all 5 legacy third-party templates with the official Deep Midnight + Ice Mint system.
 */
enum class WatermarkTemplate(val label: String) {
    JUMPVEX_SIGNATURE("Jumpvex Signature")
}

internal data class HudPlacement(
    val fitScale: Float,
    val offsetLeft: Float,
    val offsetTop: Float,
    val drawW: Float,
    val drawH: Float
)

internal fun computeProportionalHudPlacement(
    canvasW: Int,
    canvasH: Int,
    template: WatermarkTemplate = WatermarkTemplate.JUMPVEX_SIGNATURE,
    virtualWidth: Float = 1080f,
    virtualHeight: Float = 1350f
): HudPlacement {
    val w = canvasW.coerceAtLeast(1).toFloat()
    val h = canvasH.coerceAtLeast(1).toFloat()
    val videoAspect = w / h
    val isLandscape = videoAspect > 1.15f
    val isTallPortrait = videoAspect < 0.72f

    val marginFrac = if (isLandscape) 0.04f else 0.035f
    val safeW = w * (1f - 2f * marginFrac)
    val safeH = h * (1f - 2f * marginFrac)
    val baseFit = minOf(safeW / virtualWidth, safeH / virtualHeight)
    val fitScale = if (isLandscape) baseFit * 0.90f else baseFit
    val drawW = virtualWidth * fitScale
    val drawH = virtualHeight * fitScale

    val offsetLeft = (w - drawW) / 2f
    val offsetTop = when {
        isTallPortrait -> (h - drawH - h * 0.045f).coerceAtLeast(h * marginFrac)
        else -> (h - drawH - h * marginFrac).coerceAtLeast(h * marginFrac)
    }
    return HudPlacement(fitScale, offsetLeft, offsetTop, drawW, drawH)
}

internal data class EdgeAnchoredHudLayout(
    val unitScale: Float,
    val marginX: Float,
    val marginTop: Float,
    val marginBottom: Float,
    val logoSize: Float,
    val bottomAnchorY: Float
)

/**
 * Resolution-independent edge-anchored HUD layout for dynamic video exports across EVERY aspect ratio
 * (9:16, 9:20, 4:5, 1:1, 16:9) and resolution (720p, 1080p, 4K) with 9:16 safe-zone padding (>= 48dp top, >= 16dp left).
 */
internal fun computeEdgeAnchoredHudLayout(
    canvasW: Int,
    canvasH: Int,
    overlayScale: Float = 1.0f
): EdgeAnchoredHudLayout {
    val w = canvasW.coerceAtLeast(1).toFloat()
    val h = canvasH.coerceAtLeast(1).toFloat()
    val shortSide = minOf(w, h)
    val sliderClamped = overlayScale.coerceIn(0.60f, 1.30f)
    val userMult = 0.78f + ((sliderClamped - 0.60f) / 0.70f) * 0.34f // 0.78x .. 1.12x (1.0 -> ~0.97x)
    val unitScale = (shortSide / 1080f) * userMult
    val safe = VideoExportPolicy.computeSafeZonePadding(canvasW, canvasH)
    val marginX = maxOf(w * 0.044f, 24f * unitScale, safe.leftPx)
    val marginTop = maxOf(h * 0.038f, 24f * unitScale, safe.topPx)
    val marginBottom = maxOf(h * 0.034f, 24f * unitScale, safe.bottomPx)
    val logoSize = 88f * unitScale
    val bottomAnchorY = h - marginBottom
    return EdgeAnchoredHudLayout(
        unitScale = unitScale,
        marginX = marginX,
        marginTop = marginTop,
        marginBottom = marginBottom,
        logoSize = logoSize,
        bottomAnchorY = bottomAnchorY
    )
}

/**
 * Official Jumpvex Share Card & Broadcast-Grade Dynamic Telemetry Renderer ([UI-10]).
 *
 * Unified single-identity design system:
 * - Deep Midnight (`#0D1321` / `#151D2E`) + Ice Mint (`#2EE59D`) + Sky Mint (`#38BDF8`) + Frost White (`#F8FAFC`)
 * - Official Golden Ratio (`phi = 1.618`) `JV` vector monogram
 * - Zero-GC pre-allocated Paint/Path/RectF buffers for Media3 dynamic video exports
 */
object WorkoutCardRenderer {

    private const val WIDTH = 1080
    private const val HEIGHT = 1350

    private val COLOR_ICE_MINT = Color.parseColor("#2EE59D")
    private val COLOR_SKY_MINT = Color.parseColor("#38BDF8")
    private val COLOR_DEEP_MIDNIGHT = Color.parseColor("#0D1321")
    private val COLOR_MIDNIGHT_SURFACE = Color.parseColor("#151D2E")
    private val COLOR_FROST_WHITE = Color.parseColor("#F8FAFC")
    private val COLOR_MUTED_SLATE = Color.parseColor("#94A3B8")
    private val COLOR_CORAL_WARN = Color.parseColor("#FB7185")
    private val COLOR_AMBER_SPRINT = Color.parseColor("#FBBF24")

    // Pre-allocated Zero-GC drawing primitives reused across Media3 video frames
    private val scratchRect = RectF()
    private val scratchRect2 = RectF()
    private val scratchBarRect = RectF()
    private val scratchArcRect = RectF()
    private val scratchPath = Path()
    private val scratchSplits = IntArray(VideoExportPolicy.SIGNATURE_SPLIT_COUNT)
    private val scratchSparkline = FloatArray(VideoExportPolicy.SIGNATURE_SPARKLINE_POINTS)

    private val scratchFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val scratchStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val scratchTextPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val scratchBitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    private val jLogoPath = Path().apply {
        moveTo(236.25f, 143.21f)
        lineTo(263.63f, 204.42f)
        lineTo(163.97f, 427.26f)
        lineTo(91.64f, 265.54f)
        lineTo(146.39f, 265.54f)
        lineTo(163.97f, 304.85f)
        close()
    }
    private val vLogoPath = Path().apply {
        moveTo(244.83f, 115.62f)
        lineTo(299.57f, 115.62f)
        lineTo(325.69f, 174.02f)
        lineTo(365.61f, 84.74f)
        lineTo(420.36f, 84.74f)
        lineTo(325.69f, 296.43f)
        close()
    }
    private val logoBounds = RectF(0f, 0f, 512f, 512f)

    private val typefaceBold = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    private val typefaceMonoBold = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    private val dateFormatter = SimpleDateFormat("dd MMM yyyy", Locale.US)

    @Synchronized
    fun renderCard(
        session: WorkoutSession,
        theme: CardTheme,
        template: WatermarkTemplate = WatermarkTemplate.JUMPVEX_SIGNATURE,
        backdropBitmap: Bitmap? = null,
        styleLabel: String? = null,
        overlayScale: Float = 1.0f
    ): Bitmap {
        val bmp = Bitmap.createBitmap(WIDTH, HEIGHT, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)

        when (theme) {
            CardTheme.TRANSPARENT_STICKER -> canvas.drawColor(Color.TRANSPARENT)
            CardTheme.PHOTO_BACKDROP -> {
                if (backdropBitmap != null && !backdropBitmap.isRecycled) {
                    drawCenterCropBitmap(canvas, backdropBitmap, WIDTH, HEIGHT)
                    drawSignatureScrim(canvas)
                } else {
                    drawDarkPosterBackground(canvas)
                }
            }
            CardTheme.DARK_POSTER -> drawDarkPosterBackground(canvas)
        }

        val sliderClamped = overlayScale.coerceIn(0.60f, 1.30f)
        val safeScale = if (sliderClamped <= 1.0f) {
            0.56f + ((sliderClamped - 0.60f) / 0.40f) * 0.32f
        } else {
            0.88f + ((sliderClamped - 1.00f) / 0.30f) * 0.12f
        }
        canvas.save()
        canvas.scale(safeScale, safeScale, WIDTH * 0.50f, HEIGHT * 0.78f)
        drawJumpvexSignaturePoster(
            canvas = canvas,
            jumpCount = session.jumpCount,
            rpm = session.averageRpm,
            peakRpm = session.peakRpm,
            durationMs = session.durationMs,
            calories = session.estimatedCalories,
            streak = session.bestStreak,
            formScore = session.formScore,
            timestampMillis = session.timestampMillis,
            badgeSubtitle = buildTrickOrStyleTag(session, styleLabel)
        )
        canvas.restore()
        return bmp
    }

    /**
     * Renders a frame-accurate live animated Jumpvex Signature telemetry overlay into a reusable
     * [targetBitmap] (`canvasW` x `canvasH`) at [presentationTimeMs] with zero Bitmap allocations.
     */
    @Synchronized
    fun renderDynamicTelemetryFrame(
        targetBitmap: Bitmap,
        session: WorkoutSession,
        events: List<VideoTelemetryEvent>,
        presentationTimeMs: Long,
        totalDurationMs: Long,
        template: WatermarkTemplate = WatermarkTemplate.JUMPVEX_SIGNATURE,
        overlayScale: Float,
        clearCanvas: Boolean = true,
        reusableCanvas: Canvas? = null,
        hudPreset: HudPositionPreset = HudPositionPreset.BOTTOM_CARD,
        watermarkMode: WatermarkVisibilityMode = WatermarkVisibilityMode.INTRO_AND_MILESTONE,
        styleLabel: String? = null
    ) {
        val canvasW = targetBitmap.width
        val canvasH = targetBitmap.height
        val canvas = reusableCanvas ?: Canvas(targetBitmap)
        if (clearCanvas) {
            canvas.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)
        }

        val hasEvents = events.isNotEmpty()
        val idx = if (hasEvents) findLastEventAtOrBefore(events, presentationTimeMs) else -1
        val latestEv = if (idx >= 0) events[idx] else null
        val liveJumps = if (hasEvents) (latestEv?.jumpNumber ?: 0) else session.jumpCount
        val sinceJumpMs = if (latestEv != null) (presentationTimeMs - latestEv.timestampMs) else 10_000L
        val liveRpm = when {
            !hasEvents -> session.averageRpm
            latestEv == null -> 0
            sinceJumpMs > 3_000L -> 0
            else -> latestEv.currentRpm
        }
        val liveStreak = when {
            !hasEvents -> session.bestStreak
            latestEv == null -> 0
            sinceJumpMs > 2_400L -> 0
            else -> latestEv.currentStreak
        }
        val liveCalories = if (hasEvents) (latestEv?.calories ?: 0.0) else session.estimatedCalories
        val liveMoveLabel = when {
            !hasEvents -> buildTrickOrStyleTag(session, styleLabel)
            latestEv != null && sinceJumpMs <= 1_800L -> latestEv.move.label.uppercase(Locale.US)
            else -> "JUMPVEX AI"
        }
        val popBoost = if (hasEvents && sinceJumpMs in 0L..180L) {
            1f - (sinceJumpMs / 180f)
        } else {
            0f
        }
        val effectiveDurationMs = if (hasEvents) {
            presentationTimeMs.coerceAtMost(totalDurationMs)
        } else {
            session.durationMs.coerceAtLeast(0L)
        }
        val watermarkAlpha = VideoExportPolicy.computeWatermarkAlpha(
            mode = watermarkMode,
            presentationTimeMs = presentationTimeMs,
            totalDurationMs = totalDurationMs,
            events = events
        )
        val snapshot = VideoExportPolicy.computeSignatureTelemetrySnapshot(
            events = events,
            presentationTimeMs = presentationTimeMs,
            totalDurationMs = totalDurationMs,
            splitsOut = scratchSplits,
            sparklineOut = scratchSparkline
        )

        drawEdgeAnchoredDynamicHud(
            canvas = canvas,
            canvasW = canvasW,
            canvasH = canvasH,
            hudPreset = hudPreset,
            watermarkAlpha = watermarkAlpha,
            overlayScale = overlayScale,
            session = session,
            snapshot = snapshot,
            jumpCount = liveJumps,
            rpm = liveRpm,
            durationMs = effectiveDurationMs,
            calories = liveCalories,
            streak = liveStreak,
            badgeSubtitle = liveMoveLabel,
            jumpPopBoost = popBoost
        )
    }

    /**
     * Renders a fast 1-frame Video Export preview showing the selected [HudPositionPreset],
     * Safe-Zone top-left Jumpvex Signature watermark, visual mode, and skeleton overlay before Media3.
     */
    @Synchronized
    fun renderVideoHudPreviewFrame(
        context: Context,
        session: WorkoutSession,
        backdropBitmap: Bitmap? = null,
        poseFrames: List<PoseFrame> = emptyList(),
        telemetryEvents: List<VideoTelemetryEvent> = emptyList(),
        exportConfig: VideoExportConfig = VideoExportConfig(),
        template: WatermarkTemplate = WatermarkTemplate.JUMPVEX_SIGNATURE,
        overlayScale: Float = 1.0f,
        styleLabel: String? = null
    ): Bitmap {
        val samplePose = poseFrames.firstOrNull { it.imageWidth > 0 && it.imageHeight > 0 }
        val aspect = when {
            backdropBitmap != null && !backdropBitmap.isRecycled && backdropBitmap.height > 0 ->
                (backdropBitmap.width.toFloat() / backdropBitmap.height.toFloat()).coerceIn(0.45f, 2.2f)
            samplePose != null ->
                (samplePose.imageWidth.toFloat() / samplePose.imageHeight.toFloat()).coerceIn(0.45f, 2.2f)
            else -> 9f / 16f
        }
        val (outW, outH) = if (aspect <= 1f) {
            val w = 540
            val h = (w / aspect).roundToInt().coerceIn(540, 960)
            w to h
        } else {
            val w = 640
            val h = (w / aspect).roundToInt().coerceIn(320, 640)
            w to h
        }

        val bmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)

        when {
            exportConfig.visualMode == ExportVisualMode.SKELETON_ONLY -> {
                canvas.drawColor(exportConfig.skeletonBackdrop.colorInt, PorterDuff.Mode.SRC)
            }
            backdropBitmap != null && !backdropBitmap.isRecycled -> {
                drawCenterCropBitmap(canvas, backdropBitmap, outW, outH)
            }
            else -> {
                drawDarkPosterBackground(canvas, outW, outH)
            }
        }

        val isPoseActive = exportConfig.visualMode != ExportVisualMode.VIDEO_CLEAN && poseFrames.isNotEmpty()
        if (isPoseActive) {
            val repPose = poseFrames[poseFrames.size / 2]
            val isAirborne = telemetryEvents.any { abs(it.timestampMs - repPose.timestampMs) <= 110L }
            val renderer = SkeletonStyleRenderer()
            val w = outW.toFloat()
            val h = outH.toFloat()
            when (exportConfig.visualMode) {
                ExportVisualMode.VIDEO_FULL_POSE,
                ExportVisualMode.SKELETON_ONLY -> {
                    scratchRect.set(0f, 0f, w, h)
                    val isSkeletonOnly = exportConfig.visualMode == ExportVisualMode.SKELETON_ONLY
                    val useFitCenter = isSkeletonOnly || backdropBitmap == null || backdropBitmap.isRecycled
                    renderer.draw(
                        canvas = canvas,
                        frame = repPose,
                        destRect = scratchRect,
                        style = exportConfig.skeletonStyle,
                        isAirborne = isAirborne,
                        fitCenter = useFitCenter,
                        isLiveFrontCamera = false,
                        hologramOpacity = if (isSkeletonOnly) 1.0f else SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY,
                        signatureGender = exportConfig.signatureGender
                    )
                }
                ExportVisualMode.VIDEO_CORNER_SKELETON -> {
                    // [UI-14] Top-Right Transparent-Box Corner Skeleton PiP (100% solid skeleton, transparent box)
                    val hudLayout = computeEdgeAnchoredHudLayout(outW, outH, overlayScale)
                    val pipCoords = FloatArray(SkeletonCoordinateMapper.PIP_RECT_ARRAY_SIZE)
                    if (SkeletonCoordinateMapper.computeTopRightCornerPipRect(
                            canvasWidth = w,
                            canvasHeight = h,
                            marginRight = hudLayout.marginX,
                            marginTop = hudLayout.marginTop,
                            outRect = pipCoords
                        )
                    ) {
                        val left = pipCoords[SkeletonCoordinateMapper.PIP_LEFT]
                        val top = pipCoords[SkeletonCoordinateMapper.PIP_TOP]
                        val right = pipCoords[SkeletonCoordinateMapper.PIP_RIGHT]
                        val bottom = pipCoords[SkeletonCoordinateMapper.PIP_BOTTOM]
                        scratchRect.set(left, top, right, bottom)
                        val cornerR = (w * 0.018f).coerceIn(8f, 24f)
                        canvas.drawRoundRect(
                            scratchRect,
                            cornerR,
                            cornerR,
                            configureStroke((w * 0.0022f).coerceIn(1.2f, 3.2f), Color.argb(140, 32, 224, 200))
                        )
                        val pad = (right - left) * 0.05f
                        scratchRect2.set(left + pad, top + pad, right - pad, bottom - pad)
                        val pipClipSave = canvas.save()
                        try {
                            canvas.clipRect(scratchRect)
                            renderer.draw(
                                canvas = canvas,
                                frame = repPose,
                                destRect = scratchRect2,
                                style = exportConfig.skeletonStyle,
                                isAirborne = isAirborne,
                                fitCenter = true,
                                isLiveFrontCamera = false,
                                hologramOpacity = 1.0f,
                                signatureGender = exportConfig.signatureGender,
                                autoFrameToDest = true
                            )
                        } finally {
                            canvas.restoreToCount(pipClipSave)
                        }
                    }
                }
                ExportVisualMode.VIDEO_CLEAN -> Unit
            }
        }

        if (exportConfig.showHud) {
            val totalDur = session.durationMs.coerceAtLeast(3_000L)
            val previewTimeMs = if (telemetryEvents.isNotEmpty()) {
                (totalDur * 0.55f).toLong().coerceIn(1_200L, (totalDur - 3_000L).coerceAtLeast(1_200L))
            } else {
                1_000L
            }
            renderDynamicTelemetryFrame(
                targetBitmap = bmp,
                session = session,
                events = telemetryEvents,
                presentationTimeMs = previewTimeMs,
                totalDurationMs = totalDur,
                template = template,
                overlayScale = overlayScale,
                clearCanvas = false,
                reusableCanvas = canvas,
                hudPreset = exportConfig.hudPreset,
                watermarkMode = exportConfig.watermarkMode,
                styleLabel = styleLabel
            )
        }
        return bmp
    }

    /**
     * Signature top-left Jumpvex Identity Pill (Deep Midnight surface + Ice Mint hairline + Golden Ratio JV mark).
     */
    private fun drawTopLeftBrandHeader(
        canvas: Canvas,
        canvasW: Float,
        layout: EdgeAnchoredHudLayout,
        rightTag: String?,
        watermarkAlpha: Float = 1.0f
    ) {
        if (watermarkAlpha <= 0.01f) return
        val s = layout.unitScale
        val logoSize = layout.logoSize * 0.78f
        val left = layout.marginX
        val top = layout.marginTop
        val pillH = logoSize + 18f * s

        val needsLayer = watermarkAlpha < 0.99f
        val saveCount = if (needsLayer) {
            canvas.saveLayerAlpha(
                0f,
                0f,
                canvasW,
                top + pillH + 20f * s,
                (watermarkAlpha * 255f).roundToInt().coerceIn(0, 255)
            )
        } else {
            -1
        }
        try {
            val wordPaint = configureText(30f * s, COLOR_FROST_WHITE, bold = true, letterSpace = 0.10f, shadow = false)
            val wordW = wordPaint.measureText("JUMPVEX")
            val pillW = logoSize + 18f * s + wordW + 26f * s
            val pillR = pillH * 0.34f

            scratchRect.set(left, top, left + pillW, top + pillH)
            canvas.drawRoundRect(scratchRect, pillR, pillR, configureFill(205, 13, 19, 33))
            canvas.drawRoundRect(scratchRect, pillR, pillR, configureStroke((1.8f * s).coerceAtLeast(1.2f), Color.argb(185, 46, 229, 157)))

            drawJumpvexLogoBadge(canvas, left + 9f * s, top + 9f * s, logoSize)

            val wordX = left + 9f * s + logoSize + 14f * s
            val baselineY = top + pillH * 0.64f
            canvas.drawText("JUMPVEX", wordX, baselineY, wordPaint)

            if (!rightTag.isNullOrBlank()) {
                val tagPaint = configureText(20f * s, COLOR_ICE_MINT, bold = true, align = Paint.Align.RIGHT, letterSpace = 0.06f, shadow = false)
                val tagW = tagPaint.measureText(rightTag)
                val tagPadX = 16f * s
                val tagRight = canvasW - layout.marginX
                val tagLeft = (tagRight - tagW - tagPadX * 2f).coerceAtLeast(left + pillW + 14f * s)
                if (tagRight - tagLeft >= tagW + tagPadX) {
                    scratchRect2.set(tagLeft, top + 6f * s, tagRight, top + pillH - 6f * s)
                    canvas.drawRoundRect(scratchRect2, pillR * 0.8f, pillR * 0.8f, configureFill(175, 13, 19, 33))
                    canvas.drawRoundRect(scratchRect2, pillR * 0.8f, pillR * 0.8f, configureStroke((1.4f * s).coerceAtLeast(1f), Color.argb(115, 46, 229, 157)))
                    canvas.drawText(rightTag, tagRight - tagPadX, baselineY - 1f * s, tagPaint)
                }
            }
        } finally {
            if (saveCount >= 0) {
                canvas.restoreToCount(saveCount)
            }
        }
    }

    private fun drawEdgeAnchoredDynamicHud(
        canvas: Canvas,
        canvasW: Int,
        canvasH: Int,
        hudPreset: HudPositionPreset,
        watermarkAlpha: Float,
        overlayScale: Float,
        session: WorkoutSession,
        snapshot: SignatureTelemetrySnapshot,
        jumpCount: Int,
        rpm: Int,
        durationMs: Long,
        calories: Double,
        streak: Int,
        badgeSubtitle: String,
        jumpPopBoost: Float
    ) {
        val w = canvasW.toFloat()
        val h = canvasH.toFloat()
        val layout = computeEdgeAnchoredHudLayout(canvasW, canvasH, overlayScale)
        val s = layout.unitScale


        val liveHudAlpha = (watermarkAlpha * (1f - snapshot.finalScoreAlpha)).coerceIn(0f, 1f)
        if (liveHudAlpha > 0.01f) {
            val hudSave = if (liveHudAlpha < 0.999f) {
                canvas.saveLayerAlpha(0f, 0f, w, h, (liveHudAlpha * 255f).roundToInt().coerceIn(0, 255))
            } else {
                -1
            }
            try {
                when (hudPreset) {
                    HudPositionPreset.TOP_STACK -> {
                        drawTopLeftBrandHeader(canvas, w, layout, rightTag = null, watermarkAlpha = liveHudAlpha)
                        val p = VideoExportPolicy.computeHudPresetRect(canvasW, canvasH, HudPositionPreset.TOP_STACK, overlayScale)
                        drawSignatureCompactCard(
                            canvas = canvas,
                            left = p.left,
                            top = p.top,
                            right = p.right,
                            bottom = p.bottom,
                            s = s,
                            jumpCount = jumpCount,
                            rpm = rpm,
                            rhythmPct = snapshot.rhythmConsistencyPct,
                            durationMs = durationMs,
                            streak = streak,
                            jumpPopBoost = jumpPopBoost
                        )
                    }

                    HudPositionPreset.MINIMAL_CORNER -> {
                        drawTopLeftBrandHeader(canvas, w, layout, rightTag = null, watermarkAlpha = liveHudAlpha)
                        val p = VideoExportPolicy.computeHudPresetRect(canvasW, canvasH, HudPositionPreset.MINIMAL_CORNER, overlayScale)
                        drawSignatureMinimalPill(
                            canvas = canvas,
                            left = p.left,
                            top = p.top,
                            right = p.right,
                            bottom = p.bottom,
                            s = s,
                            jumpCount = jumpCount,
                            rpm = rpm,
                            durationMs = durationMs,
                            badgeSubtitle = badgeSubtitle,
                            jumpPopBoost = jumpPopBoost
                        )
                    }

                    HudPositionPreset.BOTTOM_CARD -> {
                        drawTopLeftBrandHeader(canvas, w, layout, rightTag = null, watermarkAlpha = liveHudAlpha)
                        val p = VideoExportPolicy.computeHudPresetRect(canvasW, canvasH, HudPositionPreset.BOTTOM_CARD, overlayScale)
                        drawSignatureBottomDeck(
                            canvas = canvas,
                            left = p.left,
                            top = p.top,
                            right = p.right,
                            bottom = p.bottom,
                            s = s,
                            snapshot = snapshot,
                            jumpCount = jumpCount,
                            rpm = rpm,
                            durationMs = durationMs,
                            calories = calories,
                            streak = streak,
                            jumpPopBoost = jumpPopBoost
                        )
                    }
                }
            } finally {
                if (hudSave >= 0) {
                    canvas.restoreToCount(hudSave)
                }
            }
        }

        if (snapshot.finalScoreAlpha > 0.01f) {
            drawFinalScoreSummaryCard(
                canvas = canvas,
                canvasW = w,
                canvasH = h,
                s = s,
                session = session,
                snapshot = snapshot,
                alpha = snapshot.finalScoreAlpha
            )
        }
    }

    /**
     * G5: Phi Apex Flagship Bottom Telemetry Deck (Deep Midnight + Ice Mint + Golden Ratio):
     * - Left: Fixed-width centered Jump Box (100+/1000+ safe, zero layout shift) + On-Pace & Hz physics
     * - Center: Enlarged Area-Sparkline + 6x5s split bars + Rhythm % & Airtime ms
     * - Right: Enlarged Dual Concentric Arc (RPM outer + Rhythm % inner) with centered RPM readout
     */
    private fun drawSignatureBottomDeck(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        s: Float,
        snapshot: SignatureTelemetrySnapshot,
        jumpCount: Int,
        rpm: Int,
        durationMs: Long,
        calories: Double,
        streak: Int,
        jumpPopBoost: Float
    ) {
        val deckW = (right - left).coerceAtLeast(1f)
        val deckH = (bottom - top).coerceAtLeast(1f)
        val cornerR = (22f * s).coerceIn(12f, 28f)

        scratchRect.set(left, top, right, bottom)
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureFill(192, 13, 19, 33))
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureStroke((1.5f * s).coerceAtLeast(1f), Color.argb(115, 46, 229, 157)))

        // Signature 3dp Ice Mint vertical left accent bar
        val accentBarW = (4f * s).coerceAtLeast(2.5f)
        val accentInsetY = (14f * s).coerceAtMost(deckH * 0.25f)
        scratchRect2.set(left + 2f * s, top + accentInsetY, left + 2f * s + accentBarW, bottom - accentInsetY)
        canvas.drawRoundRect(scratchRect2, accentBarW * 0.5f, accentBarW * 0.5f, configureFillColor(COLOR_ICE_MINT))

        val padX = 18f * s
        val padY = 14f * s
        val innerLeft = left + padX + 4f * s
        val innerRight = right - padX
        val innerTop = top + padY
        val innerBottom = bottom - padY
        val innerW = (innerRight - innerLeft).coerceAtLeast(60f * s)
        val innerH = (innerBottom - innerTop).coerceAtLeast(40f * s)

        val isSprint = rpm >= 170
        val primaryAccent = if (isSprint) COLOR_AMBER_SPRINT else COLOR_ICE_MINT

        // 1. Left Fixed-Width Centered Jump Box (strictly fixed width -> zero shift on 100+ / 1000+)
        val heroBoxW = (innerW * 0.27f).coerceAtLeast(64f * s)
        val heroBoxH = (innerH * 0.64f).coerceAtLeast(28f * s)
        scratchRect2.set(innerLeft, innerTop, innerLeft + heroBoxW, innerTop + heroBoxH)
        val boxCorner = (12f * s).coerceIn(8f, 18f)
        canvas.drawRoundRect(scratchRect2, boxCorner, boxCorner, configureFill(155, 15, 23, 42))
        canvas.drawRoundRect(scratchRect2, boxCorner, boxCorner, configureStroke((1.2f * s).coerceAtLeast(1f), Color.argb(72, 46, 229, 157)))

        val jumpStr = jumpCount.toString()
        val baseHeroSize = minOf((62f + jumpPopBoost * 5f) * s, heroBoxH * 0.78f)
        val heroSize = fitTextSize(jumpStr, heroBoxW * 0.84f, baseHeroSize, 18f * s)
        val heroColor = if (jumpPopBoost > 0.25f) primaryAccent else COLOR_FROST_WHITE
        canvas.drawText(
            jumpStr,
            scratchRect2.centerX(),
            scratchRect2.centerY() + heroSize * 0.35f,
            configureText(heroSize, heroColor, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
        )

        // Subtle live pulse dot in top-right corner of the Jump Box
        val dotR = (if (jumpPopBoost > 0.2f) 4.2f else 2.8f) * s
        val dotColor = if (jumpPopBoost > 0.2f) primaryAccent else Color.argb(140, 148, 163, 184)
        canvas.drawCircle(scratchRect2.right - 9f * s, scratchRect2.top + 9f * s, dotR, configureFillColor(dotColor))

        // Physics & On-Pace subtitle centered below the Jump Box
        val freqHz = rpm / 60f
        val paceText = if (snapshot.onPaceTargetJumps > 0) {
            val deltaSign = if (snapshot.paceDeltaRpm >= 0) "+" else ""
            "$deltaSign${snapshot.paceDeltaRpm} PACE · ${String.format(Locale.US, "%.1f", freqHz)}Hz"
        } else {
            "${String.format(Locale.US, "%.0f", calories)} KCAL · ${String.format(Locale.US, "%.1f", freqHz)}Hz"
        }
        val paceColor = if (snapshot.paceDeltaRpm < -8) COLOR_CORAL_WARN else primaryAccent
        val paceSize = fitTextSize(paceText, heroBoxW * 0.96f, 14.5f * s, 9.5f * s)
        canvas.drawText(
            paceText,
            scratchRect2.centerX(),
            innerBottom - 3f * s,
            configureText(paceSize, paceColor, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
        )

        // 3. Right Fixed-Width Enlarged Dual Concentric Arc (reserve bounds before Center)
        val rightBoxW = (innerW * 0.23f).coerceAtLeast(56f * s)
        val rightBoxLeft = innerRight - rightBoxW

        // 2. Center Enlarged Telemetry: Area-Sparkline + 6x5s Split Bars (strictly bounded)
        val colGap = 14f * s
        val centerLeft = innerLeft + heroBoxW + colGap
        val centerRight = (rightBoxLeft - colGap).coerceAtLeast(centerLeft + 48f * s)
        val centerW = (centerRight - centerLeft).coerceAtLeast(40f * s)

        val rhythmPct = snapshot.rhythmConsistencyPct
        val rhythmStr = if (rhythmPct > 0) "RHY $rhythmPct%" else "RHY --"
        val airtimeMs = if (rpm > 0) ((60_000f / rpm.toFloat()) * 0.42f).roundToInt().coerceIn(80, 320) else 0
        val airtimeStr = if (airtimeMs > 0) "${airtimeMs}ms" else formatDuration(durationMs)
        val microLabelSize = 13f * s
        canvas.drawText(
            rhythmStr,
            centerLeft,
            innerTop + microLabelSize,
            configureText(microLabelSize, COLOR_SKY_MINT, bold = true, mono = true, shadow = false)
        )
        canvas.drawText(
            airtimeStr,
            centerRight,
            innerTop + microLabelSize,
            configureText(microLabelSize, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.RIGHT, mono = true, shadow = false)
        )

        val sparkTop = innerTop + microLabelSize + 6f * s
        val sparkH = (innerH * 0.42f).coerceAtLeast(22f * s)
        val sparkBottom = sparkTop + sparkH
        drawAreaSparkline(canvas, centerLeft, sparkTop, centerW, sparkH, snapshot, primaryAccent, s)

        // 6 x 5-Second Split Bars
        val splitTop = sparkBottom + 8f * s
        val splitBottom = innerBottom - 14f * s
        val splitMaxH = (splitBottom - splitTop).coerceAtLeast(14f * s)
        val gap = 5f * s
        val count = snapshot.splitJumps.size.coerceAtLeast(1)
        val barW = ((centerW - gap * (count - 1)) / count.toFloat()).coerceAtLeast(5f * s)
        val maxVal = snapshot.maxSplitJumps.coerceAtLeast(1).toFloat()
        for (i in 0 until count) {
            val v = snapshot.splitJumps[i]
            val frac = if (v > 0) (v.toFloat() / maxVal).coerceIn(0.18f, 1f) else 0.10f
            val bx = centerLeft + i * (barW + gap)
            val bh = splitMaxH * frac
            scratchBarRect.set(bx, splitBottom - bh, bx + barW, splitBottom)
            val barColor = when {
                v == 0 -> Color.argb(65, 148, 163, 184)
                i == snapshot.activeSplitIndex -> primaryAccent
                frac >= 0.85f -> COLOR_SKY_MINT
                else -> Color.argb(185, 46, 229, 157)
            }
            canvas.drawRoundRect(scratchBarRect, 3.5f * s, 3.5f * s, configureFillColor(barColor))
            canvas.drawText(
                "${(i + 1) * 5}s",
                bx + barW * 0.5f,
                innerBottom,
                configureText(10.5f * s, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.CENTER, shadow = false)
            )
        }

        // Draw Right Enlarged Dual Concentric Arc (RPM outer + Rhythm % inner + centered RPM)
        val arcCx = rightBoxLeft + rightBoxW * 0.5f
        val arcCy = (innerTop + innerBottom) * 0.5f
        val outerR = minOf(rightBoxW * 0.45f, innerH * 0.46f).coerceAtLeast(18f * s)
        drawDualConcentricArc(
            canvas = canvas,
            cx = arcCx,
            cy = arcCy,
            outerR = outerR,
            rpm = rpm,
            rhythmPct = rhythmPct,
            isSprint = isSprint || jumpPopBoost > 0.25f,
            s = s
        )
    }

    private fun drawAreaSparkline(
        canvas: Canvas,
        left: Float,
        top: Float,
        width: Float,
        height: Float,
        snapshot: SignatureTelemetrySnapshot,
        accentColor: Int,
        s: Float
    ) {
        val bottom = top + height
        if (snapshot.sparklineCount >= 2) {
            scratchPath.reset()
            val denom = (snapshot.sparklineCount - 1).coerceAtLeast(1).toFloat()
            var lastX = left
            var lastY = bottom
            for (i in 0 until snapshot.sparklineCount) {
                val x = left + (i.toFloat() / denom) * width
                val y = bottom - snapshot.sparklineSamples[i].coerceIn(0f, 1f) * height
                if (i == 0) scratchPath.moveTo(x, y) else scratchPath.lineTo(x, y)
                lastX = x
                lastY = y
            }
            // Stroke crisp line
            canvas.drawPath(scratchPath, configureStroke((2.8f * s).coerceAtLeast(1.6f), accentColor))

            // Close path to baseline for soft area fill (Zero-GC)
            scratchPath.lineTo(lastX, bottom)
            scratchPath.lineTo(left, bottom)
            scratchPath.close()
            val fillAlpha = 46
            canvas.drawPath(
                scratchPath,
                configureFill(fillAlpha, Color.red(accentColor), Color.green(accentColor), Color.blue(accentColor))
            )

            canvas.drawCircle(lastX, lastY, (5.0f * s).coerceAtLeast(3.0f), configureFillColor(COLOR_FROST_WHITE))
            canvas.drawCircle(lastX, lastY, (2.8f * s).coerceAtLeast(1.8f), configureFillColor(accentColor))
        } else {
            canvas.drawLine(
                left,
                bottom - height * 0.35f,
                left + width,
                bottom - height * 0.35f,
                configureStroke((2f * s).coerceAtLeast(1.2f), Color.argb(90, 46, 229, 157))
            )
        }
    }

    private fun drawDualConcentricArc(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        outerR: Float,
        rpm: Int,
        rhythmPct: Int,
        isSprint: Boolean,
        s: Float
    ) {
        val innerR = outerR * 0.73f
        val outerStroke = (outerR * 0.15f).coerceAtLeast(3.0f * s)
        val innerStroke = (outerR * 0.11f).coerceAtLeast(2.2f * s)
        val outerColor = if (isSprint) COLOR_AMBER_SPRINT else COLOR_ICE_MINT

        // Outer RPM Track & Active Arc (0..240 RPM over 270 degrees)
        scratchArcRect.set(cx - outerR, cy - outerR, cx + outerR, cy + outerR)
        canvas.drawArc(scratchArcRect, -225f, 270f, false, configureStroke(outerStroke, Color.argb(46, 148, 163, 184)))
        val rpmSweep = ((rpm.coerceIn(0, 240) / 240f) * 270f).coerceAtLeast(if (rpm > 0) 8f else 0f)
        if (rpmSweep > 0f) {
            canvas.drawArc(scratchArcRect, -225f, rpmSweep, false, configureStroke(outerStroke, outerColor))
        }

        // Inner Rhythm % Track & Active Arc (0..100% over 270 degrees)
        scratchArcRect.set(cx - innerR, cy - innerR, cx + innerR, cy + innerR)
        canvas.drawArc(scratchArcRect, -225f, 270f, false, configureStroke(innerStroke, Color.argb(38, 56, 189, 248)))
        val rhySweep = ((rhythmPct.coerceIn(0, 100) / 100f) * 270f).coerceAtLeast(if (rhythmPct > 0) 8f else 0f)
        if (rhySweep > 0f) {
            canvas.drawArc(scratchArcRect, -225f, rhySweep, false, configureStroke(innerStroke, COLOR_SKY_MINT))
        }

        // Centered RPM number inside Dual Arc (auto-fit so 3 digits never touch inner ring)
        val rpmStr = "$rpm"
        val rpmSize = fitTextSize(rpmStr, innerR * 1.38f, outerR * 0.56f, 11f * s)
        canvas.drawText(
            rpmStr,
            cx,
            cy + rpmSize * 0.22f,
            configureText(rpmSize, COLOR_FROST_WHITE, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
        )
        canvas.drawText(
            "RPM",
            cx,
            cy + outerR * 0.72f,
            configureText((outerR * 0.23f).coerceAtLeast(9f * s), outerColor, bold = true, align = Paint.Align.CENTER, letterSpace = 0.08f, shadow = false)
        )
    }

    private fun drawSignatureCompactCard(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        s: Float,
        jumpCount: Int,
        rpm: Int,
        rhythmPct: Int,
        durationMs: Long,
        streak: Int,
        jumpPopBoost: Float
    ) {
        scratchRect.set(left, top, right, bottom)
        val cornerR = (24f * s).coerceIn(14f, 32f)
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureFill(208, 13, 19, 33))
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureStroke((1.8f * s).coerceAtLeast(1.2f), Color.argb(165, 46, 229, 157)))

        val padX = 24f * s
        val cardW = (right - left).coerceAtLeast(1f)
        val heroBoxW = (cardW * 0.36f).coerceAtLeast(72f * s)
        val jumpStr = jumpCount.toString()
        val baseHeroSize = minOf((92f + jumpPopBoost * 4f) * s, scratchRect.height() * 0.54f)
        val heroSize = fitTextSize(jumpStr, heroBoxW * 0.90f, baseHeroSize, 22f * s)
        val heroColor = if (jumpPopBoost > 0.25f) COLOR_ICE_MINT else COLOR_FROST_WHITE
        canvas.drawText(
            jumpStr,
            left + padX + heroBoxW * 0.5f,
            top + heroSize * 0.96f + 10f * s,
            configureText(heroSize, heroColor, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
        )
        canvas.drawText(
            "JUMPS · $rpm RPM",
            left + padX + heroBoxW * 0.5f,
            bottom - 18f * s,
            configureText(18f * s, COLOR_ICE_MINT, bold = true, align = Paint.Align.CENTER, letterSpace = 0.06f, shadow = false)
        )

        val rightEdge = right - padX
        val rhythmStr = if (rhythmPct > 0) "$rhythmPct%" else "--"
        val step = (scratchRect.height() - 34f * s) / 3f
        canvas.drawText("TIME  ${formatDuration(durationMs)}", rightEdge, top + 38f * s, configureText(21f * s, COLOR_FROST_WHITE, bold = true, align = Paint.Align.RIGHT, mono = true, shadow = false))
        canvas.drawText("RHYTHM  $rhythmStr", rightEdge, top + 38f * s + step, configureText(21f * s, COLOR_SKY_MINT, bold = true, align = Paint.Align.RIGHT, mono = true, shadow = false))
        canvas.drawText("STREAK  $streak", rightEdge, top + 38f * s + step * 2f, configureText(21f * s, COLOR_FROST_WHITE, bold = true, align = Paint.Align.RIGHT, mono = true, shadow = false))
    }

    private fun drawSignatureMinimalPill(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        s: Float,
        jumpCount: Int,
        rpm: Int,
        durationMs: Long,
        badgeSubtitle: String,
        jumpPopBoost: Float
    ) {
        scratchRect.set(left, top, right, bottom)
        val cornerR = (24f * s).coerceIn(12f, 32f)
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureFill(210, 13, 19, 33))
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureStroke((1.8f * s).coerceAtLeast(1.2f), Color.argb(175, 46, 229, 157)))

        val pad = (10f * s).coerceAtLeast(6f)
        val badgeW = minOf(126f * s, scratchRect.width() * 0.36f)
        scratchRect2.set(left + pad, top + pad, left + pad + badgeW, bottom - pad)
        canvas.drawRoundRect(scratchRect2, cornerR * 0.65f, cornerR * 0.65f, configureFillColor(COLOR_ICE_MINT))
        val jumpStr = jumpCount.toString()
        val numSize = fitTextSize(jumpStr, badgeW * 0.84f, (44f + jumpPopBoost * 4f) * s, 16f * s)
        canvas.drawText(
            jumpStr,
            scratchRect2.centerX(),
            scratchRect2.centerY() + numSize * 0.22f,
            configureText(numSize, COLOR_DEEP_MIDNIGHT, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
        )
        canvas.drawText(
            "JUMPS",
            scratchRect2.centerX(),
            scratchRect2.bottom - 9f * s,
            configureText(12f * s, COLOR_DEEP_MIDNIGHT, bold = true, align = Paint.Align.CENTER, shadow = false)
        )

        val tx = scratchRect2.right + 14f * s
        canvas.drawText(
            badgeSubtitle,
            tx,
            top + scratchRect.height() * 0.36f,
            configureText(15f * s, COLOR_ICE_MINT, bold = true, letterSpace = 0.06f, shadow = false)
        )
        canvas.drawText(
            "$rpm RPM · ${formatDuration(durationMs)}",
            tx,
            top + scratchRect.height() * 0.72f,
            configureText(21f * s, COLOR_FROST_WHITE, bold = true, mono = true, shadow = false)
        )
    }

    /**
     * Apex Outro Summary Card shown during the last 2.5 seconds of exported videos ([UI-10]).
     */
    private fun drawFinalScoreSummaryCard(
        canvas: Canvas,
        canvasW: Float,
        canvasH: Float,
        s: Float,
        session: WorkoutSession,
        snapshot: SignatureTelemetrySnapshot,
        alpha: Float
    ) {
        val cardW = minOf(canvasW * 0.84f, 700f * s)
        val cardH = minOf(canvasH * 0.42f, 510f * s)
        val left = (canvasW - cardW) * 0.5f
        val top = (canvasH - cardH) * 0.42f
        val right = left + cardW
        val bottom = top + cardH

        val saveCount = canvas.saveLayerAlpha(
            left - 8f * s,
            top - 8f * s,
            right + 8f * s,
            bottom + 8f * s,
            (alpha * 255f).roundToInt().coerceIn(0, 255)
        )
        try {
            val cornerR = (28f * s).coerceIn(16f, 36f)
            scratchRect.set(left, top, right, bottom)
            canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureFill(238, 13, 19, 33))
            canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureStroke((2.2f * s).coerceAtLeast(1.4f), COLOR_ICE_MINT))

            val padX = 24f * s
            val innerL = left + padX
            val innerR = right - padX
            val innerW = (innerR - innerL).coerceAtLeast(80f * s)

            // Header: JV + JUMPVEX APEX on left, SESSION COMPLETE on right
            val logoSize = 46f * s
            drawJumpvexLogoBadge(canvas, innerL, top + 20f * s, logoSize)
            canvas.drawText(
                "JUMPVEX APEX",
                innerL + logoSize + 12f * s,
                top + 20f * s + logoSize * 0.65f,
                configureText(18f * s, COLOR_FROST_WHITE, bold = true, letterSpace = 0.12f, shadow = false)
            )
            canvas.drawText(
                "SESSION COMPLETE",
                innerR,
                top + 20f * s + logoSize * 0.65f,
                configureText(16f * s, COLOR_ICE_MINT, bold = true, align = Paint.Align.RIGHT, letterSpace = 0.10f, shadow = false)
            )

            // Hero Row: Fixed centered Jump Box on left + Dual Concentric Arc on right
            val heroRowTop = top + 20f * s + logoSize + 18f * s
            val heroRowH = cardH * 0.30f
            val heroBoxW = innerW * 0.54f
            val jumpStr = session.jumpCount.toString()
            val jumpSize = fitTextSize(jumpStr, heroBoxW * 0.88f, minOf(102f * s, heroRowH * 0.72f), 26f * s)
            canvas.drawText(
                jumpStr,
                innerL + heroBoxW * 0.5f,
                heroRowTop + heroRowH * 0.56f,
                configureText(jumpSize, COLOR_FROST_WHITE, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
            )
            canvas.drawText(
                "VERIFIED JUMPS",
                innerL + heroBoxW * 0.5f,
                heroRowTop + heroRowH * 0.84f,
                configureText(15f * s, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.CENTER, letterSpace = 0.14f, shadow = false)
            )

            val rhythmPct = if (snapshot.rhythmConsistencyPct > 0) snapshot.rhythmConsistencyPct else session.formScore
            val arcR = minOf(heroRowH * 0.46f, innerW * 0.16f).coerceAtLeast(24f * s)
            drawDualConcentricArc(
                canvas = canvas,
                cx = innerR - arcR - 14f * s,
                cy = heroRowTop + heroRowH * 0.48f,
                outerR = arcR,
                rpm = session.averageRpm,
                rhythmPct = rhythmPct,
                isSprint = session.averageRpm >= 170,
                s = s
            )

            // Telemetry Sparkline + 5s Splits panel
            val sparkBoxTop = heroRowTop + heroRowH + 10f * s
            val sparkBoxH = cardH * 0.22f
            scratchRect2.set(innerL, sparkBoxTop, innerR, sparkBoxTop + sparkBoxH)
            canvas.drawRoundRect(scratchRect2, 14f * s, 14f * s, configureFill(150, 15, 23, 42))
            canvas.drawRoundRect(scratchRect2, 14f * s, 14f * s, configureStroke(1f * s, Color.argb(60, 148, 163, 184)))
            drawAreaSparkline(
                canvas = canvas,
                left = innerL + 14f * s,
                top = sparkBoxTop + 12f * s,
                width = innerW - 28f * s,
                height = (sparkBoxH - 24f * s).coerceAtLeast(16f * s),
                snapshot = snapshot,
                accentColor = COLOR_ICE_MINT,
                s = s
            )

            // Bottom 4-column summary stats
            val colStep = innerW / 4f
            val valY = bottom - 42f * s
            val lblY = bottom - 18f * s
            val rhythmStr = if (rhythmPct > 0) "$rhythmPct%" else "--"
            drawSummaryCol(canvas, innerL + colStep * 0.5f, valY, lblY, "${session.averageRpm}", "AVG RPM", COLOR_ICE_MINT, s)
            drawSummaryCol(canvas, innerL + colStep * 1.5f, valY, lblY, "${session.peakRpm}", "PEAK", COLOR_FROST_WHITE, s)
            drawSummaryCol(canvas, innerL + colStep * 2.5f, valY, lblY, rhythmStr, "RHYTHM", COLOR_SKY_MINT, s)
            drawSummaryCol(canvas, innerL + colStep * 3.5f, valY, lblY, formatDuration(session.durationMs), "TIME", COLOR_FROST_WHITE, s)
        } finally {
            canvas.restoreToCount(saveCount)
        }
    }

    private fun fitTextSize(
        text: String,
        maxWidth: Float,
        baseSize: Float,
        minSize: Float,
        bold: Boolean = true,
        mono: Boolean = true
    ): Float {
        val safeMaxW = maxWidth.coerceAtLeast(1f)
        val paint = configureText(baseSize, COLOR_FROST_WHITE, bold = bold, align = Paint.Align.CENTER, mono = mono, shadow = false)
        val measured = paint.measureText(text)
        if (measured <= safeMaxW || measured <= 1f) return baseSize
        return (baseSize * (safeMaxW / measured)).coerceIn(minSize.coerceAtMost(baseSize), baseSize)
    }

    private fun drawSummaryCol(
        canvas: Canvas,
        cx: Float,
        valY: Float,
        lblY: Float,
        value: String,
        label: String,
        valueColor: Int,
        s: Float
    ) {
        canvas.drawText(value, cx, valY, configureText(24f * s, valueColor, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false))
        canvas.drawText(label, cx, lblY, configureText(13f * s, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.CENTER, letterSpace = 0.08f, shadow = false))
    }

    /**
     * Unified Jumpvex Signature Poster & PNG Sticker card (1080x1350 virtual canvas).
     */
    private fun drawJumpvexSignaturePoster(
        canvas: Canvas,
        jumpCount: Int,
        rpm: Int,
        peakRpm: Int,
        durationMs: Long,
        calories: Double,
        streak: Int,
        formScore: Int,
        timestampMillis: Long,
        badgeSubtitle: String
    ) {
        val dateStr = synchronized(dateFormatter) {
            dateFormatter.format(Date(timestampMillis)).uppercase(Locale.US)
        }

        // Top Signature Identity Header
        val pad = 72f
        val topY = 82f
        val logoSize = 86f
        scratchRect.set(pad, topY, pad + 390f, topY + logoSize + 24f)
        canvas.drawRoundRect(scratchRect, 34f, 34f, configureFill(200, 13, 19, 33))
        canvas.drawRoundRect(scratchRect, 34f, 34f, configureStroke(2.2f, Color.argb(180, 46, 229, 157)))
        drawJumpvexLogoBadge(canvas, pad + 12f, topY + 12f, logoSize)
        canvas.drawText(
            "JUMPVEX",
            pad + 12f + logoSize + 20f,
            topY + 12f + logoSize * 0.66f,
            configureText(38f, COLOR_FROST_WHITE, bold = true, letterSpace = 0.12f, shadow = false)
        )

        canvas.drawText(
            dateStr,
            WIDTH - pad,
            topY + 48f,
            configureText(24f, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.RIGHT, letterSpace = 0.08f)
        )
        if (badgeSubtitle.isNotBlank()) {
            canvas.drawText(
                badgeSubtitle,
                WIDTH - pad,
                topY + 86f,
                configureText(24f, COLOR_ICE_MINT, bold = true, align = Paint.Align.RIGHT, letterSpace = 0.06f)
            )
        }

        // Bottom Signature Telemetry Deck
        val cardTop = 760f
        val cardBottom = HEIGHT - 76f
        scratchRect.set(pad, cardTop, WIDTH - pad, cardBottom)
        canvas.drawRoundRect(scratchRect, 40f, 40f, configureFill(224, 13, 19, 33))
        canvas.drawRoundRect(scratchRect, 40f, 40f, configureStroke(2.5f, Color.argb(170, 46, 229, 157)))

        // Top Ice Mint signature bar
        scratchRect2.set(pad + 42f, cardTop, pad + 260f, cardTop + 6f)
        canvas.drawRoundRect(scratchRect2, 3f, 3f, configureFillColor(COLOR_ICE_MINT))

        val innerL = pad + 48f
        val innerR = WIDTH - pad - 48f
        canvas.drawText(
            "TOTAL JUMPS",
            innerL,
            cardTop + 72f,
            configureText(26f, COLOR_MUTED_SLATE, bold = true, letterSpace = 0.16f, shadow = false)
        )
        val posterJumpStr = jumpCount.toString()
        val posterJumpSize = fitTextSize(posterJumpStr, (innerR - innerL) * 0.92f, 200f, 72f)
        canvas.drawText(
            posterJumpStr,
            innerL,
            cardTop + 262f,
            configureText(posterJumpSize, COLOR_FROST_WHITE, bold = true, mono = true, shadow = false)
        )

        val divY = cardTop + 318f
        canvas.drawLine(innerL, divY, innerR, divY, configureStroke(2f, Color.argb(85, 46, 229, 157)))

        val cols = 4
        val colW = (innerR - innerL) / cols.toFloat()
        val valY = cardTop + 394f
        val lblY = cardTop + 434f
        val formOrKcalVal = if (formScore > 0) "$formScore%" else String.format(Locale.US, "%.0f", calories)
        val formOrKcalLbl = if (formScore > 0) "FORM" else "KCAL"

        drawPosterStat(canvas, innerL + colW * 0f, valY, lblY, "$rpm", "AVG RPM", COLOR_ICE_MINT)
        drawPosterStat(canvas, innerL + colW * 1f, valY, lblY, "$peakRpm", "PEAK RPM", COLOR_SKY_MINT)
        drawPosterStat(canvas, innerL + colW * 2f, valY, lblY, formatDuration(durationMs), "DURATION", COLOR_FROST_WHITE)
        drawPosterStat(canvas, innerL + colW * 3f, valY, lblY, if (streak > 0) "$streak" else formOrKcalVal, if (streak > 0) "STREAK" else formOrKcalLbl, COLOR_FROST_WHITE)
    }

    private fun drawPosterStat(
        canvas: Canvas,
        x: Float,
        valY: Float,
        lblY: Float,
        value: String,
        label: String,
        color: Int
    ) {
        canvas.drawText(value, x, valY, configureText(48f, color, bold = true, mono = true, shadow = false))
        canvas.drawText(label, x, lblY, configureText(21f, COLOR_MUTED_SLATE, bold = true, letterSpace = 0.10f, shadow = false))
    }

    /**
     * Draws the official Golden Ratio (`phi = 1.618`) Jumpvex `JV` vector badge (Zero-GC pre-allocated paths).
     */
    private fun drawJumpvexLogoBadge(canvas: Canvas, left: Float, top: Float, size: Float) {
        val s = size / 512f
        canvas.save()
        canvas.translate(left, top)
        canvas.scale(s, s)
        canvas.drawRoundRect(logoBounds, 112f, 112f, configureFillColor(COLOR_MIDNIGHT_SURFACE))
        canvas.drawRoundRect(logoBounds, 112f, 112f, configureStroke(14f, Color.argb(195, 46, 229, 157)))
        canvas.drawPath(jLogoPath, configureFillColor(COLOR_FROST_WHITE))
        canvas.drawPath(vLogoPath, configureFillColor(COLOR_ICE_MINT))
        canvas.restore()
    }

    private fun findLastEventAtOrBefore(events: List<VideoTelemetryEvent>, timeMs: Long): Int {
        var lo = 0
        var hi = events.size - 1
        var ans = -1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            if (events[mid].timestampMs <= timeMs) {
                ans = mid
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        return ans
    }

    private fun buildTrickOrStyleTag(session: WorkoutSession, styleLabel: String?): String {
        val topNonRegular = session.moveBreakdown.entries
            .filter { !it.key.equals("Regular", ignoreCase = true) && it.value > 0 }
            .maxByOrNull { it.value }
        return when {
            topNonRegular != null && session.formScore > 0 ->
                "${topNonRegular.key.uppercase(Locale.US)} • FORM ${session.formScore}%"
            session.formScore > 0 ->
                "FORM ${session.formScore}%"
            !styleLabel.isNullOrBlank() ->
                styleLabel.uppercase(Locale.US)
            else ->
                session.modeLabel.uppercase(Locale.US).take(22)
        }
    }

    fun saveToGallery(context: Context, bitmap: Bitmap, baseName: String): Boolean {
        val fileName = "${baseName}_${System.currentTimeMillis()}.png"
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/Jumpvex")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val resolver = context.contentResolver
                val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return false
                try {
                    val stream = resolver.openOutputStream(uri)
                        ?: throw IOException("Unable to open MediaStore output")
                    val compressed = stream.use { out ->
                        bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                    }
                    if (!compressed) {
                        throw IOException("Unable to compress workout card bitmap")
                    }
                    values.clear()
                    values.put(MediaStore.Images.Media.IS_PENDING, 0)
                    if (resolver.update(uri, values, null, null) <= 0) {
                        throw IOException("Unable to publish MediaStore image")
                    }
                    true
                } catch (_: Throwable) {
                    runCatching { resolver.delete(uri, null, null) }
                    false
                }
            } else {
                @Suppress("DEPRECATION")
                val dir = File(
                    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                    "Jumpvex"
                )
                dir.mkdirs()
                val file = File(dir, fileName)
                val compressed = FileOutputStream(file).use { out ->
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                }
                if (!compressed) {
                    runCatching { file.delete() }
                    return false
                }
                MediaScannerConnection.scanFile(
                    context.applicationContext,
                    arrayOf(file.absolutePath),
                    arrayOf("image/png"),
                    null
                )
                true
            }
        } catch (_: Exception) {
            false
        }
    }

    fun shareBitmap(context: Context, bitmap: Bitmap, baseName: String) {
        prepareShareBitmap(context, bitmap, baseName)?.let { context.startActivity(it) }
    }

    fun prepareShareBitmap(context: Context, bitmap: Bitmap, baseName: String): Intent? {
        return try {
            val shareDir = File(context.cacheDir, "shared_cards").apply { mkdirs() }
            val file = File(shareDir, "${baseName}_${System.currentTimeMillis()}.png")
            FileOutputStream(file).use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                file
            )
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "image/png"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_TEXT, "Jump rope workout tracked with Jumpvex AI!")
                clipData = ClipData.newRawUri(null, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                if (context !is Activity) {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            }
            Intent.createChooser(intent, "Share Workout Card").apply {
                if (context !is Activity) {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun drawDarkPosterBackground(canvas: Canvas, dstW: Int = WIDTH, dstH: Int = HEIGHT) {
        val bgPaint = Paint().apply {
            shader = LinearGradient(
                0f, 0f, dstW.toFloat(), dstH.toFloat(),
                intArrayOf(
                    Color.parseColor("#0D1321"),
                    Color.parseColor("#151D2E"),
                    Color.parseColor("#090E18")
                ),
                floatArrayOf(0f, 0.52f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, dstW.toFloat(), dstH.toFloat(), bgPaint)
    }

    private fun drawSignatureScrim(canvas: Canvas) {
        val bottomScrim = Paint().apply {
            shader = LinearGradient(
                0f, HEIGHT * 0.45f, 0f, HEIGHT.toFloat(),
                intArrayOf(Color.TRANSPARENT, Color.argb(210, 13, 19, 33)),
                null,
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, HEIGHT * 0.45f, WIDTH.toFloat(), HEIGHT.toFloat(), bottomScrim)
    }

    private fun configureText(
        size: Float,
        color: Int,
        bold: Boolean = true,
        align: Paint.Align = Paint.Align.LEFT,
        mono: Boolean = false,
        letterSpace: Float = 0f,
        shadow: Boolean = true
    ): Paint {
        scratchTextPaint.color = color
        scratchTextPaint.textSize = size
        scratchTextPaint.textAlign = align
        scratchTextPaint.letterSpacing = letterSpace
        scratchTextPaint.typeface = if (mono) typefaceMonoBold else if (bold) typefaceBold else Typeface.DEFAULT
        if (shadow) {
            scratchTextPaint.setShadowLayer(10f, 0f, 3f, Color.argb(175, 0, 0, 0))
        } else {
            scratchTextPaint.clearShadowLayer()
        }
        return scratchTextPaint
    }

    private fun configureFill(alpha: Int, r: Int, g: Int, b: Int): Paint {
        scratchFillPaint.color = Color.argb(alpha, r, g, b)
        return scratchFillPaint
    }

    private fun configureFillColor(color: Int): Paint {
        scratchFillPaint.color = color
        return scratchFillPaint
    }

    private fun configureStroke(width: Float, color: Int): Paint {
        scratchStrokePaint.strokeWidth = width
        scratchStrokePaint.color = color
        return scratchStrokePaint
    }

    private fun drawCenterCropBitmap(canvas: Canvas, src: Bitmap, dstW: Int, dstH: Int) {
        val scale = maxOf(dstW.toFloat() / src.width, dstH.toFloat() / src.height)
        val scaledW = src.width * scale
        val scaledH = src.height * scale
        val left = (dstW - scaledW) / 2f
        val top = (dstH - scaledH) / 2f
        scratchRect.set(left, top, left + scaledW, top + scaledH)
        canvas.drawBitmap(src, null, scratchRect, scratchBitmapPaint)
    }

    private fun formatDuration(ms: Long): String {
        val totalSec = (ms / 1000L).coerceAtLeast(0L)
        val min = totalSec / 60L
        val sec = totalSec % 60L
        return String.format(Locale.US, "%02d:%02d", min, sec)
    }
}
