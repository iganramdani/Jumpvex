package com.jumpropeai.share

import android.content.ContentValues
import android.content.Context
import android.content.Intent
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
import com.jumpropeai.ui.shared.KenneyHeadAtlas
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

    // Pre-allocated Zero-GC drawing primitives reused across Media3 video frames
    private val scratchRect = RectF()
    private val scratchRect2 = RectF()
    private val scratchBarRect = RectF()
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
            KenneyHeadAtlas.prewarmBlocking(context.applicationContext)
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
                        hologramOpacity = if (isSkeletonOnly) 1.0f else SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY
                    )
                }
                ExportVisualMode.VIDEO_CORNER_SKELETON -> {
                    val pipW = w * 0.25f
                    val pipH = (pipW * 1.42f).coerceAtMost(h * 0.36f)
                    val marginRight = w * 0.035f
                    val watermarkSafeBottom = max(h * 0.14f, 150f * (w / 1080f))
                    val right = w - marginRight
                    val left = right - pipW
                    val bottom = (h - watermarkSafeBottom).coerceAtLeast(pipH + 16f)
                    val top = (bottom - pipH).coerceAtLeast(16f)
                    scratchRect.set(left, top, right, bottom)
                    val cornerR = (w * 0.018f).coerceIn(8f, 24f)
                    canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureFill(204, 13, 19, 33))
                    canvas.drawRoundRect(
                        scratchRect,
                        cornerR,
                        cornerR,
                        configureStroke((w * 0.0025f).coerceIn(1.5f, 4f), SkeletonStyleRenderer.CHROMA_SAFE_MINT)
                    )
                    val pad = pipW * 0.06f
                    scratchRect2.set(left + pad, top + pad, right - pad, bottom - pad)
                    renderer.draw(
                        canvas = canvas,
                        frame = repPose,
                        destRect = scratchRect2,
                        style = exportConfig.skeletonStyle,
                        isAirborne = isAirborne,
                        fitCenter = true,
                        isLiveFrontCamera = false,
                        hologramOpacity = 1.0f
                    )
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

        val rightTag = badgeSubtitle.ifBlank {
            synchronized(dateFormatter) { dateFormatter.format(Date(session.timestampMillis)).uppercase(Locale.US) }
        }

        when (hudPreset) {
            HudPositionPreset.TOP_STACK -> {
                drawTopLeftBrandHeader(canvas, w, layout, rightTag, watermarkAlpha)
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
                drawTopLeftBrandHeader(canvas, w, layout, rightTag = null, watermarkAlpha = watermarkAlpha)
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
                drawTopLeftBrandHeader(canvas, w, layout, rightTag, watermarkAlpha)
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

        if (snapshot.finalScoreAlpha > 0.01f) {
            drawFinalScoreSummaryCard(
                canvas = canvas,
                canvasW = w,
                canvasH = h,
                s = s,
                session = session,
                rhythmPct = snapshot.rhythmConsistencyPct,
                alpha = snapshot.finalScoreAlpha
            )
        }
    }

    /**
     * Flagship Jumpvex Signature Bottom Telemetry Deck (Deep Midnight + Ice Mint, Zero F1 Clutter):
     * - Left: Hero jump count + ON PACE projection & delta badge
     * - Center: Live Ice Mint speed sparkline + 6x5s split bars
     * - Right: RPM, Rhythm %, Time, Streak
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
        val cornerR = (26f * s).coerceIn(14f, 34f)

        scratchRect.set(left, top, right, bottom)
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureFill(216, 13, 19, 33))
        canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureStroke((1.8f * s).coerceAtLeast(1.2f), Color.argb(135, 46, 229, 157)))

        // Signature Ice Mint top accent bar
        val accentW = (deckW * 0.24f).coerceAtMost(210f * s)
        scratchRect2.set(left + cornerR, top, left + cornerR + accentW, top + (4f * s).coerceAtLeast(2.5f))
        canvas.drawRoundRect(scratchRect2, 3f * s, 3f * s, configureFillColor(COLOR_ICE_MINT))

        val padX = 24f * s
        val padY = 20f * s
        val innerLeft = left + padX
        val innerRight = right - padX
        val innerTop = top + padY
        val innerBottom = bottom - padY

        // 1. Left Hero Block (Total Jumps + On-Pace + Delta)
        val heroColW = deckW * 0.34f
        canvas.drawText(
            "JUMPS",
            innerLeft,
            innerTop + 18f * s,
            configureText(17f * s, COLOR_MUTED_SLATE, bold = true, letterSpace = 0.14f, shadow = false)
        )
        val heroSize = minOf((96f + jumpPopBoost * 8f) * s, deckH * 0.44f)
        val heroColor = if (jumpPopBoost > 0.25f) COLOR_ICE_MINT else COLOR_FROST_WHITE
        canvas.drawText(
            jumpCount.toString(),
            innerLeft,
            innerTop + 26f * s + heroSize * 0.88f,
            configureText(heroSize, heroColor, bold = true, mono = true, shadow = false)
        )

        val paceText = if (snapshot.onPaceTargetJumps > 0) {
            val deltaSign = if (snapshot.paceDeltaRpm >= 0) "+" else ""
            "ON PACE ${snapshot.onPaceTargetJumps}  $deltaSign${snapshot.paceDeltaRpm}"
        } else {
            "${String.format(Locale.US, "%.1f", calories)} KCAL"
        }
        val paceColor = if (snapshot.paceDeltaRpm < -8) COLOR_CORAL_WARN else COLOR_ICE_MINT
        canvas.drawText(
            paceText,
            innerLeft,
            innerBottom - 2f * s,
            configureText(18f * s, paceColor, bold = true, mono = true, shadow = false)
        )

        // 2. Center Block: Live Speed Sparkline (top half) + 5-Second Split Bars (bottom half)
        val centerLeft = innerLeft + heroColW + 8f * s
        val centerRight = innerLeft + deckW * 0.69f - padX * 0.4f
        val centerW = (centerRight - centerLeft).coerceAtLeast(40f * s)

        canvas.drawText(
            "PACE & 5S SPLITS",
            centerLeft,
            innerTop + 18f * s,
            configureText(15f * s, COLOR_MUTED_SLATE, bold = true, letterSpace = 0.10f, shadow = false)
        )

        // Live Speed Sparkline
        val sparkTop = innerTop + 30f * s
        val sparkH = (deckH * 0.24f).coerceAtLeast(24f * s)
        val sparkBottom = sparkTop + sparkH
        if (snapshot.sparklineCount >= 2) {
            scratchPath.reset()
            val denom = (snapshot.sparklineCount - 1).coerceAtLeast(1).toFloat()
            var lastX = centerLeft
            var lastY = sparkBottom
            for (i in 0 until snapshot.sparklineCount) {
                val x = centerLeft + (i.toFloat() / denom) * centerW
                val y = sparkBottom - snapshot.sparklineSamples[i].coerceIn(0f, 1f) * sparkH
                if (i == 0) scratchPath.moveTo(x, y) else scratchPath.lineTo(x, y)
                lastX = x
                lastY = y
            }
            canvas.drawPath(scratchPath, configureStroke((3.0f * s).coerceAtLeast(1.8f), COLOR_ICE_MINT))
            canvas.drawCircle(lastX, lastY, (5.5f * s).coerceAtLeast(3.5f), configureFillColor(COLOR_FROST_WHITE))
            canvas.drawCircle(lastX, lastY, (3.2f * s).coerceAtLeast(2.0f), configureFillColor(COLOR_ICE_MINT))
        } else {
            canvas.drawLine(
                centerLeft,
                sparkBottom - sparkH * 0.35f,
                centerRight,
                sparkBottom - sparkH * 0.35f,
                configureStroke((2f * s).coerceAtLeast(1.2f), Color.argb(90, 46, 229, 157))
            )
        }

        // 6 x 5-Second Split Blocks
        val splitTop = sparkBottom + 14f * s
        val splitBottom = innerBottom - 20f * s
        val splitMaxH = (splitBottom - splitTop).coerceAtLeast(18f * s)
        val gap = 6f * s
        val count = snapshot.splitJumps.size.coerceAtLeast(1)
        val barW = ((centerW - gap * (count - 1)) / count.toFloat()).coerceAtLeast(6f * s)
        val maxVal = snapshot.maxSplitJumps.coerceAtLeast(1).toFloat()
        for (i in 0 until count) {
            val v = snapshot.splitJumps[i]
            val frac = if (v > 0) (v.toFloat() / maxVal).coerceIn(0.18f, 1f) else 0.10f
            val bx = centerLeft + i * (barW + gap)
            val bh = splitMaxH * frac
            scratchBarRect.set(bx, splitBottom - bh, bx + barW, splitBottom)
            val barColor = when {
                v == 0 -> Color.argb(65, 148, 163, 184)
                i == snapshot.activeSplitIndex -> COLOR_ICE_MINT
                frac >= 0.85f -> COLOR_SKY_MINT
                else -> Color.argb(185, 46, 229, 157)
            }
            canvas.drawRoundRect(scratchBarRect, 4f * s, 4f * s, configureFillColor(barColor))
            canvas.drawText(
                "${(i + 1) * 5}s",
                bx + barW * 0.5f,
                innerBottom,
                configureText(13f * s, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.CENTER, shadow = false)
            )
        }

        // 3. Right Telemetry Column (RPM, RHYTHM %, TIME, STREAK)
        val rightColLeft = centerRight + 16f * s
        canvas.drawLine(
            rightColLeft - 8f * s,
            innerTop + 6f * s,
            rightColLeft - 8f * s,
            innerBottom - 6f * s,
            configureStroke((1.4f * s).coerceAtLeast(1f), Color.argb(70, 148, 163, 184))
        )

        val rowStep = (innerBottom - innerTop - 16f * s) / 4f
        drawRightMetricRow(canvas, rightColLeft, innerRight, innerTop + 24f * s, "RPM", "$rpm", COLOR_ICE_MINT, s)
        val rhythmStr = if (snapshot.rhythmConsistencyPct > 0) "${snapshot.rhythmConsistencyPct}%" else "--"
        drawRightMetricRow(canvas, rightColLeft, innerRight, innerTop + 24f * s + rowStep, "RHYTHM", rhythmStr, COLOR_SKY_MINT, s)
        drawRightMetricRow(canvas, rightColLeft, innerRight, innerTop + 24f * s + rowStep * 2f, "TIME", formatDuration(durationMs), COLOR_FROST_WHITE, s)
        drawRightMetricRow(canvas, rightColLeft, innerRight, innerTop + 24f * s + rowStep * 3f, "STREAK", "$streak", COLOR_FROST_WHITE, s)
    }

    private fun drawRightMetricRow(
        canvas: Canvas,
        left: Float,
        right: Float,
        baselineY: Float,
        label: String,
        value: String,
        valueColor: Int,
        s: Float
    ) {
        canvas.drawText(
            label,
            left,
            baselineY,
            configureText(15f * s, COLOR_MUTED_SLATE, bold = true, letterSpace = 0.08f, shadow = false)
        )
        canvas.drawText(
            value,
            right,
            baselineY,
            configureText(22f * s, valueColor, bold = true, align = Paint.Align.RIGHT, mono = true, shadow = false)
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

        val heroSize = minOf(96f * s, scratchRect.height() * 0.54f)
        val heroColor = if (jumpPopBoost > 0.25f) COLOR_ICE_MINT else COLOR_FROST_WHITE
        val padX = 24f * s
        canvas.drawText(
            jumpCount.toString(),
            left + padX,
            top + heroSize * 0.96f + 10f * s,
            configureText(heroSize, heroColor, bold = true, mono = true, shadow = false)
        )
        canvas.drawText(
            "JUMPS • $rpm RPM",
            left + padX,
            bottom - 18f * s,
            configureText(20f * s, COLOR_ICE_MINT, bold = true, letterSpace = 0.08f, shadow = false)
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
        canvas.drawText(
            jumpCount.toString(),
            scratchRect2.centerX(),
            scratchRect2.centerY() + 9f * s,
            configureText((44f + jumpPopBoost * 4f) * s, COLOR_DEEP_MIDNIGHT, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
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
            "$rpm RPM • ${formatDuration(durationMs)}",
            tx,
            top + scratchRect.height() * 0.72f,
            configureText(21f * s, COLOR_FROST_WHITE, bold = true, mono = true, shadow = false)
        )
    }

    /**
     * Closing Final Score Summary Card shown during the last 2.5 seconds of exported videos ([UI-10]).
     */
    private fun drawFinalScoreSummaryCard(
        canvas: Canvas,
        canvasW: Float,
        canvasH: Float,
        s: Float,
        session: WorkoutSession,
        rhythmPct: Int,
        alpha: Float
    ) {
        val cardW = minOf(canvasW * 0.80f, 680f * s)
        val cardH = minOf(canvasH * 0.34f, 410f * s)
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
            val cornerR = (30f * s).coerceIn(16f, 38f)
            scratchRect.set(left, top, right, bottom)
            canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureFill(235, 13, 19, 33))
            canvas.drawRoundRect(scratchRect, cornerR, cornerR, configureStroke((2.4f * s).coerceAtLeast(1.5f), COLOR_ICE_MINT))

            val logoSize = 54f * s
            drawJumpvexLogoBadge(canvas, left + 26f * s, top + 24f * s, logoSize)
            canvas.drawText(
                "SESSION COMPLETE",
                left + 26f * s + logoSize + 16f * s,
                top + 24f * s + logoSize * 0.66f,
                configureText(22f * s, COLOR_ICE_MINT, bold = true, letterSpace = 0.12f, shadow = false)
            )

            canvas.drawText(
                session.jumpCount.toString(),
                (left + right) * 0.5f,
                top + cardH * 0.54f,
                configureText(minOf(116f * s, cardH * 0.34f), COLOR_FROST_WHITE, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false)
            )
            canvas.drawText(
                "VERIFIED JUMPS",
                (left + right) * 0.5f,
                top + cardH * 0.64f,
                configureText(18f * s, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.CENTER, letterSpace = 0.14f, shadow = false)
            )

            val divY = top + cardH * 0.72f
            canvas.drawLine(left + 26f * s, divY, right - 26f * s, divY, configureStroke((1.5f * s).coerceAtLeast(1f), Color.argb(80, 46, 229, 157)))

            val colStep = (cardW - 52f * s) / 4f
            val valY = bottom - 46f * s
            val lblY = bottom - 20f * s
            val rhythmStr = if (rhythmPct > 0) "$rhythmPct%" else if (session.formScore > 0) "${session.formScore}%" else "--"
            drawSummaryCol(canvas, left + 26f * s + colStep * 0.5f, valY, lblY, "${session.averageRpm}", "AVG RPM", COLOR_ICE_MINT, s)
            drawSummaryCol(canvas, left + 26f * s + colStep * 1.5f, valY, lblY, "${session.peakRpm}", "PEAK", COLOR_FROST_WHITE, s)
            drawSummaryCol(canvas, left + 26f * s + colStep * 2.5f, valY, lblY, rhythmStr, "RHYTHM", COLOR_SKY_MINT, s)
            drawSummaryCol(canvas, left + 26f * s + colStep * 3.5f, valY, lblY, formatDuration(session.durationMs), "TIME", COLOR_FROST_WHITE, s)
        } finally {
            canvas.restoreToCount(saveCount)
        }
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
        canvas.drawText(value, cx, valY, configureText(26f * s, valueColor, bold = true, align = Paint.Align.CENTER, mono = true, shadow = false))
        canvas.drawText(label, cx, lblY, configureText(14f * s, COLOR_MUTED_SLATE, bold = true, align = Paint.Align.CENTER, letterSpace = 0.08f, shadow = false))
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
        canvas.drawText(
            jumpCount.toString(),
            innerL,
            cardTop + 262f,
            configureText(200f, COLOR_FROST_WHITE, bold = true, mono = true, shadow = false)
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
                } catch (_: Exception) {
                    resolver.delete(uri, null, null)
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
                FileOutputStream(file).use { out ->
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                }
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
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            Intent.createChooser(intent, "Share Workout Card")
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
