package com.jumpropeai.ui.shared

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

enum class SkeletonStyle(val label: String) {
    PRO_WIREFRAME("Pro"),
    CYBER_ROBOT("Robot"),
    BUNNY("Bunny"),
    NINJA("Ninja"),
    NEON_AURA("Neon"),
    KENNEY_ADVENTURER("Explorer"),
    KENNEY_ATHLETE("Athlete"),
    KENNEY_ZOMBIE("Phantom")
}

enum class StudioPoseRenderMode(val label: String) {
    VIDEO_ONLY("Video"),
    SKELETON_ONLY("Skeleton"),
    VIDEO_AND_POSE("Both")
}

/**
 * Shared binary-search lookup for the nearest [PoseFrame] to [timestampMs] within [maxDeltaMs].
 * Reused across StudioVideoPlayer and VideoWatermarkExporter so preview and export stay 1:1.
 */
fun findNearestPoseFrame(
    poseFrames: List<PoseFrame>,
    timestampMs: Long,
    maxDeltaMs: Long = 120L
): PoseFrame? {
    if (poseFrames.isEmpty()) return null
    var lo = 0
    var hi = poseFrames.lastIndex
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (poseFrames[mid].timestampMs < timestampMs) {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    var best = poseFrames[lo]
    var bestDiff = abs(best.timestampMs - timestampMs)
    if (lo > 0) {
        val prev = poseFrames[lo - 1]
        val prevDiff = abs(prev.timestampMs - timestampMs)
        if (prevDiff < bestDiff) {
            best = prev
            bestDiff = prevDiff
        }
    }
    return if (bestDiff <= maxDeltaMs) best else null
}

/**
 * Jumpvex v8.2+ — Shared Zero-Allocation Hybrid Tapered-Capsule & Kenney CC0 Skeleton Renderer.
 *
 * Renders anatomically tapered capsule limbs with left/right depth shading, sculpted torso,
 * normalized-space zero-GC joint smoothing ([PoseRenderSmoother]), 6-frame airborne kinetic
 * motion trails, and optional chroma-safe Kenney.nl CC0 HD heads ([KenneyHeadAtlas]).
 *
 * Uses cyan-shifted IceMint (`#20E0C8`) and chroma-audited PNGs globally so all 8 styles stay
 * cleanly outside `#00FF00` Chroma Key tolerance with 1:1 preview/export parity.
 */
class SkeletonStyleRenderer {

    private data class StylePalette(
        val frontLimb: Int,
        val backLimb: Int,
        val torsoFill: Int,
        val rimAccent: Int,
        val outlineColor: Int,
        val jointCore: Int,
        val footAccent: Int,
        val limbScale: Float = 1.0f,
        val isNeon: Boolean = false,
        val solidShoes: Boolean = false
    )

    companion object {
        // Chroma-safe cyan-shifted IceMint (stays cleanly outside #00FF00 key tolerance)
        const val CHROMA_SAFE_MINT = 0xFF20E0C8.toInt()
        const val ROPE_ARC_SEGMENTS = 16

        /**
         * Jumpvex Engine v19 ([UI-01]) — Zero-GC 3D catenary rope arc projection (`Front / Side / Top`).
         * Writes `ROPE_ARC_SEGMENTS + 1` normalized coordinates into caller-owned pre-allocated arrays.
         */
        fun computeRopeCatenary3D(
            leftWristX: Float,
            leftWristY: Float,
            rightWristX: Float,
            rightWristY: Float,
            thetaRad: Float,
            ropeLengthNorm: Float,
            projection: RopeArcProjection,
            outX: FloatArray,
            outY: FloatArray,
            outZ: FloatArray
        ) {
            val n = ROPE_ARC_SEGMENTS
            if (outX.size <= n || outY.size <= n || outZ.size <= n) return
            val safeTheta = if (thetaRad.isFinite()) thetaRad else 0f
            val safeLen = if (ropeLengthNorm.isFinite()) ropeLengthNorm.coerceIn(0.05f, 1.2f) else 0.4f
            val sinT = sin(safeTheta)
            val cosT = cos(safeTheta)

            for (i in 0..n) {
                val u = i.toFloat() / n.toFloat()
                // Smooth catenary-like envelope: 0 at wrists (u=0,1), 1 at midpoint (u=0.5)
                val env = 4f * u * (1f - u)
                val baseX = leftWristX + (rightWristX - leftWristX) * u
                val baseY = leftWristY + (rightWristY - leftWristY) * u
                val sag = safeLen * env

                when (projection) {
                    RopeArcProjection.FRONT -> {
                        outX[i] = baseX
                        outY[i] = baseY + sag * sinT
                        outZ[i] = sag * cosT
                    }
                    RopeArcProjection.SIDE -> {
                        outX[i] = baseX + sag * cosT * 0.65f
                        outY[i] = baseY + sag * sinT
                        outZ[i] = sag * cosT
                    }
                    RopeArcProjection.TOP -> {
                        outX[i] = baseX
                        outY[i] = baseY + sag * cosT * 0.75f
                        outZ[i] = sag * sinT
                    }
                }
            }
        }
        private const val INK_OUTLINE = 0xFF0F1726.toInt()
        private const val SHOE_DARK = 0xFF232C3F.toInt()
        private const val WHITE = 0xFFFFFFFF.toInt()
        private const val CYBER_CYAN = 0xFF38BDF8.toInt()
        private const val CYBER_AMBER = 0xFFFFB020.toInt()
        private const val CYBER_STEEL = 0xFF1B2B3A.toInt()
        private const val BUNNY_WHITE = 0xFFF8F9FF.toInt()
        private const val BUNNY_PINK = 0xFFFF85C0.toInt()
        private const val NINJA_CRIMSON = 0xFFFF3358.toInt()
        private const val NINJA_DARK = 0xFF141824.toInt()
        private const val NEON_MAGENTA = 0xFFFF3CAC.toInt()
        private const val FOOT_GOLD = 0xFFFFD166.toInt()
        private const val ADV_TEAL = 0xFF1F9D8B.toInt()
        private const val ADV_AMBER = 0xFFE69F4E.toInt()
        private const val ATH_CORAL = 0xFFFB7185.toInt()
        private const val ATH_INDIGO = 0xFF6366F1.toInt()
        private const val ZOMBIE_VIOLET = 0xFF8B7EC8.toInt()
        private const val ZOMBIE_SLATE = 0xFF475569.toInt()

        private val LANDMARK_COUNT = BodyLandmark.entries.size

        private val LEFT_JOINT_CAP_INDICES = intArrayOf(
            BodyLandmark.LEFT_SHOULDER.ordinal,
            BodyLandmark.LEFT_ELBOW.ordinal,
            BodyLandmark.LEFT_WRIST.ordinal,
            BodyLandmark.LEFT_HIP.ordinal,
            BodyLandmark.LEFT_KNEE.ordinal,
            BodyLandmark.LEFT_ANKLE.ordinal
        )

        private val RIGHT_JOINT_CAP_INDICES = intArrayOf(
            BodyLandmark.RIGHT_SHOULDER.ordinal,
            BodyLandmark.RIGHT_ELBOW.ordinal,
            BodyLandmark.RIGHT_WRIST.ordinal,
            BodyLandmark.RIGHT_HIP.ordinal,
            BodyLandmark.RIGHT_KNEE.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal
        )

        private fun argbWithAlpha(color: Int, alpha: Int): Int {
            val a = alpha.coerceIn(0, 255)
            return (a shl 24) or (color and 0x00FFFFFF)
        }

        // Pre-allocated static palettes (zero per-frame heap allocations)
        private val GROUNDED_PALETTES: Array<StylePalette> = Array(SkeletonStyle.entries.size) { idx ->
            buildPalette(SkeletonStyle.entries[idx], isAirborne = false)
        }

        private val AIRBORNE_PALETTES: Array<StylePalette> = Array(SkeletonStyle.entries.size) { idx ->
            buildPalette(SkeletonStyle.entries[idx], isAirborne = true)
        }

        private fun buildPalette(style: SkeletonStyle, isAirborne: Boolean): StylePalette = when (style) {
            SkeletonStyle.PRO_WIREFRAME -> StylePalette(
                frontLimb = if (isAirborne) CHROMA_SAFE_MINT else 0xFFE2E8F0.toInt(),
                backLimb = if (isAirborne) 0xFF149E8E.toInt() else 0xFF94A3B8.toInt(),
                torsoFill = 0xAA162235.toInt(),
                rimAccent = if (isAirborne) CHROMA_SAFE_MINT else CYBER_CYAN,
                outlineColor = if (isAirborne) CHROMA_SAFE_MINT else CYBER_CYAN,
                jointCore = WHITE,
                footAccent = if (isAirborne) CHROMA_SAFE_MINT else FOOT_GOLD,
                limbScale = 0.85f
            )
            SkeletonStyle.CYBER_ROBOT -> StylePalette(
                frontLimb = 0xFF4F88B8.toInt(),
                backLimb = 0xFF335C81.toInt(),
                torsoFill = 0xE6284968.toInt(),
                rimAccent = if (isAirborne) CYBER_AMBER else CYBER_CYAN,
                outlineColor = INK_OUTLINE,
                jointCore = if (isAirborne) CYBER_AMBER else CHROMA_SAFE_MINT,
                footAccent = SHOE_DARK,
                limbScale = 1.05f,
                solidShoes = true
            )
            SkeletonStyle.BUNNY -> StylePalette(
                frontLimb = BUNNY_WHITE,
                backLimb = 0xFFD6DAEE.toInt(),
                torsoFill = 0xDCF0F2FF.toInt(),
                rimAccent = if (isAirborne) CHROMA_SAFE_MINT else BUNNY_PINK,
                outlineColor = INK_OUTLINE,
                jointCore = BUNNY_PINK,
                footAccent = if (isAirborne) CHROMA_SAFE_MINT else BUNNY_PINK,
                limbScale = 0.95f,
                solidShoes = true
            )
            SkeletonStyle.NINJA -> StylePalette(
                frontLimb = 0xFF1F2937.toInt(),
                backLimb = NINJA_DARK,
                torsoFill = 0xEB141824.toInt(),
                rimAccent = if (isAirborne) CHROMA_SAFE_MINT else NINJA_CRIMSON,
                outlineColor = INK_OUTLINE,
                jointCore = if (isAirborne) CHROMA_SAFE_MINT else NINJA_CRIMSON,
                footAccent = SHOE_DARK,
                limbScale = 0.96f,
                solidShoes = true
            )
            SkeletonStyle.NEON_AURA -> StylePalette(
                frontLimb = WHITE,
                backLimb = 0xFFCBD5E1.toInt(),
                torsoFill = 0x881A102B.toInt(),
                rimAccent = if (isAirborne) CHROMA_SAFE_MINT else NEON_MAGENTA,
                outlineColor = if (isAirborne) CHROMA_SAFE_MINT else NEON_MAGENTA,
                jointCore = WHITE,
                footAccent = CHROMA_SAFE_MINT,
                limbScale = 0.82f,
                isNeon = true
            )
            SkeletonStyle.KENNEY_ADVENTURER -> StylePalette(
                frontLimb = ADV_AMBER,
                backLimb = 0xFFB87832.toInt(),
                torsoFill = argbWithAlpha(ADV_TEAL, 232),
                rimAccent = if (isAirborne) CHROMA_SAFE_MINT else FOOT_GOLD,
                outlineColor = INK_OUTLINE,
                jointCore = FOOT_GOLD,
                footAccent = 0xFF4A3022.toInt(),
                limbScale = 1.0f,
                solidShoes = true
            )
            SkeletonStyle.KENNEY_ATHLETE -> StylePalette(
                frontLimb = ATH_INDIGO,
                backLimb = 0xFF4338CA.toInt(),
                torsoFill = argbWithAlpha(ATH_CORAL, 232),
                rimAccent = if (isAirborne) CHROMA_SAFE_MINT else CYBER_CYAN,
                outlineColor = INK_OUTLINE,
                jointCore = CHROMA_SAFE_MINT,
                footAccent = SHOE_DARK,
                limbScale = 1.0f,
                solidShoes = true
            )
            SkeletonStyle.KENNEY_ZOMBIE -> StylePalette(
                frontLimb = ZOMBIE_VIOLET,
                backLimb = ZOMBIE_SLATE,
                torsoFill = 0xE63B3258.toInt(),
                rimAccent = if (isAirborne) CHROMA_SAFE_MINT else FOOT_GOLD,
                outlineColor = INK_OUTLINE,
                jointCore = if (isAirborne) CHROMA_SAFE_MINT else FOOT_GOLD,
                footAccent = 0xFF2B223C.toInt(),
                limbScale = 1.0f,
                solidShoes = true
            )
        }
    }

    private val smoother = PoseRenderSmoother()
    private val px = FloatArray(LANDMARK_COUNT)
    private val py = FloatArray(LANDMARK_COUNT)
    private val valid = BooleanArray(LANDMARK_COUNT)
    private val fitTransform = FloatArray(SkeletonCoordinateMapper.TRANSFORM_ARRAY_SIZE)

    // Pre-allocated head metric scratch fields (zero per-frame heap allocations)
    private var headCx = 0f
    private var headCy = 0f
    private var headR = 0f
    private var headTiltDeg = 0f

    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val accentStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val secondaryFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val bitmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

    private val scratchPath = Path()
    private val scratchRect = RectF()

    fun reset() {
        smoother.reset()
    }

    fun draw(
        canvas: Canvas,
        frame: PoseFrame,
        destRect: RectF,
        style: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
        isAirborne: Boolean = false,
        minConfidence: Float = 0.5f,
        fitCenter: Boolean = true,
        isLiveFrontCamera: Boolean = true,
        isAsymmetryOrTripAlert: Boolean = false,
        hologramOpacity: Float = SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY
    ) {
        if (frame.imageWidth <= 0 || frame.imageHeight <= 0 || frame.landmarks.isEmpty()) {
            smoother.reset()
            return
        }
        val w = destRect.width()
        val h = destRect.height()
        if (w <= 1f || h <= 1f) return

        // Update pure-Kotlin normalized smoother, Live front-camera mirroring lock, & anti-swap guard
        smoother.update(frame, minConfidence, isAirborne, isLiveFrontCamera = isLiveFrontCamera)

        if (!SkeletonCoordinateMapper.computeTransform(
                imageWidth = frame.imageWidth,
                imageHeight = frame.imageHeight,
                destLeft = destRect.left,
                destTop = destRect.top,
                destWidth = w,
                destHeight = h,
                fitCenter = fitCenter,
                outTransform = fitTransform
            )
        ) return

        val scaledWidth = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_WIDTH]
        val scaledHeight = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_HEIGHT]
        val offsetX = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_X]
        val offsetY = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_Y]

        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = smoother.valid[i]
            if (valid[i]) {
                px[i] = smoother.normX[i] * scaledWidth + offsetX
                py[i] = smoother.normY[i] * scaledHeight + offsetY
            }
        }

        val u = (min(w, h) / 360f).coerceIn(0.30f, 4.5f)

        // [UI-07] 2D Core-Chain Wireframe: 14 core kinetic chain points (no face/fingers),
        // Left (#2EE59D) vs Right (#38BDF8) color-coding + asymmetry/trip alert.
        if (style == SkeletonStyle.PRO_WIREFRAME) {
            drawCoreChain2DSkeleton(
                canvas = canvas,
                scaledWidth = scaledWidth,
                scaledHeight = scaledHeight,
                offsetX = offsetX,
                offsetY = offsetY,
                u = u,
                isAirborne = isAirborne,
                isAsymmetryOrTripAlert = isAsymmetryOrTripAlert
            )
            return
        }

        // [UI-07 / UI-12] 3D / Character Avatar: skip expensive full-screen saveLayerAlpha when fully opaque (e.g. SKELETON_ONLY / Chroma Key)
        val hologramAlpha = (hologramOpacity.coerceIn(0f, 1f) * 255f).toInt()
        val layerSaveCount = if (hologramAlpha < 255) {
            canvas.saveLayerAlpha(destRect, hologramAlpha)
        } else {
            -1
        }
        try {
            val torsoH = computeTorsoHeight(u)
            val bodyUnit = (torsoH / 100f).coerceIn(0.45f * u, 2.8f * u)
            val pal = paletteFor(style, isAirborne)
            val rimOverride = if (isAsymmetryOrTripAlert) SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR else pal.outlineColor

            // 1. Kinetic Airborne Foot & Wrist Motion Trails (drawn behind limbs)
            drawAirborneTrails(
                canvas,
                scaledWidth,
                scaledHeight,
                offsetX,
                offsetY,
                if (isAsymmetryOrTripAlert) SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR else pal.rimAccent,
                u
            )

            // 2. Back-side limbs + back-side foot + back-side joint caps (occluded cleanly behind torso & front leg)
            drawTaperedBodySide(canvas, isLeft = true, color = pal.backLimb, rim = rimOverride, u = u, bodyUnit = bodyUnit, scale = pal.limbScale, isNeon = pal.isNeon)
            drawFootSide(canvas, isLeft = true, u = u, bodyUnit = bodyUnit, pal = pal, rim = rimOverride)
            drawJointCaps(canvas, style, pal, rimOverride, bodyUnit, LEFT_JOINT_CAP_INDICES)

            // 3. Sculpted Unisex Athletic Torso + Short Collar Stub
            drawSculptedTorso(canvas, pal, rimOverride, u, torsoH)

            // 4. Front-side limbs + front-side foot + front-side joint caps
            drawTaperedBodySide(canvas, isLeft = false, color = pal.frontLimb, rim = rimOverride, u = u, bodyUnit = bodyUnit, scale = pal.limbScale, isNeon = pal.isNeon)
            drawFootSide(canvas, isLeft = false, u = u, bodyUnit = bodyUnit, pal = pal, rim = rimOverride)
            drawJointCaps(canvas, style, pal, rimOverride, bodyUnit, RIGHT_JOINT_CAP_INDICES)

            // 7. Character Head (Kenney CC0 HD head if pre-warmed, else high-craft vector head)
            val kenneyBmp = KenneyHeadAtlas.getIfLoaded(style, isAirborne)
            if (kenneyBmp != null) {
                drawKenneyHeadSprite(canvas, kenneyBmp, u, torsoH)
            } else {
                drawVectorHead(canvas, style, isAirborne, pal, u, torsoH)
            }
        } finally {
            if (layerSaveCount >= 0) {
                canvas.restoreToCount(layerSaveCount)
            }
        }
    }

    /**
     * [UI-07] Zero-GC 14-point Core-Chain 2D Skeleton Renderer.
     * Excludes face/nose and finger landmarks; color-codes Left (#2EE59D) vs Right (#38BDF8)
     * and highlights with high-visibility alert color (#FF3B5C) on asymmetry or trip.
     */
    private fun drawCoreChain2DSkeleton(
        canvas: Canvas,
        scaledWidth: Float,
        scaledHeight: Float,
        offsetX: Float,
        offsetY: Float,
        u: Float,
        isAirborne: Boolean,
        isAsymmetryOrTripAlert: Boolean
    ) {
        val leftColor = if (isAsymmetryOrTripAlert) {
            SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
        } else {
            SkeletonCoordinateMapper.LEFT_LIMB_COLOR
        }
        val rightColor = if (isAsymmetryOrTripAlert) {
            SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
        } else {
            SkeletonCoordinateMapper.RIGHT_LIMB_COLOR
        }
        val torsoColor = if (isAsymmetryOrTripAlert) {
            SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
        } else if (isAirborne) {
            CHROMA_SAFE_MINT
        } else {
            0xFFE2E8F0.toInt()
        }

        // Airborne trails behind core chain
        drawAirborneTrails(canvas, scaledWidth, scaledHeight, offsetX, offsetY, torsoColor, u)

        val boneWidth = (3.4f * u).coerceIn(2.0f, 9.0f)
        val alertGlowWidth = boneWidth * 2.1f

        val ls = BodyLandmark.LEFT_SHOULDER.ordinal
        val rs = BodyLandmark.RIGHT_SHOULDER.ordinal
        val le = BodyLandmark.LEFT_ELBOW.ordinal
        val re = BodyLandmark.RIGHT_ELBOW.ordinal
        val lw = BodyLandmark.LEFT_WRIST.ordinal
        val rw = BodyLandmark.RIGHT_WRIST.ordinal
        val lh = BodyLandmark.LEFT_HIP.ordinal
        val rh = BodyLandmark.RIGHT_HIP.ordinal
        val lk = BodyLandmark.LEFT_KNEE.ordinal
        val rk = BodyLandmark.RIGHT_KNEE.ordinal
        val la = BodyLandmark.LEFT_ANKLE.ordinal
        val ra = BodyLandmark.RIGHT_ANKLE.ordinal
        val lf = BodyLandmark.LEFT_FOOT_INDEX.ordinal
        val rf = BodyLandmark.RIGHT_FOOT_INDEX.ordinal

        // Core torso frame (shoulders & hips)
        drawCoreBone(canvas, ls, rs, torsoColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, lh, rh, torsoColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, ls, lh, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, rs, rh, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)

        // Left kinetic chain (#2EE59D)
        drawCoreBone(canvas, ls, le, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, le, lw, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, lh, lk, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, lk, la, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, la, lf, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)

        // Right kinetic chain (#38BDF8)
        drawCoreBone(canvas, rs, re, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, re, rw, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, rh, rk, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, rk, ra, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, ra, rf, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)

        // Core-chain joint nodes (strictly the 14 core landmarks, no face/nose/fingers)
        val jointRadius = (4.0f * u).coerceIn(2.5f, 10.0f)
        accentStrokePaint.strokeWidth = (1.6f * u).coerceAtLeast(1.0f)
        for (i in 0 until SkeletonCoordinateMapper.CORE_CHAIN_INDICES.size) {
            val idx = SkeletonCoordinateMapper.CORE_CHAIN_INDICES[i]
            if (!valid[idx]) continue
            val isLeftJoint = (i % 2 == 0)
            val nodeColor = if (isLeftJoint) leftColor else rightColor
            fillPaint.color = WHITE
            accentStrokePaint.color = nodeColor
            canvas.drawCircle(px[idx], py[idx], jointRadius, fillPaint)
            canvas.drawCircle(px[idx], py[idx], jointRadius, accentStrokePaint)
        }
    }

    private fun drawCoreBone(
        canvas: Canvas,
        idx1: Int,
        idx2: Int,
        color: Int,
        strokeWidth: Float,
        isAlert: Boolean,
        alertGlowWidth: Float
    ) {
        if (!valid[idx1] || !valid[idx2]) return
        if (isAlert) {
            glowPaint.color = withAlpha(SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR, 96)
            glowPaint.strokeWidth = alertGlowWidth
            canvas.drawLine(px[idx1], py[idx1], px[idx2], py[idx2], glowPaint)
        }
        accentStrokePaint.color = color
        accentStrokePaint.strokeWidth = strokeWidth
        canvas.drawLine(px[idx1], py[idx1], px[idx2], py[idx2], accentStrokePaint)
    }

    private fun computeTorsoHeight(u: Float): Float {
        val ls = BodyLandmark.LEFT_SHOULDER.ordinal
        val rs = BodyLandmark.RIGHT_SHOULDER.ordinal
        val lh = BodyLandmark.LEFT_HIP.ordinal
        val rh = BodyLandmark.RIGHT_HIP.ordinal
        return if (valid[ls] && valid[rs] && valid[lh] && valid[rh]) {
            val shX = (px[ls] + px[rs]) * 0.5f
            val shY = (py[ls] + py[rs]) * 0.5f
            val hpX = (px[lh] + px[rh]) * 0.5f
            val hpY = (py[lh] + py[rh]) * 0.5f
            hypot((hpX - shX).toDouble(), (hpY - shY).toDouble()).toFloat().coerceAtLeast(36f * u)
        } else {
            72f * u
        }
    }

    private fun paletteFor(style: SkeletonStyle, isAirborne: Boolean): StylePalette =
        if (isAirborne) AIRBORNE_PALETTES[style.ordinal] else GROUNDED_PALETTES[style.ordinal]

    private fun drawAirborneTrails(
        canvas: Canvas,
        scaledW: Float,
        scaledH: Float,
        offsetX: Float,
        offsetY: Float,
        accent: Int,
        u: Float
    ) {
        val count = smoother.trailCount
        if (count < 2) return
        val cap = PoseRenderSmoother.TRAIL_CAPACITY
        val start = (smoother.trailHead - count + cap) % cap

        for (j in 0 until PoseRenderSmoother.TRAIL_JOINT_COUNT) {
            var prevX = 0f
            var prevY = 0f
            var hasPrev = false
            for (step in 0 until count) {
                val idx = (start + step) % cap
                if (!smoother.trailValid[j][idx]) {
                    hasPrev = false
                    continue
                }
                val cx = smoother.trailX[j][idx] * scaledW + offsetX
                val cy = smoother.trailY[j][idx] * scaledH + offsetY
                if (hasPrev) {
                    val frac = (step + 1).toFloat() / count.toFloat()
                    glowPaint.color = withAlpha(accent, (frac * 115f).toInt())
                    glowPaint.strokeWidth = (1.8f + frac * 3.4f) * u
                    canvas.drawLine(prevX, prevY, cx, cy, glowPaint)
                }
                prevX = cx
                prevY = cy
                hasPrev = true
            }
        }
    }

    private fun drawTaperedBodySide(
        canvas: Canvas,
        isLeft: Boolean,
        color: Int,
        rim: Int,
        u: Float,
        bodyUnit: Float,
        scale: Float,
        isNeon: Boolean
    ) {
        val sh = if (isLeft) BodyLandmark.LEFT_SHOULDER.ordinal else BodyLandmark.RIGHT_SHOULDER.ordinal
        val el = if (isLeft) BodyLandmark.LEFT_ELBOW.ordinal else BodyLandmark.RIGHT_ELBOW.ordinal
        val wr = if (isLeft) BodyLandmark.LEFT_WRIST.ordinal else BodyLandmark.RIGHT_WRIST.ordinal
        val hp = if (isLeft) BodyLandmark.LEFT_HIP.ordinal else BodyLandmark.RIGHT_HIP.ordinal
        val kn = if (isLeft) BodyLandmark.LEFT_KNEE.ordinal else BodyLandmark.RIGHT_KNEE.ordinal
        val an = if (isLeft) BodyLandmark.LEFT_ANKLE.ordinal else BodyLandmark.RIGHT_ANKLE.ordinal

        // Thigh & Shin (torsoH-proportional athletic unisex tapered capsules: hip -> knee -> ankle)
        drawTaperedCapsule(canvas, hp, kn, r1 = 14.2f * bodyUnit * scale, r2 = 10.6f * bodyUnit * scale, fill = color, rim = rim, u = u, isNeon = isNeon)
        drawTaperedCapsule(canvas, kn, an, r1 = 10.4f * bodyUnit * scale, r2 = 7.2f * bodyUnit * scale, fill = color, rim = rim, u = u, isNeon = isNeon)

        // Upper Arm & Forearm (torsoH-proportional athletic unisex tapered capsules: shoulder -> elbow -> wrist)
        drawTaperedCapsule(canvas, sh, el, r1 = 10.8f * bodyUnit * scale, r2 = 8.4f * bodyUnit * scale, fill = color, rim = rim, u = u, isNeon = isNeon)
        drawTaperedCapsule(canvas, el, wr, r1 = 8.2f * bodyUnit * scale, r2 = 6.0f * bodyUnit * scale, fill = color, rim = rim, u = u, isNeon = isNeon)
    }

    /**
     * Draws a seamless tapered capsule between two joints using pre-allocated [scratchPath]
     * (zero per-frame allocations). Renders an expanded outer rim silhouette behind the inner
     * fill and rounded end-caps so no crossbar line ever cuts across joints.
     */
    private fun drawTaperedCapsule(
        canvas: Canvas,
        idx1: Int,
        idx2: Int,
        r1: Float,
        r2: Float,
        fill: Int,
        rim: Int,
        u: Float,
        isNeon: Boolean
    ) {
        if (!valid[idx1] || !valid[idx2]) return
        val x1 = px[idx1]
        val y1 = py[idx1]
        val x2 = px[idx2]
        val y2 = py[idx2]
        val dx = x2 - x1
        val dy = y2 - y1
        val len = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (len < 1f) return

        val nx = -dy / len
        val ny = dx / len

        if (isNeon) {
            glowPaint.color = withAlpha(rim, 48)
            glowPaint.strokeWidth = (r1 + r2) * 1.9f
            canvas.drawLine(x1, y1, x2, y2, glowPaint)
            glowPaint.color = withAlpha(rim, 115)
            glowPaint.strokeWidth = (r1 + r2) * 1.15f
            canvas.drawLine(x1, y1, x2, y2, glowPaint)
        }

        // Outer silhouette rim pass (drawn behind fill + end-caps so joints remain clean)
        val rimPad = (1.6f * u).coerceAtLeast(1.2f)
        val or1 = r1 + rimPad
        val or2 = r2 + rimPad
        scratchPath.reset()
        scratchPath.moveTo(x1 + nx * or1, y1 + ny * or1)
        scratchPath.lineTo(x2 + nx * or2, y2 + ny * or2)
        scratchPath.lineTo(x2 - nx * or2, y2 - ny * or2)
        scratchPath.lineTo(x1 - nx * or1, y1 - ny * or1)
        scratchPath.close()
        fillPaint.color = withAlpha(rim, if (isNeon) 235 else 185)
        canvas.drawPath(scratchPath, fillPaint)
        canvas.drawCircle(x1, y1, or1, fillPaint)
        canvas.drawCircle(x2, y2, or2, fillPaint)

        // Inner capsule fill pass
        scratchPath.reset()
        scratchPath.moveTo(x1 + nx * r1, y1 + ny * r1)
        scratchPath.lineTo(x2 + nx * r2, y2 + ny * r2)
        scratchPath.lineTo(x2 - nx * r2, y2 - ny * r2)
        scratchPath.lineTo(x1 - nx * r1, y1 - ny * r1)
        scratchPath.close()
        fillPaint.color = fill
        canvas.drawPath(scratchPath, fillPaint)
        canvas.drawCircle(x1, y1, r1, fillPaint)
        canvas.drawCircle(x2, y2, r2, fillPaint)
    }

    private fun drawSculptedTorso(canvas: Canvas, pal: StylePalette, rim: Int, u: Float, torsoH: Float) {
        val ls = BodyLandmark.LEFT_SHOULDER.ordinal
        val rs = BodyLandmark.RIGHT_SHOULDER.ordinal
        val lh = BodyLandmark.LEFT_HIP.ordinal
        val rh = BodyLandmark.RIGHT_HIP.ordinal
        if (!valid[ls] || !valid[rs] || !valid[lh] || !valid[rh]) return

        val shMidX = (px[ls] + px[rs]) * 0.5f
        val shMidY = (py[ls] + py[rs]) * 0.5f
        val hpMidX = (px[lh] + px[rh]) * 0.5f
        val hpMidY = (py[lh] + py[rh]) * 0.5f

        // Enforce unisex athletic volume on front/3/4 views while keeping side-profile torso natural
        val shDirX = px[ls] - px[rs]
        val hpDirX = px[lh] - px[rh]
        val torsoSign = if (shDirX + hpDirX >= 0f) 1f else -1f
        val shHalfW = max(abs(shDirX) * 0.5f * 1.22f, torsoH * 0.22f)
        val hpHalfW = max(abs(hpDirX) * 0.5f * 1.20f, torsoH * 0.18f)

        val lsX = shMidX + torsoSign * shHalfW
        val rsX = shMidX - torsoSign * shHalfW
        val lsY = py[ls] - torsoH * 0.04f
        val rsY = py[rs] - torsoH * 0.04f

        val lhX = hpMidX + torsoSign * hpHalfW
        val rhX = hpMidX - torsoSign * hpHalfW
        val lhY = py[lh] + torsoH * 0.06f
        val rhY = py[rh] + torsoH * 0.06f

        // Short, sturdy unisex collar/neck stub visible cleanly below seated chin
        val neckHalfW = torsoH * 0.115f
        val neckTopY = shMidY - torsoH * 0.16f
        scratchRect.set(shMidX - neckHalfW, neckTopY, shMidX + neckHalfW, shMidY + torsoH * 0.05f)
        fillPaint.color = pal.backLimb
        canvas.drawRoundRect(scratchRect, neckHalfW * 0.45f, neckHalfW * 0.45f, fillPaint)

        scratchPath.reset()
        scratchPath.moveTo(lsX, lsY)
        scratchPath.lineTo(rsX, rsY)
        scratchPath.lineTo(rhX, rhY)
        scratchPath.lineTo(lhX, lhY)
        scratchPath.close()

        fillPaint.color = pal.torsoFill
        canvas.drawPath(scratchPath, fillPaint)

        accentStrokePaint.color = rim
        accentStrokePaint.strokeWidth = 2.4f * u
        canvas.drawPath(scratchPath, accentStrokePaint)

        // Center chest athletic core badge
        val cx = (shMidX + hpMidX) * 0.5f
        val cy = shMidY + (hpMidY - shMidY) * 0.34f
        secondaryFillPaint.color = pal.rimAccent
        canvas.drawCircle(cx, cy, (torsoH * 0.095f).coerceIn(4.5f * u, 14f * u), secondaryFillPaint)
    }

    private fun drawJointCaps(
        canvas: Canvas,
        style: SkeletonStyle,
        pal: StylePalette,
        rim: Int,
        bodyUnit: Float,
        jointIndices: IntArray
    ) {
        val r = (4.2f * bodyUnit).coerceAtLeast(2.2f)
        fillPaint.color = pal.jointCore
        accentStrokePaint.color = rim
        accentStrokePaint.strokeWidth = (1.5f * bodyUnit).coerceAtLeast(1.0f)
        for (i in jointIndices) {
            if (!valid[i]) continue
            if (style == SkeletonStyle.CYBER_ROBOT) {
                scratchRect.set(px[i] - r, py[i] - r, px[i] + r, py[i] + r)
                canvas.drawRect(scratchRect, fillPaint)
                canvas.drawRect(scratchRect, accentStrokePaint)
            } else {
                canvas.drawCircle(px[i], py[i], r, fillPaint)
                canvas.drawCircle(px[i], py[i], r, accentStrokePaint)
            }
        }
    }

    private fun drawKenneyHeadSprite(canvas: Canvas, bmp: Bitmap, u: Float, torsoH: Float) {
        if (!computeHeadMetrics(u, torsoH)) return
        val hx = headCx
        val hy = headCy
        val hr = headR
        val tiltDeg = headTiltDeg
        val headH = hr * 2.35f
        val headW = headH * (bmp.width.toFloat() / max(1, bmp.height).toFloat())

        canvas.save()
        canvas.translate(hx, hy)
        if (abs(tiltDeg) > 0.5f) {
            canvas.rotate(tiltDeg.coerceIn(-20f, 20f))
        }
        // Bottom edge sits at hy + headH * 0.42f = hy + 0.987f * hr (cleanly above collar/shoulders)
        scratchRect.set(-headW * 0.5f, -headH * 0.58f, headW * 0.5f, headH * 0.42f)
        canvas.drawBitmap(bmp, null, scratchRect, bitmapPaint)
        canvas.restore()
    }

    private fun drawVectorHead(canvas: Canvas, style: SkeletonStyle, isAirborne: Boolean, pal: StylePalette, u: Float, torsoH: Float) {
        if (!computeHeadMetrics(u, torsoH)) return
        val hx = headCx
        val hy = headCy
        val hr = headR

        when (style) {
            SkeletonStyle.BUNNY -> {
                val earAccent = if (isAirborne) CHROMA_SAFE_MINT else BUNNY_PINK
                val earH = hr * 2.05f
                val earW = hr * 0.42f
                fillPaint.color = BUNNY_WHITE
                accentStrokePaint.color = earAccent
                accentStrokePaint.strokeWidth = 2.0f * u
                for (side in -1..1 step 2) {
                    val cx = hx + side * hr * 0.45f
                    val topY = hy - hr * 0.72f - earH
                    val botY = hy - hr * 0.45f
                    scratchRect.set(cx - earW, topY, cx + earW, botY)
                    canvas.drawOval(scratchRect, fillPaint)
                    canvas.drawOval(scratchRect, accentStrokePaint)
                    secondaryFillPaint.color = earAccent
                    scratchRect.set(cx - earW * 0.48f, topY + earH * 0.22f, cx + earW * 0.48f, botY - earH * 0.14f)
                    canvas.drawOval(scratchRect, secondaryFillPaint)
                }
                fillPaint.color = withAlpha(BUNNY_WHITE, 238)
                canvas.drawCircle(hx, hy, hr * 0.90f, fillPaint)
                canvas.drawCircle(hx, hy, hr * 0.90f, accentStrokePaint)
                fillPaint.color = NINJA_DARK
                canvas.drawCircle(hx - hr * 0.28f, hy - hr * 0.08f, 2.3f * u, fillPaint)
                canvas.drawCircle(hx + hr * 0.28f, hy - hr * 0.08f, 2.3f * u, fillPaint)
                secondaryFillPaint.color = BUNNY_PINK
                canvas.drawCircle(hx, hy + hr * 0.16f, 2.5f * u, secondaryFillPaint)
            }
            SkeletonStyle.NINJA -> {
                val bladeAccent = pal.rimAccent
                fillPaint.color = withAlpha(NINJA_DARK, 240)
                canvas.drawCircle(hx, hy, hr * 0.92f, fillPaint)
                secondaryFillPaint.color = bladeAccent
                scratchRect.set(hx - hr * 0.92f, hy - hr * 0.40f, hx + hr * 0.92f, hy - hr * 0.10f)
                canvas.drawRoundRect(scratchRect, hr * 0.10f, hr * 0.10f, secondaryFillPaint)
                accentStrokePaint.color = bladeAccent
                accentStrokePaint.strokeWidth = 3.0f * u
                canvas.drawLine(hx + hr * 0.85f, hy - hr * 0.26f, hx + hr * 1.85f, hy - hr * 0.52f, accentStrokePaint)
                canvas.drawLine(hx + hr * 0.85f, hy - hr * 0.16f, hx + hr * 1.70f, hy + hr * 0.12f, accentStrokePaint)
                fillPaint.color = WHITE
                canvas.drawCircle(hx - hr * 0.28f, hy + hr * 0.06f, 2.2f * u, fillPaint)
                canvas.drawCircle(hx + hr * 0.28f, hy + hr * 0.06f, 2.2f * u, fillPaint)
            }
            SkeletonStyle.CYBER_ROBOT -> {
                scratchRect.set(hx - hr * 0.95f, hy - hr * 0.95f, hx + hr * 0.95f, hy + hr * 0.85f)
                fillPaint.color = withAlpha(CYBER_STEEL, 232)
                canvas.drawRoundRect(scratchRect, hr * 0.25f, hr * 0.25f, fillPaint)
                accentStrokePaint.color = pal.rimAccent
                accentStrokePaint.strokeWidth = 2.2f * u
                canvas.drawRoundRect(scratchRect, hr * 0.25f, hr * 0.25f, accentStrokePaint)
                scratchRect.set(hx - hr * 0.72f, hy - hr * 0.20f, hx + hr * 0.72f, hy + hr * 0.16f)
                secondaryFillPaint.color = pal.jointCore
                canvas.drawRoundRect(scratchRect, hr * 0.12f, hr * 0.12f, secondaryFillPaint)
            }
            else -> {
                // Clean athletic/kinetic helmet silhouette for Pro, Neon, and fallback
                fillPaint.color = pal.torsoFill
                canvas.drawCircle(hx, hy, hr * 0.82f, fillPaint)
                accentStrokePaint.color = pal.rimAccent
                accentStrokePaint.strokeWidth = 2.4f * u
                canvas.drawCircle(hx, hy, hr * 0.82f, accentStrokePaint)
                secondaryFillPaint.color = WHITE
                canvas.drawCircle(hx, hy, 2.8f * u, secondaryFillPaint)
            }
        }
    }

    private fun drawFootSide(canvas: Canvas, isLeft: Boolean, u: Float, bodyUnit: Float, pal: StylePalette, rim: Int) {
        val ankle = if (isLeft) BodyLandmark.LEFT_ANKLE.ordinal else BodyLandmark.RIGHT_ANKLE.ordinal
        val heel = if (isLeft) BodyLandmark.LEFT_HEEL.ordinal else BodyLandmark.RIGHT_HEEL.ordinal
        val toe = if (isLeft) BodyLandmark.LEFT_FOOT_INDEX.ordinal else BodyLandmark.RIGHT_FOOT_INDEX.ordinal
        if (pal.solidShoes) {
            val rAnkle = 8.0f * bodyUnit * pal.limbScale
            val rToe = 6.6f * bodyUnit * pal.limbScale
            drawTaperedCapsule(
                canvas, ankle, toe,
                r1 = rAnkle, r2 = rToe, fill = pal.footAccent, rim = rim, u = u, isNeon = false
            )
        } else {
            accentStrokePaint.color = pal.footAccent
            accentStrokePaint.strokeWidth = 3.2f * u
            fillPaint.color = pal.footAccent
            drawSingleFoot(canvas, ankle, heel, toe, u)
        }
    }

    private fun drawSingleFoot(canvas: Canvas, ankle: Int, heel: Int, toe: Int, u: Float) {
        if (valid[ankle] && valid[toe]) canvas.drawLine(px[ankle], py[ankle], px[toe], py[toe], accentStrokePaint)
        if (valid[heel] && valid[toe]) canvas.drawLine(px[heel], py[heel], px[toe], py[toe], accentStrokePaint)
        if (valid[ankle] && valid[heel]) canvas.drawLine(px[ankle], py[ankle], px[heel], py[heel], accentStrokePaint)
        if (valid[toe]) canvas.drawCircle(px[toe], py[toe], 3.4f * u, fillPaint)
    }

    private fun computeHeadMetrics(u: Float, torsoH: Float): Boolean {
        val nose = BodyLandmark.NOSE.ordinal
        val ls = BodyLandmark.LEFT_SHOULDER.ordinal
        val rs = BodyLandmark.RIGHT_SHOULDER.ordinal
        val lh = BodyLandmark.LEFT_HIP.ordinal
        val rh = BodyLandmark.RIGHT_HIP.ordinal

        headTiltDeg = if (valid[ls] && valid[rs] && valid[lh] && valid[rh]) {
            val shX = (px[ls] + px[rs]) * 0.5f
            val shY = (py[ls] + py[rs]) * 0.5f
            val hpX = (px[lh] + px[rh]) * 0.5f
            val hpY = (py[lh] + py[rh]) * 0.5f
            Math.toDegrees(atan2((hpY - shY).toDouble(), (hpX - shX).toDouble()) - Math.PI / 2.0).toFloat() * 0.55f
        } else {
            0f
        }

        val radius = (torsoH * 0.31f).coerceIn(14f * u, 50f * u)
        headR = radius
        when {
            valid[ls] && valid[rs] -> {
                val shX = (px[ls] + px[rs]) * 0.5f
                val shY = (py[ls] + py[rs]) * 0.5f
                headCx = if (valid[nose]) shX * 0.45f + px[nose] * 0.55f else shX
                // Seat chin at shY - 0.08 * torsoH so the short sturdy collar stays visible above shoulders
                val chinTargetY = shY - torsoH * 0.08f
                val seatedY = chinTargetY - radius * 0.987f
                headCy = if (valid[nose]) {
                    (seatedY * 0.76f + py[nose] * 0.24f).coerceIn(shY - radius * 1.38f, shY - radius * 1.08f)
                } else {
                    seatedY
                }
            }
            valid[nose] -> {
                headCx = px[nose]
                headCy = py[nose]
            }
            else -> return false
        }
        return true
    }

    // Pre-allocated Zero-GC buffers for [UI-01] 3D rope catenary arc
    private val ropeArcX = FloatArray(ROPE_ARC_SEGMENTS + 1)
    private val ropeArcY = FloatArray(ROPE_ARC_SEGMENTS + 1)
    private val ropeArcZ = FloatArray(ROPE_ARC_SEGMENTS + 1)
    private val ropeArcPath = Path()
    private val ropeArcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    /**
     * Renders the continuous 3D catenary rope phase arc driven by [RopePhaseKalmanSolver] (`thetaRad`).
     * Zero per-frame heap allocations.
     */
    fun drawRopePhaseArc(
        canvas: Canvas,
        width: Float,
        height: Float,
        frame: PoseFrame,
        thetaRad: Float,
        projection: RopeArcProjection = RopeArcProjection.FRONT,
        mirrorX: Boolean = false,
        fitCenter: Boolean = true
    ) {
        if (frame.imageWidth <= 0 || frame.imageHeight <= 0 || width <= 1f || height <= 1f) return
        val lw = frame.landmarks[BodyLandmark.LEFT_WRIST] ?: return
        val rw = frame.landmarks[BodyLandmark.RIGHT_WRIST] ?: return
        if (lw.confidence < 0.2f || rw.confidence < 0.2f) return
        if (!lw.x.isFinite() || !lw.y.isFinite() || !rw.x.isFinite() || !rw.y.isFinite()) return

        if (!SkeletonCoordinateMapper.computeTransform(
                imageWidth = frame.imageWidth,
                imageHeight = frame.imageHeight,
                destLeft = 0f,
                destTop = 0f,
                destWidth = width,
                destHeight = height,
                fitCenter = fitCenter,
                outTransform = fitTransform
            )
        ) return

        val invW = 1f / frame.imageWidth.toFloat()
        val invH = 1f / frame.imageHeight.toFloat()
        val rawLwNx = lw.x * invW
        val rawRwNx = rw.x * invW
        val lwX = if (mirrorX) 1f - rawLwNx else rawLwNx
        val rwX = if (mirrorX) 1f - rawRwNx else rawRwNx
        val lwY = lw.y * invH
        val rwY = rw.y * invH
        val leftAnkle = frame.landmarks[BodyLandmark.LEFT_ANKLE]
        val rightAnkle = frame.landmarks[BodyLandmark.RIGHT_ANKLE]
        val ankleY = when {
            leftAnkle != null && leftAnkle.y.isFinite() -> leftAnkle.y * invH
            rightAnkle != null && rightAnkle.y.isFinite() -> rightAnkle.y * invH
            else -> max(lwY, rwY) + 0.35f
        }
        val wristMidY = (lwY + rwY) * 0.5f
        val ropeLen = (ankleY - wristMidY + 0.04f).coerceIn(0.18f, 0.75f)

        computeRopeCatenary3D(
            leftWristX = lwX,
            leftWristY = lwY,
            rightWristX = rwX,
            rightWristY = rwY,
            thetaRad = thetaRad,
            ropeLengthNorm = ropeLen,
            projection = projection,
            outX = ropeArcX,
            outY = ropeArcY,
            outZ = ropeArcZ
        )

        val scaledW = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_WIDTH]
        val scaledH = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_HEIGHT]
        val offsetX = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_X]
        val offsetY = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_Y]

        ropeArcPath.reset()
        ropeArcPath.moveTo(ropeArcX[0] * scaledW + offsetX, ropeArcY[0] * scaledH + offsetY)
        for (i in 1..ROPE_ARC_SEGMENTS) {
            ropeArcPath.lineTo(ropeArcX[i] * scaledW + offsetX, ropeArcY[i] * scaledH + offsetY)
        }

        val midZ = ropeArcZ[ROPE_ARC_SEGMENTS / 2]
        val isFront = midZ >= 0f
        val baseStroke = (min(width, height) * 0.0065f).coerceIn(2.5f, 7f)
        ropeArcPaint.strokeWidth = if (isFront) baseStroke * 1.25f else baseStroke * 0.8f
        ropeArcPaint.color = withAlpha(CHROMA_SAFE_MINT, if (isFront) 215 else 105)
        canvas.drawPath(ropeArcPath, ropeArcPaint)
    }

    private fun withAlpha(color: Int, alpha: Int): Int {
        return Color.argb(alpha.coerceIn(0, 255), Color.red(color), Color.green(color), Color.blue(color))
    }
}
