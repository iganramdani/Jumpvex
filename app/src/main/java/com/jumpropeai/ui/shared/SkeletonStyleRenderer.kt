package com.jumpropeai.ui.shared

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

enum class SkeletonStyle(val label: String) {
    SIGNATURE_JUMPVEX("Signature"),
    PRO_WIREFRAME("Standard")
}

enum class SignatureGender(val label: String) {
    AUTO("Auto"),
    MALE("Male"),
    FEMALE("Female")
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
    var bestDiff = absDiffLong(best.timestampMs, timestampMs)
    if (lo > 0) {
        val prev = poseFrames[lo - 1]
        val prevDiff = absDiffLong(prev.timestampMs, timestampMs)
        if (prevDiff < bestDiff) {
            best = prev
            bestDiff = prevDiff
        }
    }
    return if (bestDiff <= maxDeltaMs) best else null
}

/**
 * [UI-14] Zero-GC sub-frame 60 FPS pose bracket resolver with graceful hold & ease-out fade (`150 ms - 700 ms`).
 *
 * Writes `[indexA, indexB]` into caller-owned [outIndices] (size >= 2) and returns the opacity multiplier
 * in `0f..1f`:
 * - Inside `[frameA.ts, frameB.ts]` with `gap <= maxInterpGapMs`: returns `1.0f` for linear sub-frame blending.
 * - Within `<= holdStartMs` of nearest frame: returns `1.0f` (`indexA == indexB`).
 * - Between `holdStartMs` and `holdFadeMaxMs` of nearest frame: holds pose with smooth ease-out fade `(1 -> 0)`.
 * - Beyond `holdFadeMaxMs`: writes `[-1, -1]` and returns `0f`.
 */
fun resolveBracketingPoseFrames(
    poseFrames: List<PoseFrame>,
    timestampMs: Long,
    outIndices: IntArray,
    maxInterpGapMs: Long = 220L,
    holdStartMs: Long = 150L,
    holdFadeMaxMs: Long = 700L
): Float {
    if (outIndices.size < 2 || poseFrames.isEmpty()) {
        if (outIndices.size >= 2) {
            outIndices[0] = -1
            outIndices[1] = -1
        }
        return 0f
    }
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

    // Check if timestampMs is strictly bracketed between (lo - 1) and lo
    if (lo > 0) {
        val prevIdx = lo - 1
        val tsA = poseFrames[prevIdx].timestampMs
        val tsB = poseFrames[lo].timestampMs
        if (timestampMs in tsA..tsB) {
            val span = absDiffLong(tsB, tsA)
            if (span <= maxInterpGapMs) {
                outIndices[0] = prevIdx
                outIndices[1] = lo
                return 1.0f
            }
            // Large internal gap: hold/fade nearest side
            val diffA = absDiffLong(timestampMs, tsA)
            val diffB = absDiffLong(tsB, timestampMs)
            val nearestIdx = if (diffA <= diffB) prevIdx else lo
            val nearestDiff = min(diffA, diffB)
            return computeHoldFadeAlpha(nearestIdx, nearestDiff, holdStartMs, holdFadeMaxMs, outIndices)
        }
    }

    // Outside interior bracket (before first frame, at exact frame, or after last frame)
    var nearestIdx = lo
    var nearestDiff = absDiffLong(poseFrames[lo].timestampMs, timestampMs)
    if (lo > 0) {
        val prevDiff = absDiffLong(poseFrames[lo - 1].timestampMs, timestampMs)
        if (prevDiff < nearestDiff) {
            nearestIdx = lo - 1
            nearestDiff = prevDiff
        }
    }
    return computeHoldFadeAlpha(nearestIdx, nearestDiff, holdStartMs, holdFadeMaxMs, outIndices)
}

private fun absDiffLong(a: Long, b: Long): Long {
    val diff = if (a >= b) a - b else b - a
    return if (diff < 0L) Long.MAX_VALUE else diff
}

private fun computeHoldFadeAlpha(
    nearestIdx: Int,
    diffMs: Long,
    holdStartMs: Long,
    holdFadeMaxMs: Long,
    outIndices: IntArray
): Float {
    if (diffMs < 0L) {
        outIndices[0] = -1
        outIndices[1] = -1
        return 0f
    }
    if (diffMs <= holdStartMs) {
        outIndices[0] = nearestIdx
        outIndices[1] = nearestIdx
        return 1.0f
    }
    if (diffMs >= holdFadeMaxMs) {
        outIndices[0] = -1
        outIndices[1] = -1
        return 0f
    }
    val span = (holdFadeMaxMs - holdStartMs).coerceAtLeast(1L).toFloat()
    val u = ((diffMs - holdStartMs).toFloat() / span).coerceIn(0f, 1f)
    // Smooth quadratic ease-out fade
    val alpha = (1f - u) * (1f - u)
    outIndices[0] = nearestIdx
    outIndices[1] = nearestIdx
    return alpha
}

/**
 * Jumpvex Engine v20 ([UI-14]) — Zero-GC AAA 2.5D Skeleton Engine v2.
 *
 * Consolidates all legacy cartoon skins into two flagship identities:
 * 1. `Signature Jumpvex` (`SIGNATURE_JUMPVEX`) with `Auto / Male (Midnight Pulse) / Female (Midnight Aurora)`:
 *    - Matte Obsidian (`#121A2B`) athletic body with dual-tone kinetic accents
 *    - True 3D per-limb Painter's Algorithm Z-sorting across 11 independent segments (`torsoNormalizedZ`)
 *    - Anatomical online bone & shoe length clamp
 *    - 2.5D head yaw tracking with open-chin cyber-visor + spring-physics twin ponytail ribbons (Female)
 *    - Smooth exponential airborne glow envelope (anti-strobe ARGB lerp)
 * 2. `Standard` (`PRO_WIREFRAME` — Pro 14-Point Biomechanical Wireframe):
 *    - Left Ice Mint (`#2EE59D`) vs Right Sky Cyan (`#38BDF8`), hollow joint rings, foot triangles, zero face clutter.
 */
class SkeletonStyleRenderer(
    private val offlineZeroLag: Boolean = false
) {

    private data class SignaturePalette(
        val bodyFill: Int,
        val bodyShade: Int,
        val torsoFill: Int,
        val leftAccent: Int,
        val rightAccent: Int,
        val airborneBoost: Int,
        val jointCore: Int,
        val shoeFill: Int,
        val limbScale: Float
    )

    companion object {
        // Chroma-safe cyan-shifted IceMint (stays cleanly outside #00FF00 key tolerance)
        const val CHROMA_SAFE_MINT = 0xFF20E0C8.toInt()
        const val ROPE_ARC_SEGMENTS = 16

        // [UI-14] Signature Jumpvex Palettes (100% chroma-safe, zero #00FF00 collision)
        private const val OBSIDIAN_BODY = 0xFF121A2B.toInt()
        private const val OBSIDIAN_SHADE = 0xFF0C1220.toInt()
        private const val OBSIDIAN_TORSO = 0xF0121A2B.toInt()
        private const val SHOE_OBSIDIAN = 0xFF192338.toInt()
        private const val SKY_CYAN = 0xFF38BDF8.toInt()
        private const val AURORA_ROSE = 0xFFFF5EA8.toInt()
        private const val ICE_WHITE = 0xFFF8FAFC.toInt()
        private const val HOLLOW_RING_CORE = 0xFF0D1321.toInt()

        // 11-Segment Painter's Algorithm Z-Sort IDs
        const val SEG_TORSO = 0
        const val SEG_L_UPPER_ARM = 1
        const val SEG_L_FOREARM = 2
        const val SEG_R_UPPER_ARM = 3
        const val SEG_R_FOREARM = 4
        const val SEG_L_THIGH = 5
        const val SEG_L_SHIN = 6
        const val SEG_L_FOOT = 7
        const val SEG_R_THIGH = 8
        const val SEG_R_SHIN = 9
        const val SEG_R_FOOT = 10
        const val SEGMENT_COUNT = 11

        // Anatomical Bone-Length Clamp slots
        private const val BONE_UPPER_ARM = 0
        private const val BONE_FOREARM = 1
        private const val BONE_THIGH = 2
        private const val BONE_SHIN = 3
        private const val BONE_FOOT = 4
        private const val BONE_SLOT_COUNT = 5

        private val LANDMARK_COUNT = BodyLandmark.entries.size

        private val MALE_PALETTE = SignaturePalette(
            bodyFill = OBSIDIAN_BODY,
            bodyShade = OBSIDIAN_SHADE,
            torsoFill = OBSIDIAN_TORSO,
            leftAccent = CHROMA_SAFE_MINT,
            rightAccent = SKY_CYAN,
            airborneBoost = ICE_WHITE,
            jointCore = CHROMA_SAFE_MINT,
            shoeFill = SHOE_OBSIDIAN,
            limbScale = 0.98f
        )

        private val FEMALE_PALETTE = SignaturePalette(
            bodyFill = OBSIDIAN_BODY,
            bodyShade = OBSIDIAN_SHADE,
            torsoFill = OBSIDIAN_TORSO,
            leftAccent = CHROMA_SAFE_MINT,
            rightAccent = AURORA_ROSE,
            airborneBoost = ICE_WHITE,
            jointCore = AURORA_ROSE,
            shoeFill = SHOE_OBSIDIAN,
            limbScale = 0.86f
        )

        /**
         * Pure-Kotlin Zero-GC insertion sort placing segment indices in [outOrder] from farthest
         * (largest Z) to closest (smallest/most-negative Z) so closer limbs always render on top.
         */
        fun sortSegmentsByDepthDescending(
            depths: FloatArray,
            outOrder: IntArray,
            count: Int = SEGMENT_COUNT
        ) {
            val n = min(count, min(depths.size, outOrder.size))
            for (i in 0 until n) {
                outOrder[i] = i
            }
            for (i in 1 until n) {
                val keySeg = outOrder[i]
                val rawKey = depths[keySeg]
                val keyDepth = if (rawKey.isFinite()) rawKey else Float.NEGATIVE_INFINITY
                var j = i - 1
                while (j >= 0) {
                    val rawJ = depths[outOrder[j]]
                    val jDepth = if (rawJ.isFinite()) rawJ else Float.NEGATIVE_INFINITY
                    if (jDepth >= keyDepth) break
                    outOrder[j + 1] = outOrder[j]
                    j--
                }
                outOrder[j + 1] = keySeg
            }
        }

        /**
         * Pure-Kotlin Zero-GC ARGB linear interpolation (no `android.graphics.Color` dependency so
         * JVM unit tests can verify smooth airborne glow transitions directly).
         */
        fun lerpArgb(c1: Int, c2: Int, t: Float): Int {
            val u = if (t.isFinite()) t.coerceIn(0f, 1f) else 0f
            val a1 = (c1 ushr 24) and 0xFF
            val r1 = (c1 ushr 16) and 0xFF
            val g1 = (c1 ushr 8) and 0xFF
            val b1 = c1 and 0xFF
            val a2 = (c2 ushr 24) and 0xFF
            val r2 = (c2 ushr 16) and 0xFF
            val g2 = (c2 ushr 8) and 0xFF
            val b2 = c2 and 0xFF
            val a = (a1 + (a2 - a1) * u).toInt().coerceIn(0, 255)
            val r = (r1 + (r2 - r1) * u).toInt().coerceIn(0, 255)
            val g = (g1 + (g2 - g1) * u).toInt().coerceIn(0, 255)
            val b = (b1 + (b2 - b1) * u).toInt().coerceIn(0, 255)
            return (a shl 24) or (r shl 16) or (g shl 8) or b
        }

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
            if (
                !leftWristX.isFinite() ||
                !leftWristY.isFinite() ||
                !rightWristX.isFinite() ||
                !rightWristY.isFinite()
            ) {
                for (i in 0..n) {
                    outX[i] = 0f
                    outY[i] = 0f
                    outZ[i] = 0f
                }
                return
            }
            val safeTheta = if (thetaRad.isFinite()) thetaRad else 0f
            val safeLen = if (ropeLengthNorm.isFinite()) ropeLengthNorm.coerceIn(0.05f, 1.2f) else 0.4f
            val sinT = sin(safeTheta)
            val cosT = cos(safeTheta)

            for (i in 0..n) {
                val u = i.toFloat() / n.toFloat()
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

        const val WRIST_RIBBON_LEN = 6
        const val LANDING_WAVE_DURATION_MS = 520L
        const val BROADCAST_POP_DURATION_MS = 220L

        /**
         * Deterministic cubic ease-out progress in [0, 1] for broadcast landing shockwave rings.
         * Returns -1f outside the active window so callers skip drawing with zero allocations.
         */
        fun computeLandingShockwaveProgress(elapsedMs: Long): Float {
            if (elapsedMs < 0L || elapsedMs > LANDING_WAVE_DURATION_MS) return -1f
            val t = (elapsedMs.toFloat() / LANDING_WAVE_DURATION_MS.toFloat()).coerceIn(0f, 1f)
            val inv = 1f - t
            return (1f - inv * inv * inv).coerceIn(0f, 1f)
        }

        /**
         * Deterministic broadcast counter/trick badge spring-overshoot scale (1.0 -> ~1.16 -> 1.0).
         */
        fun computeBroadcastPopScale(elapsedMs: Long): Float {
            if (elapsedMs < 0L || elapsedMs >= BROADCAST_POP_DURATION_MS) return 1f
            val t = (elapsedMs.toFloat() / BROADCAST_POP_DURATION_MS.toFloat()).coerceIn(0f, 1f)
            val envelope = (1f - t) * (1f - t)
            val pulse = sin(t * PI.toFloat()).coerceAtLeast(0f)
            return (1f + 0.22f * pulse * envelope).coerceIn(1f, 1.22f)
        }
    }

    // Adaptive One-Euro smoother for crisp zero-jitter stillness + zero-lag jump tracking
    private val smoother = if (offlineZeroLag) {
        PoseRenderSmoother(alpha = 1.0f, useOneEuro = false)
    } else {
        PoseRenderSmoother(useOneEuro = true)
    }
    private val px = FloatArray(LANDMARK_COUNT)
    private val py = FloatArray(LANDMARK_COUNT)
    private val pz = FloatArray(LANDMARK_COUNT)
    private val valid = BooleanArray(LANDMARK_COUNT)
    private val fitTransform = FloatArray(SkeletonCoordinateMapper.TRANSFORM_ARRAY_SIZE)

    // Pre-allocated 11-segment Z-sort buffers (Zero-GC)
    private val segDepths = FloatArray(SEGMENT_COUNT)
    private val segOrder = IntArray(SEGMENT_COUNT)

    // Peak upright torso height envelope so forward-leaning sprints never truncate limbs (Zero-GC)
    private var refTorsoH = 0f

    // Smooth Zero-GC PiP auto-framing state (in source-image pixel space)
    private var pipCenterX = 0f
    private var pipCenterY = 0f
    private var pipSpanW = 0f
    private var pipSpanH = 0f
    private var hasPipFrame = false

    // Auto gender proportion EMA (shoulderWidth / hipWidth) + hysteresis
    private var autoProportionEma = 1.15f
    private var hasAutoProportion = false
    private var autoResolvedFemale = false

    // Smooth airborne glow envelope (0..1) + timestamp tracking
    private var airborneGlow = 0f
    private var lastGlowTsMs = Long.MIN_VALUE

    // Pre-allocated head metrics + 2.5D yaw + Female twin ponytail spring-damper state (Zero-GC)
    private var headCx = 0f
    private var headCy = 0f
    private var headR = 0f
    private var headTiltDeg = 0f
    private var headYaw = 0f
    private var prevHeadCx = 0f
    private var prevHeadCy = 0f
    private var hasPrevHead = false
    private var ponytailLagX = 0f
    private var ponytailLagY = 0f
    private var ponytailVelX = 0f
    private var ponytailVelY = 0f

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

    private val scratchPath = Path()
    private val scratchRect = RectF()

    // Pre-allocated Zero-GC Broadcast Kinetic FX buffers (Wrist Motion Ribbon + Landing Shockwave)
    private val leftWristRibbonX = FloatArray(WRIST_RIBBON_LEN)
    private val leftWristRibbonY = FloatArray(WRIST_RIBBON_LEN)
    private val leftWristRibbonValid = BooleanArray(WRIST_RIBBON_LEN)
    private val rightWristRibbonX = FloatArray(WRIST_RIBBON_LEN)
    private val rightWristRibbonY = FloatArray(WRIST_RIBBON_LEN)
    private val rightWristRibbonValid = BooleanArray(WRIST_RIBBON_LEN)
    private var wristRibbonHead = 0
    private var wristRibbonCount = 0
    private var lastWristRibbonTsMs = Long.MIN_VALUE

    private var prevAirborneForWave = false
    private var landingWaveStartTsMs = Long.MIN_VALUE
    private var landingWaveX = 0f
    private var landingWaveY = 0f
    private var landingWaveUnit = 1f

    fun reset() {
        smoother.reset()
        refTorsoH = 0f
        pipCenterX = 0f
        pipCenterY = 0f
        pipSpanW = 0f
        pipSpanH = 0f
        hasPipFrame = false
        autoProportionEma = 1.15f
        hasAutoProportion = false
        autoResolvedFemale = false
        airborneGlow = 0f
        lastGlowTsMs = Long.MIN_VALUE
        headYaw = 0f
        hasPrevHead = false
        ponytailLagX = 0f
        ponytailLagY = 0f
        ponytailVelX = 0f
        ponytailVelY = 0f
        resetBroadcastKineticFxState()
    }

    private fun resetBroadcastKineticFxState() {
        wristRibbonHead = 0
        wristRibbonCount = 0
        lastWristRibbonTsMs = Long.MIN_VALUE
        for (i in 0 until WRIST_RIBBON_LEN) {
            leftWristRibbonValid[i] = false
            rightWristRibbonValid[i] = false
        }
        prevAirborneForWave = false
        landingWaveStartTsMs = Long.MIN_VALUE
        landingWaveX = 0f
        landingWaveY = 0f
        landingWaveUnit = 1f
    }

    private fun updateBroadcastKineticFxState(timestampMs: Long, isAirborne: Boolean, u: Float) {
        if (lastWristRibbonTsMs != Long.MIN_VALUE) {
            val dtMs = timestampMs - lastWristRibbonTsMs
            if (dtMs == 0L) {
                prevAirborneForWave = isAirborne
                return
            }
            if (dtMs < 0L || dtMs > 350L) {
                resetBroadcastKineticFxState()
            }
        }
        lastWristRibbonTsMs = timestampMs

        val lwIdx = BodyLandmark.LEFT_WRIST.ordinal
        val rwIdx = BodyLandmark.RIGHT_WRIST.ordinal
        val lwOk = valid[lwIdx] && px[lwIdx].isFinite() && py[lwIdx].isFinite()
        val rwOk = valid[rwIdx] && px[rwIdx].isFinite() && py[rwIdx].isFinite()

        leftWristRibbonX[wristRibbonHead] = if (lwOk) px[lwIdx] else 0f
        leftWristRibbonY[wristRibbonHead] = if (lwOk) py[lwIdx] else 0f
        leftWristRibbonValid[wristRibbonHead] = lwOk
        rightWristRibbonX[wristRibbonHead] = if (rwOk) px[rwIdx] else 0f
        rightWristRibbonY[wristRibbonHead] = if (rwOk) py[rwIdx] else 0f
        rightWristRibbonValid[wristRibbonHead] = rwOk
        wristRibbonHead = (wristRibbonHead + 1) % WRIST_RIBBON_LEN
        if (wristRibbonCount < WRIST_RIBBON_LEN) wristRibbonCount++

        if (prevAirborneForWave && !isAirborne) {
            val laIdx = BodyLandmark.LEFT_ANKLE.ordinal
            val raIdx = BodyLandmark.RIGHT_ANKLE.ordinal
            val laOk = valid[laIdx] && px[laIdx].isFinite() && py[laIdx].isFinite()
            val raOk = valid[raIdx] && px[raIdx].isFinite() && py[raIdx].isFinite()
            if (laOk || raOk) {
                landingWaveX = when {
                    laOk && raOk -> 0.5f * (px[laIdx] + px[raIdx])
                    laOk -> px[laIdx]
                    else -> px[raIdx]
                }
                landingWaveY = when {
                    laOk && raOk -> max(py[laIdx], py[raIdx]) + 4f * u
                    laOk -> py[laIdx] + 4f * u
                    else -> py[raIdx] + 4f * u
                }
                landingWaveUnit = u.coerceIn(0.35f, 4.5f)
                landingWaveStartTsMs = timestampMs
            }
        }
        prevAirborneForWave = isAirborne
    }

    private fun drawBroadcastLandingShockwave(
        canvas: Canvas,
        timestampMs: Long,
        leftAccent: Int,
        rightAccent: Int
    ) {
        if (landingWaveStartTsMs == Long.MIN_VALUE) return
        val elapsedMs = timestampMs - landingWaveStartTsMs
        val globalProgress = computeLandingShockwaveProgress(elapsedMs)
        if (globalProgress < 0f) return

        val ringColor = lerpArgb(leftAccent, rightAccent, 0.5f)
        val poolFade = (1f - globalProgress) * (1f - globalProgress)
        if (poolFade > 0.02f) {
            val poolRx = (18f + 16f * globalProgress) * landingWaveUnit
            val poolRy = poolRx * 0.30f
            scratchRect.set(landingWaveX - poolRx, landingWaveY - poolRy, landingWaveX + poolRx, landingWaveY + poolRy)
            fillPaint.color = withAlpha(ringColor, (34f * poolFade).toInt())
            canvas.drawOval(scratchRect, fillPaint)
        }

        // 4 staggered concentric water ripple rings with subtle sinusoidal liquid modulation (Zero-GC)
        val ringCount = 4
        val ringDelayMs = 75L
        val ringDurMs = 300f
        val segs = 28
        val stepRad = (2.0 * PI / segs).toFloat()
        for (rIdx in 0 until ringCount) {
            val localElapsed = elapsedMs - rIdx * ringDelayMs
            if (localElapsed < 0L || localElapsed > 300L) continue
            val t = (localElapsed.toFloat() / ringDurMs).coerceIn(0f, 1f)
            val inv = 1f - t
            val p = 1f - inv * inv * inv
            val fade = inv * inv * (1f - 0.14f * rIdx)
            if (fade <= 0.02f) continue

            val baseRx = (9f + 36f * p) * landingWaveUnit
            val baseRy = baseRx * 0.30f
            val phase = rIdx * 1.15f + t * 4.2f

            scratchPath.reset()
            for (sIdx in 0..segs) {
                val ang = sIdx * stepRad
                val mod = 1f + 0.032f * sin(6f * ang + phase)
                val x = landingWaveX + cos(ang) * baseRx * mod
                val y = landingWaveY + sin(ang) * baseRy * mod
                if (sIdx == 0) scratchPath.moveTo(x, y) else scratchPath.lineTo(x, y)
            }
            scratchPath.close()

            // Soft outer cyan water glow
            glowPaint.strokeWidth = ((3.4f - 0.5f * rIdx) * landingWaveUnit * (1f - 0.35f * p)).coerceAtLeast(1.1f)
            glowPaint.color = withAlpha(ringColor, (95f * fade).toInt())
            canvas.drawPath(scratchPath, glowPaint)

            // Crisp specular water crest
            accentStrokePaint.strokeWidth = ((1.7f - 0.25f * rIdx) * landingWaveUnit * (1f - 0.25f * p)).coerceAtLeast(0.85f)
            accentStrokePaint.color = withAlpha(lerpArgb(ringColor, ICE_WHITE, 0.70f), (175f * fade).toInt())
            canvas.drawPath(scratchPath, accentStrokePaint)
        }
    }

    private fun drawSingleWristRibbon(
        canvas: Canvas,
        xs: FloatArray,
        ys: FloatArray,
        valids: BooleanArray,
        accentColor: Int,
        u: Float
    ) {
        if (wristRibbonCount < 2) return
        val startIdx = (wristRibbonHead - wristRibbonCount + WRIST_RIBBON_LEN) % WRIST_RIBBON_LEN
        val minStepSq = (2.5f * u) * (2.5f * u)
        for (k in 0 until wristRibbonCount - 1) {
            val i0 = (startIdx + k) % WRIST_RIBBON_LEN
            val i1 = (startIdx + k + 1) % WRIST_RIBBON_LEN
            if (!valids[i0] || !valids[i1]) continue
            val dx = xs[i1] - xs[i0]
            val dy = ys[i1] - ys[i0]
            if (dx * dx + dy * dy < minStepSq) continue
            val frac = (k + 1).toFloat() / (wristRibbonCount - 1).toFloat()
            val alphaOuter = (95f * frac * frac).toInt().coerceIn(8, 105)
            val alphaCore = (195f * frac * frac).toInt().coerceIn(16, 205)
            glowPaint.strokeWidth = ((2.2f + 4.0f * frac) * u).coerceAtLeast(1.5f)
            glowPaint.color = withAlpha(accentColor, alphaOuter)
            canvas.drawLine(xs[i0], ys[i0], xs[i1], ys[i1], glowPaint)
            accentStrokePaint.strokeWidth = ((1.0f + 1.8f * frac) * u).coerceAtLeast(1.0f)
            accentStrokePaint.color = withAlpha(lerpArgb(accentColor, ICE_WHITE, 0.45f), alphaCore)
            canvas.drawLine(xs[i0], ys[i0], xs[i1], ys[i1], accentStrokePaint)
        }
    }

    private fun drawBroadcastWristRibbons(
        canvas: Canvas,
        leftAccent: Int,
        rightAccent: Int,
        u: Float
    ) {
        drawSingleWristRibbon(canvas, leftWristRibbonX, leftWristRibbonY, leftWristRibbonValid, leftAccent, u)
        drawSingleWristRibbon(canvas, rightWristRibbonX, rightWristRibbonY, rightWristRibbonValid, rightAccent, u)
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
        hologramOpacity: Float = SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY,
        signatureGender: SignatureGender = SignatureGender.AUTO,
        autoFrameToDest: Boolean = false
    ) {
        if (frame.imageWidth <= 0 || frame.imageHeight <= 0 || frame.landmarks.isEmpty()) {
            reset()
            return
        }
        val w = destRect.width()
        val h = destRect.height()
        if (w <= 1f || h <= 1f) return

        smoother.update(frame, minConfidence, isAirborne, isLiveFrontCamera = isLiveFrontCamera)
        renderCurrentSmootherState(
            canvas = canvas,
            imageWidth = frame.imageWidth,
            imageHeight = frame.imageHeight,
            timestampMs = frame.timestampMs,
            destRect = destRect,
            style = style,
            isAirborne = isAirborne,
            fitCenter = fitCenter,
            isAsymmetryOrTripAlert = isAsymmetryOrTripAlert,
            hologramOpacity = hologramOpacity,
            signatureGender = signatureGender,
            fadeAlpha = 1.0f,
            autoFrameToDest = autoFrameToDest
        )
    }

    /**
     * [UI-14] Zero-GC sub-frame 60 FPS interpolated skeleton draw with graceful hold/fade-out ([fadeAlpha]).
     */
    fun drawInterpolated(
        canvas: Canvas,
        frameA: PoseFrame,
        frameB: PoseFrame,
        timestampMs: Long,
        destRect: RectF,
        style: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
        isAirborne: Boolean = false,
        minConfidence: Float = 0.5f,
        fitCenter: Boolean = true,
        isLiveFrontCamera: Boolean = false,
        isAsymmetryOrTripAlert: Boolean = false,
        hologramOpacity: Float = SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY,
        signatureGender: SignatureGender = SignatureGender.AUTO,
        fadeAlpha: Float = 1.0f,
        autoFrameToDest: Boolean = false
    ) {
        if (!fadeAlpha.isFinite() || fadeAlpha <= 0.01f) return
        val validA = frameA.imageWidth > 0 && frameA.imageHeight > 0 && frameA.landmarks.isNotEmpty()
        val validB = frameB.imageWidth > 0 && frameB.imageHeight > 0 && frameB.landmarks.isNotEmpty()
        if (!validA && !validB) {
            reset()
            return
        }
        val refFrame = if (validA) frameA else frameB
        val w = destRect.width()
        val h = destRect.height()
        if (!w.isFinite() || !h.isFinite() || w <= 1f || h <= 1f) return

        smoother.updateInterpolated(
            frameA = frameA,
            frameB = frameB,
            timestampMs = timestampMs,
            minConfidence = minConfidence,
            isAirborne = isAirborne,
            isLiveFrontCamera = isLiveFrontCamera
        )
        renderCurrentSmootherState(
            canvas = canvas,
            imageWidth = refFrame.imageWidth,
            imageHeight = refFrame.imageHeight,
            timestampMs = timestampMs,
            destRect = destRect,
            style = style,
            isAirborne = isAirborne,
            fitCenter = fitCenter,
            isAsymmetryOrTripAlert = isAsymmetryOrTripAlert,
            hologramOpacity = hologramOpacity,
            signatureGender = signatureGender,
            fadeAlpha = fadeAlpha,
            autoFrameToDest = autoFrameToDest
        )
    }

    private fun renderCurrentSmootherState(
        canvas: Canvas,
        imageWidth: Int,
        imageHeight: Int,
        timestampMs: Long,
        destRect: RectF,
        style: SkeletonStyle,
        isAirborne: Boolean,
        fitCenter: Boolean,
        isAsymmetryOrTripAlert: Boolean,
        hologramOpacity: Float,
        signatureGender: SignatureGender,
        fadeAlpha: Float,
        autoFrameToDest: Boolean
    ) {
        val w = destRect.width()
        val h = destRect.height()
        if (!SkeletonCoordinateMapper.computeTransform(
                imageWidth = imageWidth,
                imageHeight = imageHeight,
                destLeft = destRect.left,
                destTop = destRect.top,
                destWidth = w,
                destHeight = h,
                fitCenter = fitCenter,
                outTransform = fitTransform
            )
        ) return

        var scaledWidth = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_WIDTH]
        var scaledHeight = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_HEIGHT]
        var offsetX = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_X]
        var offsetY = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_Y]

        if (autoFrameToDest && imageWidth > 0 && imageHeight > 0) {
            var minX = Float.POSITIVE_INFINITY
            var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            var maxY = Float.NEGATIVE_INFINITY
            var vCount = 0
            val imgWf = imageWidth.toFloat()
            val imgHf = imageHeight.toFloat()
            for (i in 0 until LANDMARK_COUNT) {
                if (smoother.valid[i]) {
                    val sx = smoother.normX[i] * imgWf
                    val sy = smoother.normY[i] * imgHf
                    if (sx.isFinite() && sy.isFinite()) {
                        if (sx < minX) minX = sx
                        if (sx > maxX) maxX = sx
                        if (sy < minY) minY = sy
                        if (sy > maxY) maxY = sy
                        vCount++
                    }
                }
            }
            if (vCount >= 4 && maxY > minY) {
                val rawH = (maxY - minY).coerceAtLeast(imgHf * 0.16f)
                val rawW = (maxX - minX).coerceAtLeast(rawH * 0.42f)
                val padTop = rawH * 0.18f
                val padBot = rawH * 0.08f
                val padSide = rawW * 0.22f
                val targetSpanW = (rawW + padSide * 2f).coerceAtLeast(16f)
                val targetSpanH = (rawH + padTop + padBot).coerceAtLeast(16f)
                val targetCx = (minX + maxX) * 0.5f
                val targetCy = ((minY - padTop) + (maxY + padBot)) * 0.5f
                if (!hasPipFrame || !pipSpanH.isFinite() || pipSpanH <= 1f) {
                    pipCenterX = targetCx
                    pipCenterY = targetCy
                    pipSpanW = targetSpanW
                    pipSpanH = targetSpanH
                    hasPipFrame = true
                } else {
                    val fAlpha = 0.14f
                    pipCenterX += (targetCx - pipCenterX) * fAlpha
                    pipCenterY += (targetCy - pipCenterY) * fAlpha
                    pipSpanW += (targetSpanW - pipSpanW) * fAlpha
                    pipSpanH += (targetSpanH - pipSpanH) * fAlpha
                }
                val boxScale = min(w / pipSpanW.coerceAtLeast(1f), h / pipSpanH.coerceAtLeast(1f))
                scaledWidth = imgWf * boxScale
                scaledHeight = imgHf * boxScale
                offsetX = destRect.centerX() - pipCenterX * boxScale
                offsetY = destRect.centerY() - pipCenterY * boxScale
            }
        }

        for (i in 0 until LANDMARK_COUNT) {
            valid[i] = smoother.valid[i]
            if (valid[i]) {
                px[i] = smoother.normX[i] * scaledWidth + offsetX
                py[i] = smoother.normY[i] * scaledHeight + offsetY
                pz[i] = smoother.normZ[i]
            } else {
                pz[i] = 0f
            }
        }

        // Update smooth exponential airborne glow envelope (anti-strobe)
        val dtSec = updateAirborneGlowEnvelope(timestampMs, isAirborne)

        val u = (min(w, h) / 360f).coerceIn(0.30f, 4.5f)
        val torsoH = computeTorsoHeight(u)

        // Apply online anatomical rig length clamp to eliminate stretched arms or giant shoes
        applyAnatomicalRigClamp(torsoH)

        // Update Zero-GC Broadcast Kinetic FX (Wrist Motion Ribbons + Landing Shockwave)
        updateBroadcastKineticFxState(timestampMs, isAirborne, u)

        val safeFadeAlpha = if (fadeAlpha.isFinite()) fadeAlpha.coerceIn(0f, 1f) else 0f
        val safeHologramOpacity = if (hologramOpacity.isFinite()) hologramOpacity.coerceIn(0f, 1f) else 0f

        // [UI-07 / UI-14] Pro 14-Point Biomechanical Wireframe ("Standard")
        if (style == SkeletonStyle.PRO_WIREFRAME) {
            val wireAlpha = (safeFadeAlpha * 255f).toInt()
            if (wireAlpha <= 1) return
            val saveCount = if (wireAlpha < 255) canvas.saveLayerAlpha(destRect, wireAlpha) else -1
            try {
                val wireLeft = if (isAsymmetryOrTripAlert) SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR else SkeletonCoordinateMapper.LEFT_LIMB_COLOR
                val wireRight = if (isAsymmetryOrTripAlert) SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR else SkeletonCoordinateMapper.RIGHT_LIMB_COLOR
                drawBroadcastLandingShockwave(canvas, timestampMs, wireLeft, wireRight)
                drawBroadcastWristRibbons(canvas, wireLeft, wireRight, u)
                drawCoreChain2DSkeleton(
                    canvas = canvas,
                    scaledWidth = scaledWidth,
                    scaledHeight = scaledHeight,
                    offsetX = offsetX,
                    offsetY = offsetY,
                    u = u,
                    isAsymmetryOrTripAlert = isAsymmetryOrTripAlert
                )
            } finally {
                if (saveCount >= 0) canvas.restoreToCount(saveCount)
            }
            return
        }

        // [UI-14] Signature Jumpvex (Male: Midnight Pulse | Female: Midnight Aurora | Auto)
        val effectiveAlpha = (safeHologramOpacity * safeFadeAlpha * 255f).toInt()
        if (effectiveAlpha <= 1) return
        val layerSaveCount = if (effectiveAlpha < 255) {
            canvas.saveLayerAlpha(destRect, effectiveAlpha)
        } else {
            -1
        }
        try {
            val isFemale = resolveIsFemale(signatureGender)
            val pal = if (isFemale) FEMALE_PALETTE else MALE_PALETTE
            val bodyUnit = (torsoH / 100f).coerceIn(0.45f * u, 2.8f * u)

            val leftAccent = if (isAsymmetryOrTripAlert) {
                SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
            } else {
                lerpArgb(pal.leftAccent, pal.airborneBoost, airborneGlow * 0.35f)
            }
            val rightAccent = if (isAsymmetryOrTripAlert) {
                SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
            } else {
                lerpArgb(pal.rightAccent, pal.airborneBoost, airborneGlow * 0.35f)
            }

            // 0. Broadcast deterministic landing shockwave + glowing wrist motion ribbons
            drawBroadcastLandingShockwave(canvas, timestampMs, leftAccent, rightAccent)
            drawBroadcastWristRibbons(canvas, leftAccent, rightAccent, u)

            // 1. Dual-tone kinetic airborne trails behind limbs
            drawDualToneAirborneTrails(
                canvas = canvas,
                scaledW = scaledWidth,
                scaledH = scaledHeight,
                offsetX = offsetX,
                offsetY = offsetY,
                leftAccent = leftAccent,
                rightAccent = rightAccent,
                u = u
            )

            // 2. True 3D Per-Limb Z-Sorting (11 independent segments sorted farthest -> closest)
            computeSegmentDepths()
            sortSegmentsByDepthDescending(segDepths, segOrder, SEGMENT_COUNT)

            for (i in 0 until SEGMENT_COUNT) {
                when (segOrder[i]) {
                    SEG_TORSO -> drawSignatureTorso(
                        canvas = canvas,
                        pal = pal,
                        leftAccent = leftAccent,
                        rightAccent = rightAccent,
                        isFemale = isFemale,
                        u = u,
                        torsoH = torsoH
                    )
                    SEG_L_UPPER_ARM -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.LEFT_SHOULDER.ordinal, BodyLandmark.LEFT_ELBOW.ordinal,
                        r1 = 7.2f * bodyUnit * pal.limbScale, r2 = 5.6f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = leftAccent, u = u, drawEndJoint = true
                    )
                    SEG_L_FOREARM -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.LEFT_ELBOW.ordinal, BodyLandmark.LEFT_WRIST.ordinal,
                        r1 = 5.6f * bodyUnit * pal.limbScale, r2 = 4.2f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = leftAccent, u = u, drawEndJoint = true
                    )
                    SEG_R_UPPER_ARM -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.RIGHT_SHOULDER.ordinal, BodyLandmark.RIGHT_ELBOW.ordinal,
                        r1 = 7.2f * bodyUnit * pal.limbScale, r2 = 5.6f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = rightAccent, u = u, drawEndJoint = true
                    )
                    SEG_R_FOREARM -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.RIGHT_ELBOW.ordinal, BodyLandmark.RIGHT_WRIST.ordinal,
                        r1 = 5.6f * bodyUnit * pal.limbScale, r2 = 4.2f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = rightAccent, u = u, drawEndJoint = true
                    )
                    SEG_L_THIGH -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.LEFT_HIP.ordinal, BodyLandmark.LEFT_KNEE.ordinal,
                        r1 = 9.4f * bodyUnit * pal.limbScale, r2 = 6.8f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = leftAccent, u = u, drawEndJoint = true
                    )
                    SEG_L_SHIN -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.LEFT_KNEE.ordinal, BodyLandmark.LEFT_ANKLE.ordinal,
                        r1 = 6.8f * bodyUnit * pal.limbScale, r2 = 4.8f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = leftAccent, u = u, drawEndJoint = true
                    )
                    SEG_L_FOOT -> drawSignatureFoot(
                        canvas, isLeft = true, pal = pal, rim = leftAccent, u = u, bodyUnit = bodyUnit
                    )
                    SEG_R_THIGH -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.RIGHT_HIP.ordinal, BodyLandmark.RIGHT_KNEE.ordinal,
                        r1 = 9.4f * bodyUnit * pal.limbScale, r2 = 6.8f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = rightAccent, u = u, drawEndJoint = true
                    )
                    SEG_R_SHIN -> drawSignatureLimbSegment(
                        canvas, BodyLandmark.RIGHT_KNEE.ordinal, BodyLandmark.RIGHT_ANKLE.ordinal,
                        r1 = 6.8f * bodyUnit * pal.limbScale, r2 = 4.8f * bodyUnit * pal.limbScale,
                        fill = pal.bodyFill, rim = rightAccent, u = u, drawEndJoint = true
                    )
                    SEG_R_FOOT -> drawSignatureFoot(
                        canvas, isLeft = false, pal = pal, rim = rightAccent, u = u, bodyUnit = bodyUnit
                    )
                }
            }

            // 3. 2.5D Open-Chin Cyber-Visor Head (+ Spring-Physics Twin Ponytail Ribbons for Female)
            drawSignatureHead(
                canvas = canvas,
                pal = pal,
                leftAccent = leftAccent,
                rightAccent = rightAccent,
                isFemale = isFemale,
                u = u,
                torsoH = torsoH,
                dtSec = dtSec
            )
        } finally {
            if (layerSaveCount >= 0) {
                canvas.restoreToCount(layerSaveCount)
            }
        }
    }

    private fun updateAirborneGlowEnvelope(timestampMs: Long, isAirborne: Boolean): Float {
        if (lastGlowTsMs != Long.MIN_VALUE) {
            if (timestampMs == lastGlowTsMs) {
                return 0f
            }
            if (timestampMs < lastGlowTsMs) {
                airborneGlow = if (isAirborne) 1f else 0f
                hasPrevHead = false
                ponytailLagX = 0f
                ponytailLagY = 0f
                ponytailVelX = 0f
                ponytailVelY = 0f
                lastGlowTsMs = timestampMs
                return 0f
            }
        }
        val dtSec = if (lastGlowTsMs == Long.MIN_VALUE) {
            1f / 30f
        } else {
            ((timestampMs - lastGlowTsMs).toFloat() / 1000f).coerceIn(0.008f, 0.25f)
        }
        lastGlowTsMs = timestampMs
        val target = if (isAirborne) 1f else 0f
        val tau = if (isAirborne) 0.075f else 0.175f
        val k = (1.0 - exp((-dtSec / tau).toDouble())).toFloat().coerceIn(0.05f, 1.0f)
        airborneGlow = (airborneGlow + k * (target - airborneGlow)).coerceIn(0f, 1f)
        if (airborneGlow < 1e-4f) airborneGlow = 0f
        return dtSec
    }

    private fun resolveIsFemale(gender: SignatureGender): Boolean = when (gender) {
        SignatureGender.MALE -> false
        SignatureGender.FEMALE -> true
        SignatureGender.AUTO -> {
            val ls = BodyLandmark.LEFT_SHOULDER.ordinal
            val rs = BodyLandmark.RIGHT_SHOULDER.ordinal
            val lh = BodyLandmark.LEFT_HIP.ordinal
            val rh = BodyLandmark.RIGHT_HIP.ordinal
            if (valid[ls] && valid[rs] && valid[lh] && valid[rh]) {
                val shW = hypot((px[ls] - px[rs]).toDouble(), (py[ls] - py[rs]).toDouble()).toFloat()
                val hpW = hypot((px[lh] - px[rh]).toDouble(), (py[lh] - py[rh]).toDouble()).toFloat()
                if (hpW > 8f && shW > 8f) {
                    val ratio = (shW / hpW).coerceIn(0.75f, 1.65f)
                    autoProportionEma = if (!hasAutoProportion) ratio else autoProportionEma * 0.92f + ratio * 0.08f
                    hasAutoProportion = true
                    if (autoResolvedFemale && autoProportionEma >= 1.16f) {
                        autoResolvedFemale = false
                    } else if (!autoResolvedFemale && autoProportionEma <= 1.06f) {
                        autoResolvedFemale = true
                    }
                }
            }
            autoResolvedFemale
        }
    }

    private fun applyAnatomicalRigClamp(torsoH: Float) {
        if (!torsoH.isFinite() || torsoH <= 1f) return
        // Maintain upright peak torso reference so forward-leaning speed sprints never shrink leg/arm bounds
        refTorsoH = if (refTorsoH <= 1f || !refTorsoH.isFinite()) {
            torsoH
        } else {
            max(refTorsoH * 0.998f, torsoH)
        }
        val baseH = max(torsoH, refTorsoH)
        clampBonePair(
            BodyLandmark.LEFT_SHOULDER.ordinal, BodyLandmark.LEFT_ELBOW.ordinal,
            BodyLandmark.RIGHT_SHOULDER.ordinal, BodyLandmark.RIGHT_ELBOW.ordinal,
            baseH * 1.05f
        )
        clampBonePair(
            BodyLandmark.LEFT_ELBOW.ordinal, BodyLandmark.LEFT_WRIST.ordinal,
            BodyLandmark.RIGHT_ELBOW.ordinal, BodyLandmark.RIGHT_WRIST.ordinal,
            baseH * 1.00f
        )
        clampBonePair(
            BodyLandmark.LEFT_HIP.ordinal, BodyLandmark.LEFT_KNEE.ordinal,
            BodyLandmark.RIGHT_HIP.ordinal, BodyLandmark.RIGHT_KNEE.ordinal,
            baseH * 1.45f
        )
        clampBonePair(
            BodyLandmark.LEFT_KNEE.ordinal, BodyLandmark.LEFT_ANKLE.ordinal,
            BodyLandmark.RIGHT_KNEE.ordinal, BodyLandmark.RIGHT_ANKLE.ordinal,
            baseH * 1.40f
        )
        clampBonePair(
            BodyLandmark.LEFT_ANKLE.ordinal, BodyLandmark.LEFT_FOOT_INDEX.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal, BodyLandmark.RIGHT_FOOT_INDEX.ordinal,
            baseH * 0.65f
        )
        clampBonePair(
            BodyLandmark.LEFT_ANKLE.ordinal, BodyLandmark.LEFT_BIG_TOE.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal, BodyLandmark.RIGHT_BIG_TOE.ordinal,
            baseH * 0.65f
        )
        clampBonePair(
            BodyLandmark.LEFT_ANKLE.ordinal, BodyLandmark.LEFT_SMALL_TOE.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal, BodyLandmark.RIGHT_SMALL_TOE.ordinal,
            baseH * 0.65f
        )
        clampBonePair(
            BodyLandmark.LEFT_ANKLE.ordinal, BodyLandmark.LEFT_HEEL.ordinal,
            BodyLandmark.RIGHT_ANKLE.ordinal, BodyLandmark.RIGHT_HEEL.ordinal,
            baseH * 0.45f
        )
    }

    private fun clampBonePair(
        pL: Int, cL: Int,
        pR: Int, cR: Int,
        maxLen: Float
    ) {
        clampSingleBone(pL, cL, maxLen)
        clampSingleBone(pR, cR, maxLen)
    }

    private fun clampSingleBone(parentIdx: Int, childIdx: Int, maxLen: Float) {
        if (!valid[parentIdx] || !valid[childIdx] || maxLen <= 1f) return
        val dx = px[childIdx] - px[parentIdx]
        val dy = py[childIdx] - py[parentIdx]
        val len = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (len > maxLen && len > 1e-3f) {
            val scale = maxLen / len
            px[childIdx] = px[parentIdx] + dx * scale
            py[childIdx] = py[parentIdx] + dy * scale
        }
    }

    private fun computeSegmentDepths() {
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

        val torsoZ = (pz[ls] + pz[rs] + pz[lh] + pz[rh]) * 0.25f
        val lUpperZ = (pz[ls] + pz[le]) * 0.5f
        val lForeZ = (pz[le] + pz[lw]) * 0.5f
        val rUpperZ = (pz[rs] + pz[re]) * 0.5f
        val rForeZ = (pz[re] + pz[rw]) * 0.5f
        // Positive Z points away from camera: only apply slight front bias when arm is in front of torso;
        // push behind-body arms (e.g., EB swing) cleanly behind the torso layer.
        segDepths[SEG_TORSO] = torsoZ
        segDepths[SEG_L_UPPER_ARM] = if (lUpperZ > torsoZ + 0.015f) lUpperZ + 0.020f else lUpperZ - 0.004f
        segDepths[SEG_L_FOREARM] = if (lForeZ > torsoZ + 0.015f) lForeZ + 0.024f else lForeZ - 0.008f
        segDepths[SEG_R_UPPER_ARM] = if (rUpperZ > torsoZ + 0.015f) rUpperZ + 0.020f else rUpperZ - 0.005f
        segDepths[SEG_R_FOREARM] = if (rForeZ > torsoZ + 0.015f) rForeZ + 0.024f else rForeZ - 0.009f
        segDepths[SEG_L_THIGH] = (pz[lh] + pz[lk]) * 0.5f + 0.002f
        segDepths[SEG_L_SHIN] = (pz[lk] + pz[la]) * 0.5f + 0.001f
        segDepths[SEG_L_FOOT] = (pz[la] + pz[lf]) * 0.5f
        segDepths[SEG_R_THIGH] = (pz[rh] + pz[rk]) * 0.5f + 0.001f
        segDepths[SEG_R_SHIN] = (pz[rk] + pz[ra]) * 0.5f
        segDepths[SEG_R_FOOT] = (pz[ra] + pz[rf]) * 0.5f - 0.001f
    }

    /**
     * [UI-07 / UI-14] Zero-GC Full 26-Keypoint Halpe26 Biomechanical Wireframe ("Standard").
     * Left Ice Mint (#2EE59D) vs Right Sky Cyan (#38BDF8), midline spine/head (Head, Neck,
     * HipCenter, Nose/Eyes/Ears), full Halpe26 foot triangles (BigToe/SmallToe/Heel),
     * hollow joint rings, and red alert glow (#FF3B5C) on asymmetry or trip.
     */
    private fun drawCoreChain2DSkeleton(
        canvas: Canvas,
        scaledWidth: Float,
        scaledHeight: Float,
        offsetX: Float,
        offsetY: Float,
        u: Float,
        isAsymmetryOrTripAlert: Boolean
    ) {
        val leftColor = if (isAsymmetryOrTripAlert) {
            SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
        } else {
            lerpArgb(SkeletonCoordinateMapper.LEFT_LIMB_COLOR, ICE_WHITE, airborneGlow * 0.25f)
        }
        val rightColor = if (isAsymmetryOrTripAlert) {
            SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
        } else {
            lerpArgb(SkeletonCoordinateMapper.RIGHT_LIMB_COLOR, ICE_WHITE, airborneGlow * 0.25f)
        }
        val torsoColor = if (isAsymmetryOrTripAlert) {
            SkeletonCoordinateMapper.ALERT_ASYMMETRY_TRIP_COLOR
        } else {
            lerpArgb(0xFFE2E8F0.toInt(), CHROMA_SAFE_MINT, airborneGlow * 0.75f)
        }

        drawDualToneAirborneTrails(canvas, scaledWidth, scaledHeight, offsetX, offsetY, leftColor, rightColor, u)

        val boneWidth = (3.4f * u).coerceIn(2.0f, 9.0f)
        val detailBoneWidth = boneWidth * 0.78f
        val alertGlowWidth = boneWidth * 2.1f

        val nose = BodyLandmark.NOSE.ordinal
        val lEye = BodyLandmark.LEFT_EYE.ordinal
        val rEye = BodyLandmark.RIGHT_EYE.ordinal
        val lEar = BodyLandmark.LEFT_EAR.ordinal
        val rEar = BodyLandmark.RIGHT_EAR.ordinal
        val head = BodyLandmark.HEAD.ordinal
        val neck = BodyLandmark.NECK.ordinal
        val hipCenter = BodyLandmark.HIP_CENTER.ordinal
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
        val lhl = BodyLandmark.LEFT_HEEL.ordinal
        val rhl = BodyLandmark.RIGHT_HEEL.ordinal
        val lf = BodyLandmark.LEFT_FOOT_INDEX.ordinal
        val rf = BodyLandmark.RIGHT_FOOT_INDEX.ordinal
        val lbt = BodyLandmark.LEFT_BIG_TOE.ordinal
        val rbt = BodyLandmark.RIGHT_BIG_TOE.ordinal
        val lst = BodyLandmark.LEFT_SMALL_TOE.ordinal
        val rst = BodyLandmark.RIGHT_SMALL_TOE.ordinal

        // Halpe26 head, face & spine centerline
        drawCoreBone(canvas, head, neck, torsoColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, head, nose, torsoColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, nose, lEye, leftColor, detailBoneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, nose, rEye, rightColor, detailBoneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, lEye, lEar, leftColor, detailBoneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, rEye, rEar, rightColor, detailBoneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, neck, ls, leftColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, neck, rs, rightColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, neck, hipCenter, torsoColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, hipCenter, lh, leftColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, hipCenter, rh, rightColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)

        // Core torso frame
        drawCoreBone(canvas, ls, rs, torsoColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, lh, rh, torsoColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, ls, lh, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, rs, rh, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)

        // Left kinetic chain + full Halpe26 foot geometry (BigToe / SmallToe / Heel)
        drawCoreBone(canvas, ls, le, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, le, lw, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, lh, lk, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, lk, la, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, la, lhl, leftColor, boneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        if (valid[lbt] || valid[lst]) {
            drawCoreBone(canvas, la, lbt, leftColor, boneWidth * 0.90f, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, la, lst, leftColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, lhl, lbt, leftColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, lhl, lst, leftColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, lbt, lst, leftColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        } else {
            drawCoreBone(canvas, la, lf, leftColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, lhl, lf, leftColor, boneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        }

        // Right kinetic chain + full Halpe26 foot geometry (BigToe / SmallToe / Heel)
        drawCoreBone(canvas, rs, re, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, re, rw, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, rh, rk, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, rk, ra, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        drawCoreBone(canvas, ra, rhl, rightColor, boneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        if (valid[rbt] || valid[rst]) {
            drawCoreBone(canvas, ra, rbt, rightColor, boneWidth * 0.90f, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, ra, rst, rightColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, rhl, rbt, rightColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, rhl, rst, rightColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, rbt, rst, rightColor, detailBoneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
        } else {
            drawCoreBone(canvas, ra, rf, rightColor, boneWidth, isAsymmetryOrTripAlert, alertGlowWidth)
            drawCoreBone(canvas, rhl, rf, rightColor, boneWidth * 0.85f, isAsymmetryOrTripAlert, alertGlowWidth)
        }

        // Hollow joint rings (core limbs + full 26-kpt Halpe26 detail joints, Zero-GC)
        val jointRadius = (4.2f * u).coerceIn(2.6f, 10.5f)
        val detailRadius = (jointRadius * 0.72f).coerceAtLeast(2.0f)
        accentStrokePaint.strokeWidth = (1.9f * u).coerceAtLeast(1.2f)
        for (i in 0 until SkeletonCoordinateMapper.CORE_CHAIN_INDICES.size) {
            val idx = SkeletonCoordinateMapper.CORE_CHAIN_INDICES[i]
            if (!valid[idx]) continue
            // Avoid double-drawing synthetic FOOT_INDEX dot when explicit Halpe26 toes are present
            if (idx == lf && (valid[lbt] || valid[lst])) continue
            if (idx == rf && (valid[rbt] || valid[rst])) continue
            val isLeftJoint = (i % 2 == 0)
            val nodeColor = if (isLeftJoint) leftColor else rightColor
            fillPaint.color = HOLLOW_RING_CORE
            accentStrokePaint.color = nodeColor
            canvas.drawCircle(px[idx], py[idx], jointRadius, fillPaint)
            canvas.drawCircle(px[idx], py[idx], jointRadius, accentStrokePaint)
        }
        accentStrokePaint.strokeWidth = (1.5f * u).coerceAtLeast(1.0f)
        for (i in 0 until SkeletonCoordinateMapper.HALPE26_LEFT_DETAIL_INDICES.size) {
            val idx = SkeletonCoordinateMapper.HALPE26_LEFT_DETAIL_INDICES[i]
            if (!valid[idx]) continue
            fillPaint.color = HOLLOW_RING_CORE
            accentStrokePaint.color = leftColor
            canvas.drawCircle(px[idx], py[idx], detailRadius, fillPaint)
            canvas.drawCircle(px[idx], py[idx], detailRadius, accentStrokePaint)
        }
        for (i in 0 until SkeletonCoordinateMapper.HALPE26_RIGHT_DETAIL_INDICES.size) {
            val idx = SkeletonCoordinateMapper.HALPE26_RIGHT_DETAIL_INDICES[i]
            if (!valid[idx]) continue
            fillPaint.color = HOLLOW_RING_CORE
            accentStrokePaint.color = rightColor
            canvas.drawCircle(px[idx], py[idx], detailRadius, fillPaint)
            canvas.drawCircle(px[idx], py[idx], detailRadius, accentStrokePaint)
        }
        for (i in 0 until SkeletonCoordinateMapper.HALPE26_CENTER_INDICES.size) {
            val idx = SkeletonCoordinateMapper.HALPE26_CENTER_INDICES[i]
            if (!valid[idx]) continue
            fillPaint.color = HOLLOW_RING_CORE
            accentStrokePaint.color = torsoColor
            canvas.drawCircle(px[idx], py[idx], detailRadius, fillPaint)
            canvas.drawCircle(px[idx], py[idx], detailRadius, accentStrokePaint)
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

    private fun drawDualToneAirborneTrails(
        canvas: Canvas,
        scaledW: Float,
        scaledH: Float,
        offsetX: Float,
        offsetY: Float,
        leftAccent: Int,
        rightAccent: Int,
        u: Float
    ) {
        val count = smoother.trailCount
        if (count < 2) return
        val cap = PoseRenderSmoother.TRAIL_CAPACITY
        val start = (smoother.trailHead - count + cap) % cap

        for (j in 0 until PoseRenderSmoother.TRAIL_JOINT_COUNT) {
            // j = 0 (L_ANKLE), 1 (R_ANKLE), 2 (L_WRIST), 3 (R_WRIST)
            val accent = if (j % 2 == 0) leftAccent else rightAccent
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
                    glowPaint.color = withAlpha(accent, (frac * (95f + 45f * airborneGlow)).toInt())
                    glowPaint.strokeWidth = (1.8f + frac * 3.2f) * u
                    canvas.drawLine(prevX, prevY, cx, cy, glowPaint)
                }
                prevX = cx
                prevY = cy
                hasPrev = true
            }
        }
    }

    private fun drawSignatureLimbSegment(
        canvas: Canvas,
        idx1: Int,
        idx2: Int,
        r1: Float,
        r2: Float,
        fill: Int,
        rim: Int,
        u: Float,
        drawEndJoint: Boolean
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

        // Soft kinetic outer glow amplified smoothly during airborne apex
        if (airborneGlow > 0.05f) {
            glowPaint.color = withAlpha(rim, (32f + 44f * airborneGlow).toInt())
            glowPaint.strokeWidth = (r1 + r2) * 1.35f
            canvas.drawLine(x1, y1, x2, y2, glowPaint)
        }

        // Crisp kinetic rim silhouette behind Obsidian core
        val rimPad = (1.7f * u).coerceAtLeast(1.2f)
        val or1 = r1 + rimPad
        val or2 = r2 + rimPad
        scratchPath.reset()
        scratchPath.moveTo(x1 + nx * or1, y1 + ny * or1)
        scratchPath.lineTo(x2 + nx * or2, y2 + ny * or2)
        scratchPath.lineTo(x2 - nx * or2, y2 - ny * or2)
        scratchPath.lineTo(x1 - nx * or1, y1 - ny * or1)
        scratchPath.close()
        fillPaint.color = withAlpha(rim, 225)
        canvas.drawPath(scratchPath, fillPaint)
        canvas.drawCircle(x1, y1, or1, fillPaint)
        canvas.drawCircle(x2, y2, or2, fillPaint)

        // Matte Obsidian inner capsule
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

        // Sleek centerline kinetic stripe along limb
        accentStrokePaint.color = withAlpha(rim, 170)
        accentStrokePaint.strokeWidth = (1.4f * u).coerceAtLeast(1.0f)
        canvas.drawLine(x1, y1, x2, y2, accentStrokePaint)

        if (drawEndJoint) {
            val jr = (r2 * 0.56f).coerceIn(2.2f, 7.5f * u)
            fillPaint.color = HOLLOW_RING_CORE
            accentStrokePaint.color = rim
            accentStrokePaint.strokeWidth = (1.6f * u).coerceAtLeast(1.1f)
            canvas.drawCircle(x2, y2, jr, fillPaint)
            canvas.drawCircle(x2, y2, jr, accentStrokePaint)
        }
    }

    private fun drawSignatureTorso(
        canvas: Canvas,
        pal: SignaturePalette,
        leftAccent: Int,
        rightAccent: Int,
        isFemale: Boolean,
        u: Float,
        torsoH: Float
    ) {
        val ls = BodyLandmark.LEFT_SHOULDER.ordinal
        val rs = BodyLandmark.RIGHT_SHOULDER.ordinal
        val lh = BodyLandmark.LEFT_HIP.ordinal
        val rh = BodyLandmark.RIGHT_HIP.ordinal
        if (!valid[ls] || !valid[rs] || !valid[lh] || !valid[rh]) return

        val shMidX = (px[ls] + px[rs]) * 0.5f
        val shMidY = (py[ls] + py[rs]) * 0.5f
        val hpMidX = (px[lh] + px[rh]) * 0.5f
        val hpMidY = (py[lh] + py[rh]) * 0.5f

        val shDirX = px[ls] - px[rs]
        val hpDirX = px[lh] - px[rh]
        val torsoSign = if (shDirX + hpDirX >= 0f) 1f else -1f

        val shHalfW = if (isFemale) {
            max(abs(shDirX) * 0.5f * 1.10f, torsoH * 0.20f)
        } else {
            max(abs(shDirX) * 0.5f * 1.26f, torsoH * 0.24f)
        }
        val hpHalfW = if (isFemale) {
            max(abs(hpDirX) * 0.5f * 1.24f, torsoH * 0.21f)
        } else {
            max(abs(hpDirX) * 0.5f * 1.12f, torsoH * 0.175f)
        }

        val lsX = shMidX + torsoSign * shHalfW
        val rsX = shMidX - torsoSign * shHalfW
        val lsY = py[ls] - torsoH * 0.04f
        val rsY = py[rs] - torsoH * 0.04f

        val lhX = hpMidX + torsoSign * hpHalfW
        val rhX = hpMidX - torsoSign * hpHalfW
        val lhY = py[lh] + torsoH * 0.06f
        val rhY = py[rh] + torsoH * 0.06f

        // Sleek Obsidian collar/neck stub
        val neckHalfW = torsoH * (if (isFemale) 0.095f else 0.115f)
        val neckTopY = shMidY - torsoH * 0.16f
        scratchRect.set(shMidX - neckHalfW, neckTopY, shMidX + neckHalfW, shMidY + torsoH * 0.05f)
        fillPaint.color = pal.bodyShade
        canvas.drawRoundRect(scratchRect, neckHalfW * 0.45f, neckHalfW * 0.45f, fillPaint)

        scratchPath.reset()
        scratchPath.moveTo(lsX, lsY)
        scratchPath.lineTo(rsX, rsY)
        if (isFemale) {
            // Sculpted athletic hourglass waist via cubic Bezier curves
            val waistMidX = shMidX + (hpMidX - shMidX) * 0.62f
            val waistMidY = shMidY + (hpMidY - shMidY) * 0.62f
            val waistHalfW = min(shHalfW, hpHalfW) * 0.70f
            val waistRX = waistMidX - torsoSign * waistHalfW
            val waistLX = waistMidX + torsoSign * waistHalfW
            scratchPath.cubicTo(
                rsX, shMidY + torsoH * 0.28f,
                waistRX, waistMidY - torsoH * 0.05f,
                waistRX, waistMidY
            )
            scratchPath.cubicTo(
                waistRX, waistMidY + torsoH * 0.12f,
                rhX, hpMidY - torsoH * 0.10f,
                rhX, rhY
            )
            scratchPath.lineTo(lhX, lhY)
            scratchPath.cubicTo(
                lhX, hpMidY - torsoH * 0.10f,
                waistLX, waistMidY + torsoH * 0.12f,
                waistLX, waistMidY
            )
            scratchPath.cubicTo(
                waistLX, waistMidY - torsoH * 0.05f,
                lsX, shMidY + torsoH * 0.28f,
                lsX, lsY
            )
        } else {
            // Athletic V-taper male torso
            scratchPath.lineTo(rhX, rhY)
            scratchPath.lineTo(lhX, lhY)
        }
        scratchPath.close()

        fillPaint.color = pal.torsoFill
        canvas.drawPath(scratchPath, fillPaint)

        val blendedRim = lerpArgb(leftAccent, rightAccent, 0.5f)
        accentStrokePaint.color = blendedRim
        accentStrokePaint.strokeWidth = (2.2f * u).coerceAtLeast(1.4f)
        canvas.drawPath(scratchPath, accentStrokePaint)

        // Signature chest V-chevron kinetic energy mark
        val cx = (shMidX + hpMidX) * 0.5f
        val cy = shMidY + (hpMidY - shMidY) * 0.36f
        val chevW = shHalfW * 0.44f
        val chevH = torsoH * 0.10f
        accentStrokePaint.strokeWidth = (2.4f * u).coerceAtLeast(1.5f)
        accentStrokePaint.color = leftAccent
        canvas.drawLine(cx - torsoSign * chevW, cy - chevH * 0.45f, cx, cy + chevH * 0.55f, accentStrokePaint)
        accentStrokePaint.color = rightAccent
        canvas.drawLine(cx + torsoSign * chevW, cy - chevH * 0.45f, cx, cy + chevH * 0.55f, accentStrokePaint)
    }

    private fun drawSignatureFoot(
        canvas: Canvas,
        isLeft: Boolean,
        pal: SignaturePalette,
        rim: Int,
        u: Float,
        bodyUnit: Float
    ) {
        val ankle = if (isLeft) BodyLandmark.LEFT_ANKLE.ordinal else BodyLandmark.RIGHT_ANKLE.ordinal
        val toe = if (isLeft) BodyLandmark.LEFT_FOOT_INDEX.ordinal else BodyLandmark.RIGHT_FOOT_INDEX.ordinal
        val rAnkle = 7.4f * bodyUnit * pal.limbScale
        val rToe = 5.8f * bodyUnit * pal.limbScale
        drawSignatureLimbSegment(
            canvas = canvas,
            idx1 = ankle,
            idx2 = toe,
            r1 = rAnkle,
            r2 = rToe,
            fill = pal.shoeFill,
            rim = rim,
            u = u,
            drawEndJoint = false
        )
    }

    private fun drawSignatureHead(
        canvas: Canvas,
        pal: SignaturePalette,
        leftAccent: Int,
        rightAccent: Int,
        isFemale: Boolean,
        u: Float,
        torsoH: Float,
        dtSec: Float
    ) {
        if (!computeHeadMetrics(u, torsoH)) return
        val hx = headCx
        val hy = headCy
        val hr = headR

        // Update spring-damper ponytail physics for Female ("Midnight Aurora")
        if (isFemale) {
            if (!hasPrevHead) {
                prevHeadCx = hx
                prevHeadCy = hy
                hasPrevHead = true
            }
            if (dtSec > 0f) {
                val headDx = hx - prevHeadCx
                val headDy = hy - prevHeadCy
                prevHeadCx = hx
                prevHeadCy = hy
                // Spring pulls lag back to 0 while inheriting negative head motion for natural bounce
                val stiffness = 62f
                val damping = 9.5f
                ponytailLagX -= headDx * 0.55f
                ponytailLagY -= headDy * 0.70f
                val ax = -stiffness * ponytailLagX - damping * ponytailVelX
                val ay = -stiffness * ponytailLagY - damping * ponytailVelY
                ponytailVelX = (ponytailVelX + ax * dtSec).coerceIn(-600f, 600f)
                ponytailVelY = (ponytailVelY + ay * dtSec).coerceIn(-600f, 600f)
                ponytailLagX = (ponytailLagX + ponytailVelX * dtSec).coerceIn(-hr * 1.1f, hr * 1.1f)
                ponytailLagY = (ponytailLagY + ponytailVelY * dtSec).coerceIn(-hr * 0.9f, hr * 1.3f)
            }

            // Draw twin kinetic ponytail ribbons behind helmet
            val rootX = hx - headYaw * hr * 0.45f
            val rootY = hy - hr * 0.55f
            val swayDir = if (abs(headYaw) > 0.15f) -headYaw else 1f
            drawPonytailRibbon(
                canvas = canvas,
                rootX = rootX,
                rootY = rootY,
                tipX = rootX + swayDir * hr * 1.45f + ponytailLagX,
                tipY = rootY + hr * 1.05f + ponytailLagY,
                ctrlX = rootX + swayDir * hr * 1.15f + ponytailLagX * 0.4f,
                ctrlY = rootY - hr * 0.25f + ponytailLagY * 0.3f,
                color = rightAccent,
                width = (3.4f * u).coerceAtLeast(2.0f)
            )
            drawPonytailRibbon(
                canvas = canvas,
                rootX = rootX,
                rootY = rootY + hr * 0.12f,
                tipX = rootX + swayDir * hr * 1.18f + ponytailLagX * 1.15f,
                tipY = rootY + hr * 1.45f + ponytailLagY * 1.15f,
                ctrlX = rootX + swayDir * hr * 0.92f + ponytailLagX * 0.5f,
                ctrlY = rootY + hr * 0.18f + ponytailLagY * 0.4f,
                color = leftAccent,
                width = (2.6f * u).coerceAtLeast(1.6f)
            )
        }

        canvas.save()
        canvas.translate(hx, hy)
        if (abs(headTiltDeg) > 0.5f) {
            canvas.rotate(headTiltDeg.coerceIn(-22f, 22f))
        }

        // Matte Obsidian aerodynamic athletic helmet silhouette
        val rx = hr * (if (isFemale) 0.84f else 0.90f)
        val ry = hr * 0.95f
        scratchRect.set(-rx, -ry, rx, ry)
        fillPaint.color = pal.bodyFill
        canvas.drawOval(scratchRect, fillPaint)
        accentStrokePaint.color = lerpArgb(leftAccent, rightAccent, 0.5f)
        accentStrokePaint.strokeWidth = (2.1f * u).coerceAtLeast(1.3f)
        canvas.drawOval(scratchRect, accentStrokePaint)

        // 2.5D Open-Chin Cyber-Visor shifted horizontally by headYaw (-1..1)
        val yawShiftX = headYaw * rx * 0.34f
        val visorHalfW = rx * (0.74f - abs(headYaw) * 0.16f)
        val visorTop = -ry * 0.26f
        val visorBot = ry * 0.16f
        scratchRect.set(yawShiftX - visorHalfW, visorTop, yawShiftX + visorHalfW, visorBot)
        secondaryFillPaint.color = lerpArgb(leftAccent, rightAccent, 0.5f + headYaw * 0.35f)
        canvas.drawRoundRect(scratchRect, visorBot * 0.8f, visorBot * 0.8f, secondaryFillPaint)

        // Bright specular visor highlight line
        accentStrokePaint.color = withAlpha(ICE_WHITE, (165f + 80f * airborneGlow).toInt())
        accentStrokePaint.strokeWidth = (1.5f * u).coerceAtLeast(1.0f)
        canvas.drawLine(
            yawShiftX - visorHalfW * 0.65f,
            visorTop + (visorBot - visorTop) * 0.32f,
            yawShiftX + visorHalfW * 0.65f,
            visorTop + (visorBot - visorTop) * 0.32f,
            accentStrokePaint
        )

        canvas.restore()
    }

    private fun drawPonytailRibbon(
        canvas: Canvas,
        rootX: Float,
        rootY: Float,
        tipX: Float,
        tipY: Float,
        ctrlX: Float,
        ctrlY: Float,
        color: Int,
        width: Float
    ) {
        scratchPath.reset()
        scratchPath.moveTo(rootX, rootY)
        scratchPath.quadTo(ctrlX, ctrlY, tipX, tipY)
        glowPaint.color = withAlpha(color, 72)
        glowPaint.strokeWidth = width * 2.1f
        canvas.drawPath(scratchPath, glowPaint)
        accentStrokePaint.color = color
        accentStrokePaint.strokeWidth = width
        canvas.drawPath(scratchPath, accentStrokePaint)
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

        val radius = (torsoH * 0.30f).coerceIn(13f * u, 48f * u)
        headR = radius
        when {
            valid[ls] && valid[rs] -> {
                val shX = (px[ls] + px[rs]) * 0.5f
                val shY = (py[ls] + py[rs]) * 0.5f
                val shSpan = max(abs(px[ls] - px[rs]), torsoH * 0.32f)
                headCx = if (valid[nose]) shX * 0.45f + px[nose] * 0.55f else shX
                val chinTargetY = shY - torsoH * 0.08f
                val seatedY = chinTargetY - radius * 0.98f
                headCy = if (valid[nose]) {
                    (seatedY * 0.76f + py[nose] * 0.24f).coerceIn(shY - radius * 1.38f, shY - radius * 1.06f)
                } else {
                    seatedY
                }
                // 2.5D head yaw from nose offset relative to shoulder center + shoulder Z twist
                val noseYaw = if (valid[nose]) ((px[nose] - shX) / (shSpan * 0.55f)).coerceIn(-1f, 1f) else 0f
                val zYaw = ((pz[rs] - pz[ls]) * 1.2f).coerceIn(-1f, 1f)
                val targetYaw = (noseYaw * 0.75f + zYaw * 0.25f).coerceIn(-1f, 1f)
                headYaw = headYaw * 0.65f + targetYaw * 0.35f
            }
            valid[nose] -> {
                headCx = px[nose]
                headCy = py[nose]
                headYaw *= 0.85f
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
        fitCenter: Boolean = true,
        depthPass: Int = 0
    ) {
        if (
            frame.imageWidth <= 0 ||
            frame.imageHeight <= 0 ||
            !width.isFinite() ||
            !height.isFinite() ||
            width <= 1f ||
            height <= 1f
        ) return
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
        var lwX = if (mirrorX) 1f - rawLwNx else rawLwNx
        var rwX = if (mirrorX) 1f - rawRwNx else rawRwNx
        var lwY = lw.y * invH
        var rwY = rw.y * invH

        // Anchor rope endpoints slightly outward along elbow->wrist handle tip so rope stays physically grounded
        val le = frame.landmarks[BodyLandmark.LEFT_ELBOW]
        if (le != null && le.confidence >= 0.2f && le.x.isFinite() && le.y.isFinite()) {
            val leX = if (mirrorX) 1f - le.x * invW else le.x * invW
            val leY = le.y * invH
            lwX += (lwX - leX) * 0.12f
            lwY += (lwY - leY) * 0.12f
        }
        val re = frame.landmarks[BodyLandmark.RIGHT_ELBOW]
        if (re != null && re.confidence >= 0.2f && re.x.isFinite() && re.y.isFinite()) {
            val reX = if (mirrorX) 1f - re.x * invW else re.x * invW
            val reY = re.y * invH
            rwX += (rwX - reX) * 0.12f
            rwY += (rwY - reY) * 0.12f
        }

        val leftAnkle = frame.landmarks[BodyLandmark.LEFT_ANKLE]
        val rightAnkle = frame.landmarks[BodyLandmark.RIGHT_ANKLE]
        val lAnkY = if (leftAnkle != null && leftAnkle.y.isFinite()) leftAnkle.y * invH else Float.NaN
        val rAnkY = if (rightAnkle != null && rightAnkle.y.isFinite()) rightAnkle.y * invH else Float.NaN
        val ankleY = when {
            lAnkY.isFinite() && rAnkY.isFinite() -> max(lAnkY, rAnkY)
            lAnkY.isFinite() -> lAnkY
            rAnkY.isFinite() -> rAnkY
            else -> max(lwY, rwY) + 0.40f
        }
        val wristMidY = (lwY + rwY) * 0.5f
        // Ground-clearance below lowest shoe so the virtual rope clears underfoot instead of cutting across calves
        val ropeLen = (ankleY - wristMidY + 0.07f).coerceIn(0.24f, 0.85f)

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

        val midZ = ropeArcZ[ROPE_ARC_SEGMENTS / 2]
        val isFront = midZ >= 0f
        if (depthPass < 0 && isFront) return
        if (depthPass > 0 && !isFront) return

        val scaledW = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_WIDTH]
        val scaledH = fitTransform[SkeletonCoordinateMapper.IDX_SCALED_HEIGHT]
        val offsetX = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_X]
        val offsetY = fitTransform[SkeletonCoordinateMapper.IDX_OFFSET_Y]

        ropeArcPath.reset()
        ropeArcPath.moveTo(ropeArcX[0] * scaledW + offsetX, ropeArcY[0] * scaledH + offsetY)
        for (i in 1..ROPE_ARC_SEGMENTS) {
            ropeArcPath.lineTo(ropeArcX[i] * scaledW + offsetX, ropeArcY[i] * scaledH + offsetY)
        }

        val baseStroke = (min(width, height) * 0.0038f).coerceIn(1.6f, 4.2f)
        val coreStroke = if (isFront) baseStroke * 1.15f else baseStroke * 0.78f
        val arcTint = if (isFront) lerpArgb(CHROMA_SAFE_MINT, ICE_WHITE, 0.35f) else CHROMA_SAFE_MINT

        // Soft outer broadcast glow pass (Zero-GC reuse of ropeArcPaint)
        ropeArcPaint.strokeWidth = coreStroke * 2.1f
        ropeArcPaint.color = withAlpha(CHROMA_SAFE_MINT, if (isFront) 46 else 20)
        canvas.drawPath(ropeArcPath, ropeArcPaint)

        // Slender natural core pass
        ropeArcPaint.strokeWidth = coreStroke
        ropeArcPaint.color = withAlpha(arcTint, if (isFront) 185 else 80)
        canvas.drawPath(ropeArcPath, ropeArcPaint)
    }

    private fun withAlpha(color: Int, alpha: Int): Int {
        return Color.argb(alpha.coerceIn(0, 255), Color.red(color), Color.green(color), Color.blue(color))
    }
}
