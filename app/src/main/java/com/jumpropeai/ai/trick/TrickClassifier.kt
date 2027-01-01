package com.jumpropeai.ai.trick

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max

enum class ArmFactor {
    OPEN,
    CRISS_CROSS,
    EB_CROSS,
    SIDE_SWING,
    TOAD_ARM
}

enum class LegFactor {
    NEUTRAL,
    BOXER_STEP,
    HIGH_KNEES,
    HEEL_TOE,
    SKIERS
}

enum class MultFactor {
    SINGLE_UNDER,
    DOUBLE_UNDER,
    TRIPLE_UNDER
}

enum class ReleaseFactor {
    HELD,
    MIC_RELEASE
}

data class TrickPrediction(
    val top1: KineticMove,
    val top1Confidence: Float,
    val top2: KineticMove,
    val top2Confidence: Float,
    val usedWorld3D: Boolean,
    val releaseFactor: ReleaseFactor = ReleaseFactor.HELD,
    val isEbBehindBack: Boolean = false
)

/**
 * AI Engine v20 ([AI-20]) - Unified Factorized Freestyle Trick Engine.
 *
 * Unifies threshold contracts between [TrickClassifier] and [com.jumpropeai.ai.KineticTrickCoach]:
 * - Shared Double-Under / Triple-Under flight-time and amplitude-ratio thresholds.
 * - Zero-GC factorized log-odds scoring across `Arm x Leg x Mult x Release`.
 * - 2D-Live EB (Behind-the-Back Cross) detection even when `hasWorld3D == false`,
 *   using 2D wrist-behind-hip / narrow wrist-X / shoulder-elbow foreshortening geometry.
 * - Mic Release detection (one wrist rapidly drops/separates laterally while the anchor
 *   wrist maintains handle height and rope cadence drops/resumes).
 * - Strict 2-frame debounce for Criss-Cross and 2D-Live EB, frozen rolling jump amplitude
 *   during multi-under streaks, and 128-frame time-indexed ring buffer.
 */
class TrickClassifier {

    companion object {
        const val RING_SIZE = 128 // >= 2.1s at 60 FPS
        const val PEAK_WINDOW_MS = 130L
        const val DIAGONAL_YAW_MIN = 0.24f

        // Unified Multiplicity Thresholds shared with KineticTrickCoach (zero threshold drift)
        const val UNIFIED_DU_FLIGHT_MS_WITH_PASSES = 240L
        const val UNIFIED_DU_FLIGHT_MS_KINEMATIC = 310L
        const val UNIFIED_DU_AMP_RATIO_WITH_PASSES = 1.38f
        const val UNIFIED_DU_AMP_RATIO_KINEMATIC = 1.62f
        const val UNIFIED_DU_MIN_ABS_AMP = 0.10f

        const val UNIFIED_TU_FLIGHT_MS_WITH_PASSES = 460L
        const val UNIFIED_TU_FLIGHT_MS_KINEMATIC = 500L
        const val UNIFIED_TU_AMP_RATIO_WITH_PASSES = 1.85f
        const val UNIFIED_TU_AMP_RATIO_KINEMATIC = 2.05f
        const val UNIFIED_TU_MIN_ABS_AMP = 0.16f

        const val UNIFIED_CRISS_CROSS_DEBOUNCE_FRAMES = 2
        const val UNIFIED_EB_2D_DEBOUNCE_FRAMES = 2

        // 2D-Live EB geometry thresholds
        const val EB_2D_MAX_WRIST_SPAN_NORM = 0.56f
        const val EB_2D_MAX_WRIST_HIP_DY_NORM = 0.45f
        const val EB_2D_FORESHORTEN_RATIO_MAX = 0.78f

        // Mic Release kinematic thresholds
        const val MIC_RELEASE_ANCHOR_MAX_DY_NORM = 0.36f
        const val MIC_RELEASE_MIN_WRIST_ASYM_Y = 0.28f
        const val MIC_RELEASE_MIN_DROP_SPEED = 1.65f
        const val MIC_RELEASE_MIN_LAT_SPEED = 1.85f
        const val MIC_RELEASE_MIN_WRIST_SPAN = 0.90f
        const val MIC_RELEASE_CADENCE_GAP_RATIO = 1.35f

        val TIER_A_ACTIVE_MOVES: Set<KineticMove> = setOf(
            KineticMove.REGULAR,
            KineticMove.BOXER_STEP,
            KineticMove.CRISS_CROSS,
            KineticMove.DOUBLE_UNDER,
            KineticMove.TRIPLE_UNDER,
            KineticMove.HIGH_KNEES,
            KineticMove.SIDE_SWING,
            KineticMove.HEEL_TOE,
            KineticMove.SKIERS,
            KineticMove.TOAD
        )

        private val ALL_MOVES = KineticMove.entries.toTypedArray()
        private val ALL_ARM_FACTORS = ArmFactor.entries.toTypedArray()
        private val ALL_LEG_FACTORS = LegFactor.entries.toTypedArray()
        private val ALL_MULT_FACTORS = MultFactor.entries.toTypedArray()
        private val ALL_RELEASE_FACTORS = ReleaseFactor.entries.toTypedArray()

        private val multLogOddsInScratch: ThreadLocal<ByteBuffer> = ThreadLocal.withInitial {
            ByteBuffer.allocateDirect(JumpvexNativeBridge.TRICK_FACTOR_IN_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        }
        private val multLogOddsOutScratch: ThreadLocal<ByteBuffer> = ThreadLocal.withInitial {
            ByteBuffer.allocateDirect(JumpvexNativeBridge.TRICK_FACTOR_OUT_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        }

        /**
         * Shared Zero-GC multiplicity classifier used by both [TrickClassifier] and
         * [com.jumpropeai.ai.KineticTrickCoach] backed by Rust `classify_multiplicity` SSoT.
         */
        fun classifyMultiplicity(
            flightMs: Long,
            jumpAmplitude: Float,
            rollingJumpAmp: Float,
            multiPassEvidence: Int,
            neuralReady: Boolean = false,
            neuralRopeIdx: Int = 0,
            neuralRopeLogit: Float = 0f
        ): MultFactor {
            val idx = JumpvexNativeBridge.classifyMultiplicity(
                flightMs = flightMs,
                jumpAmplitude = jumpAmplitude,
                rollingJumpAmp = rollingJumpAmp,
                multiPassEvidence = multiPassEvidence,
                neuralReady = neuralReady,
                neuralRopeIdx = neuralRopeIdx,
                neuralRopeLogit = neuralRopeLogit
            )
            return ALL_MULT_FACTORS[idx.coerceIn(0, ALL_MULT_FACTORS.size - 1)]
        }

        /**
         * Writes factorized multiplicity log-odds into a pre-allocated 3-element array
         * `[SINGLE_UNDER, DOUBLE_UNDER, TRIPLE_UNDER]` via Rust `resolve_trick_factorized` SSoT.
         */
        fun fillMultiplicityLogOdds(
            outLogOdds: FloatArray,
            flightMs: Long,
            jumpAmplitude: Float,
            rollingJumpAmp: Float,
            multiPassEvidence: Int,
            neuralReady: Boolean,
            ropeMultLogits: FloatArray?
        ) {
            if (outLogOdds.size < 3) return
            val inBuf = multLogOddsInScratch.get() ?: return
            val outBuf = multLogOddsOutScratch.get() ?: return
            var flags = if (neuralReady) (1 shl 10) else 0
            if (ropeMultLogits != null && ropeMultLogits.size >= 3) {
                flags = flags or (1 shl 11)
                inBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET, ropeMultLogits[0])
                inBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET + 4, ropeMultLogits[1])
                inBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET + 8, ropeMultLogits[2])
            }
            inBuf.putLong(JumpvexNativeBridge.TRICK_FACTOR_IN_FLIGHT_MS_OFFSET, flightMs)
            inBuf.putLong(JumpvexNativeBridge.TRICK_FACTOR_IN_JUMP_GAP_MS_OFFSET, -1L)
            inBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_JUMP_AMP_OFFSET, jumpAmplitude)
            inBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_ROLLING_AMP_OFFSET, rollingJumpAmp)
            inBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_AUDIO_BURSTS_OFFSET, multiPassEvidence)
            inBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_VISUAL_PASSES_OFFSET, 0)
            inBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_FLAGS_OFFSET, flags)
            inBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_NEURAL_ROPE_IDX_OFFSET, 0)
            inBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_NEURAL_ROPE_LOGIT_OFFSET, 0f)
            inBuf.putInt(92, 0)
            if (JumpvexNativeBridge.resolveTrickFactorizedDirect(inBuf, outBuf)) {
                outLogOdds[0] = outBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_MULT_LOG_ODDS_OFFSET)
                outLogOdds[1] = outBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_MULT_LOG_ODDS_OFFSET + 4)
                outLogOdds[2] = outBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_MULT_LOG_ODDS_OFFSET + 8)
            }
        }
    }

    // Zero-GC time-indexed ring buffers
    private val ringTs = LongArray(RING_SIZE)
    private val ringCrossed = BooleanArray(RING_SIZE)
    private val ringHighKnee = BooleanArray(RING_SIZE)
    private val ringToadGeom = BooleanArray(RING_SIZE)
    private val ringSideSwing = BooleanArray(RING_SIZE)
    private val ringHeelToe = BooleanArray(RING_SIZE)
    private val ringBoxer = BooleanArray(RING_SIZE)
    private val ringSkiers = BooleanArray(RING_SIZE)
    private val ringEbBehindBack = BooleanArray(RING_SIZE)
    private val ringEb2dLive = BooleanArray(RING_SIZE)
    private val ringMicRelease = BooleanArray(RING_SIZE)
    private var ringCursor = 0
    private var ringCount = 0

    // Pre-allocated Zero-GC factorized log-odds buffers & DirectByteBuffers (Arm x Leg x Mult x Release)
    private val armLogOdds = FloatArray(ALL_ARM_FACTORS.size)
    private val legLogOdds = FloatArray(ALL_LEG_FACTORS.size)
    private val multLogOdds = FloatArray(ALL_MULT_FACTORS.size)
    private val releaseLogOdds = FloatArray(ALL_RELEASE_FACTORS.size)
    private val trickFactorInBuf: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.TRICK_FACTOR_IN_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    private val trickFactorOutBuf: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.TRICK_FACTOR_OUT_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    private var crissCrossStreakFrames = 0
    private var eb2dStreakFrames = 0
    private var eb3dStreakFrames = 0
    private var micReleaseStreakFrames = 0
    private var rollingJumpAmp = 0.14f
    private var rollingJumpAmpSamples = 0
    private var consecutiveMultiUnderStreak = 0

    private var prevHipCenterX = Float.NaN
    private var prevHipTsMs = -1L
    private var prevLWristX = Float.NaN
    private var prevLWristY = Float.NaN
    private var prevRWristX = Float.NaN
    private var prevRWristY = Float.NaN
    private var prevWristTsMs = -1L

    private var lastJumpTsMs = -1L
    private var emaJumpIntervalMs = 450f
    private var jumpIntervalSamples = 0

    @Volatile
    var lastEbCrossDisambiguated: Boolean = false
        private set

    @Volatile
    var lastEbCross2dLive: Boolean = false
        private set

    @Volatile
    var lastMicReleaseDetected: Boolean = false
        private set

    @Volatile
    var lastArmFactor: ArmFactor = ArmFactor.OPEN
        private set

    @Volatile
    var lastLegFactor: LegFactor = LegFactor.NEUTRAL
        private set

    @Volatile
    var lastMultFactor: MultFactor = MultFactor.SINGLE_UNDER
        private set

    @Volatile
    var lastReleaseFactor: ReleaseFactor = ReleaseFactor.HELD
        private set

    @Synchronized
    fun reset() {
        ringTs.fill(0L)
        ringCrossed.fill(false)
        ringHighKnee.fill(false)
        ringToadGeom.fill(false)
        ringSideSwing.fill(false)
        ringHeelToe.fill(false)
        ringBoxer.fill(false)
        ringSkiers.fill(false)
        ringEbBehindBack.fill(false)
        ringEb2dLive.fill(false)
        ringMicRelease.fill(false)
        armLogOdds.fill(0f)
        legLogOdds.fill(0f)
        multLogOdds.fill(0f)
        releaseLogOdds.fill(0f)
        ringCursor = 0
        ringCount = 0
        crissCrossStreakFrames = 0
        eb2dStreakFrames = 0
        eb3dStreakFrames = 0
        micReleaseStreakFrames = 0
        rollingJumpAmp = 0.14f
        rollingJumpAmpSamples = 0
        consecutiveMultiUnderStreak = 0
        prevHipCenterX = Float.NaN
        prevHipTsMs = -1L
        prevLWristX = Float.NaN
        prevLWristY = Float.NaN
        prevRWristX = Float.NaN
        prevRWristY = Float.NaN
        prevWristTsMs = -1L
        lastJumpTsMs = -1L
        emaJumpIntervalMs = 450f
        jumpIntervalSamples = 0
        lastEbCrossDisambiguated = false
        lastEbCross2dLive = false
        lastMicReleaseDetected = false
        lastArmFactor = ArmFactor.OPEN
        lastLegFactor = LegFactor.NEUTRAL
        lastMultFactor = MultFactor.SINGLE_UNDER
        lastReleaseFactor = ReleaseFactor.HELD
    }

    @Synchronized
    fun getArmLogOdds(factor: ArmFactor): Float = armLogOdds[factor.ordinal]

    @Synchronized
    fun getLegLogOdds(factor: LegFactor): Float = legLogOdds[factor.ordinal]

    @Synchronized
    fun getMultLogOdds(factor: MultFactor): Float = multLogOdds[factor.ordinal]

    @Synchronized
    fun getReleaseLogOdds(factor: ReleaseFactor): Float = releaseLogOdds[factor.ordinal]

    @Synchronized
    fun observeFrame(frame: PoseFrame, feature: FeatureFrame) {
        val ch = feature.channels
        if (ch.size < 16) return
        val torsoScale = if (feature.torsoScalePx.isFinite()) max(feature.torsoScalePx, 24f) else 120f
        val yawRatio = if (ch[13].isFinite()) ch[13] else 0f
        val yawOk = yawRatio >= DIAGONAL_YAW_MIN

        val wristSpanNorm = if (ch[10].isFinite()) ch[10] else 1f
        val wristCrossXNorm = if (ch[11].isFinite()) ch[11] else 1f
        val wristDiffZNorm = if (ch[12].isFinite()) ch[12] else 0f

        // Strict 2-frame debounce for Criss-Cross (`&&`, never `||`)
        val wristsCrossedNow = yawOk && wristCrossXNorm < -0.10f
        if (wristsCrossedNow) crissCrossStreakFrames++ else crissCrossStreakFrames = 0
        val debouncedCross = wristsCrossedNow && crissCrossStreakFrames >= UNIFIED_CRISS_CROSS_DEBOUNCE_FRAMES

        // High Knees: strong knee flexion or high vertical knee lift
        val ch5 = if (ch[5].isFinite()) ch[5] else 0f
        val ch6 = if (ch[6].isFinite()) ch[6] else 0f
        val ch7 = if (ch[7].isFinite()) ch[7] else 0f
        val highKnee = max(ch5, ch6) > 1.05f || abs(ch7) > 0.28f

        fun validLm(lm: BodyLandmark) = frame.landmarks[lm]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f
        }
        val rawLWrist = frame.landmarks[BodyLandmark.LEFT_WRIST]
        val rawRWrist = frame.landmarks[BodyLandmark.RIGHT_WRIST]
        val lWrist = validLm(BodyLandmark.LEFT_WRIST)
        val rWrist = validLm(BodyLandmark.RIGHT_WRIST)
        val lElbow = validLm(BodyLandmark.LEFT_ELBOW)
        val rElbow = validLm(BodyLandmark.RIGHT_ELBOW)
        val lShoulder = validLm(BodyLandmark.LEFT_SHOULDER)
        val rShoulder = validLm(BodyLandmark.RIGHT_SHOULDER)
        val lKnee = validLm(BodyLandmark.LEFT_KNEE)
        val rKnee = validLm(BodyLandmark.RIGHT_KNEE)
        val lHip = validLm(BodyLandmark.LEFT_HIP)
        val rHip = validLm(BodyLandmark.RIGHT_HIP)

        val hipMidX = if (lHip != null && rHip != null && lHip.x.isFinite() && rHip.x.isFinite()) {
            0.5f * (lHip.x + rHip.x)
        } else {
            frame.imageWidth * 0.5f
        }
        val hipMidY = if (lHip != null && rHip != null && lHip.y.isFinite() && rHip.y.isFinite()) {
            0.5f * (lHip.y + rHip.y)
        } else {
            frame.imageHeight * 0.5f
        }

        // True arm-under-leg TOAD geometry (wrist below raised knee + contralateral crossing)
        val toadGeom = debouncedCross && highKnee && (
            (lWrist != null && rKnee != null && lWrist.y.isFinite() && rKnee.y.isFinite() &&
                lWrist.y >= rKnee.y - torsoScale * 0.12f) ||
                (rWrist != null && lKnee != null && rWrist.y.isFinite() && lKnee.y.isFinite() &&
                    rWrist.y >= lKnee.y - torsoScale * 0.12f)
            )

        // [CAM-02 + AI-20] Behind-the-Back EB Cross disambiguation:
        // 1) World-3D path when hasWorld3D == true
        //    Require front-facing yaw, narrow/crossed wrists (rejects 3/4-angle wide-open basic jumps
        //    whose natural Z-depth asymmetry previously triggered 51 false CRISS_CROSS), and 2-frame debounce.
        val eb3dCandidate = feature.hasWorld3D &&
            yawOk &&
            (debouncedCross || wristSpanNorm <= 0.75f) &&
            abs(wristDiffZNorm) >= 0.35f &&
            feature.wristZOffsetNorm.isFinite() && feature.wristZOffsetNorm >= 0.30f
        if (eb3dCandidate) eb3dStreakFrames++ else eb3dStreakFrames = 0
        val eb3d = eb3dCandidate && eb3dStreakFrames >= UNIFIED_EB_2D_DEBOUNCE_FRAMES

        // 2) 2D-Live EB path when hasWorld3D == false:
        //    Delegated to Rust `evaluate_eb_2d_geometry` SSoT via JumpvexNativeBridge.
        //    Requires at least one confident wrist (>= 0.35f) so hallucinated low-confidence poses cannot trigger EB.
        val eb2dCandidate = if (!feature.hasWorld3D &&
            yawOk &&
            (lWrist != null || rWrist != null) &&
            rawLWrist != null &&
            rawRWrist != null
        ) {
            JumpvexNativeBridge.evaluateEb2dGeometry(
                yawOrFrontOk = true,
                allowOcclusionFallback = true,
                lShX = lShoulder?.x ?: Float.NaN,
                lShY = lShoulder?.y ?: Float.NaN,
                lElbX = lElbow?.x ?: Float.NaN,
                lElbY = lElbow?.y ?: Float.NaN,
                lWrX = rawLWrist.x,
                lWrY = rawLWrist.y,
                lWrConf = rawLWrist.confidence,
                rShX = rShoulder?.x ?: Float.NaN,
                rShY = rShoulder?.y ?: Float.NaN,
                rElbX = rElbow?.x ?: Float.NaN,
                rElbY = rElbow?.y ?: Float.NaN,
                rWrX = rawRWrist.x,
                rWrY = rawRWrist.y,
                rWrConf = rawRWrist.confidence,
                hipMidX = hipMidX,
                hipMidY = hipMidY,
                torsoScale = torsoScale,
                wristSpanNorm = wristSpanNorm
            )
        } else {
            false
        }
        if (eb2dCandidate) eb2dStreakFrames++ else eb2dStreakFrames = 0
        val eb2d = eb2dCandidate && eb2dStreakFrames >= UNIFIED_EB_2D_DEBOUNCE_FRAMES
        val ebBehindBack = eb3d || eb2d

        // Side Swing: both wrists displaced together to one side of hip midline (excluding EB behind-back)
        val sideSwing = yawOk && !ebBehindBack && lWrist != null && rWrist != null &&
            lWrist.x.isFinite() && rWrist.x.isFinite() && wristSpanNorm < 0.55f && (
            (lWrist.x > hipMidX && rWrist.x > hipMidX) || (lWrist.x < hipMidX && rWrist.x < hipMidX)
            )

        // [AI-20] Mic Release detection:
        // One wrist maintains handle height near hip while the other rapidly drops or separates laterally
        val wristDtMs = if (prevWristTsMs >= 0L) feature.timestampMs - prevWristTsMs else -1L
        val micReleaseNow = if (lWrist != null && rWrist != null &&
            lWrist.x.isFinite() && lWrist.y.isFinite() && rWrist.x.isFinite() && rWrist.y.isFinite() &&
            prevLWristX.isFinite() && prevLWristY.isFinite() && prevRWristX.isFinite() && prevRWristY.isFinite() &&
            wristDtMs in 1L..250L
        ) {
            val dtSec = (wristDtMs / 1000f).coerceAtLeast(0.010f)
            val lDropSpeed = ((lWrist.y - prevLWristY) / torsoScale) / dtSec
            val rDropSpeed = ((rWrist.y - prevRWristY) / torsoScale) / dtSec
            val lLatSpeed = (abs(lWrist.x - prevLWristX) / torsoScale) / dtSec
            val rLatSpeed = (abs(rWrist.x - prevRWristX) / torsoScale) / dtSec

            val lNearHandle = abs(lWrist.y - hipMidY) / torsoScale <= MIC_RELEASE_ANCHOR_MAX_DY_NORM &&
                abs(lDropSpeed) < 1.2f
            val rNearHandle = abs(rWrist.y - hipMidY) / torsoScale <= MIC_RELEASE_ANCHOR_MAX_DY_NORM &&
                abs(rDropSpeed) < 1.2f

            val asymY = abs(lWrist.y - rWrist.y) / torsoScale
            val rReleased = lNearHandle &&
                (rDropSpeed >= MIC_RELEASE_MIN_DROP_SPEED || rLatSpeed >= MIC_RELEASE_MIN_LAT_SPEED) &&
                (asymY >= MIC_RELEASE_MIN_WRIST_ASYM_Y || wristSpanNorm >= MIC_RELEASE_MIN_WRIST_SPAN)
            val lReleased = rNearHandle &&
                (lDropSpeed >= MIC_RELEASE_MIN_DROP_SPEED || lLatSpeed >= MIC_RELEASE_MIN_LAT_SPEED) &&
                (asymY >= MIC_RELEASE_MIN_WRIST_ASYM_Y || wristSpanNorm >= MIC_RELEASE_MIN_WRIST_SPAN)

            !debouncedCross && (rReleased || lReleased)
        } else {
            false
        }
        if (micReleaseNow) micReleaseStreakFrames++ else micReleaseStreakFrames = 0
        val micRelease = micReleaseNow && micReleaseStreakFrames >= 1

        if (lWrist != null && rWrist != null &&
            lWrist.x.isFinite() && lWrist.y.isFinite() && rWrist.x.isFinite() && rWrist.y.isFinite()
        ) {
            prevLWristX = lWrist.x
            prevLWristY = lWrist.y
            prevRWristX = rWrist.x
            prevRWristY = rWrist.y
            prevWristTsMs = feature.timestampMs
        } else {
            prevLWristX = Float.NaN
            prevLWristY = Float.NaN
            prevRWristX = Float.NaN
            prevRWristY = Float.NaN
            prevWristTsMs = -1L
        }

        // Heel-Toe: strong opposite foot-triangle pitch contrast
        val ch8 = if (ch[8].isFinite()) ch[8] else 0f
        val ch9 = if (ch[9].isFinite()) ch[9] else 0f
        val heelToe = abs(ch8 - ch9) > 0.24f

        // Boxer Step: alternating ankle height shift with low vertical bounce
        val ch4 = if (ch[4].isFinite()) ch[4] else 0f
        val boxer = abs(ch4) > 0.11f && !highKnee && !heelToe

        // Skiers: FPS-normalized lateral hip speed relative to torso scale (resets across tracking gaps)
        val dtMs = if (prevHipTsMs >= 0L) feature.timestampMs - prevHipTsMs else -1L
        val skiers = if (prevHipCenterX.isFinite() && dtMs in 1L..250L) {
            val dtSec = (dtMs / 1000f).coerceAtLeast(0.010f)
            val lateralSpeed = (abs(hipMidX - prevHipCenterX) / torsoScale) / dtSec
            lateralSpeed > 4.8f
        } else {
            false
        }
        prevHipCenterX = if (lHip != null && rHip != null && hipMidX.isFinite()) hipMidX else Float.NaN
        prevHipTsMs = if (lHip != null && rHip != null && hipMidX.isFinite()) feature.timestampMs else -1L

        val idx = ringCursor
        ringTs[idx] = feature.timestampMs
        ringCrossed[idx] = debouncedCross
        ringHighKnee[idx] = highKnee
        ringToadGeom[idx] = toadGeom
        ringSideSwing[idx] = sideSwing
        ringHeelToe[idx] = heelToe
        ringBoxer[idx] = boxer
        ringSkiers[idx] = skiers
        ringEbBehindBack[idx] = ebBehindBack
        ringEb2dLive[idx] = eb2d
        ringMicRelease[idx] = micRelease

        ringCursor = (ringCursor + 1) % RING_SIZE
        if (ringCount < RING_SIZE) ringCount++
    }

    @Synchronized
    fun classifyJump(
        jumpTimestampMs: Long,
        jumpAmplitude: Float,
        flightMs: Long,
        audioBurstsInFlight: Int,
        visualRopePassesInFlight: Int,
        temporal: TemporalOutput,
        hasWorld3D: Boolean
    ): TrickPrediction {
        var hadCross = false
        var hadHighKnee = false
        var hadToad = false
        var hadSideSwing = false
        var hadHeelToe = false
        var hadBoxer = false
        var hadSkiers = false
        var hadEbBehindBack = false
        var hadEb2dLive = false
        var hadMicRelease = false

        for (i in 0 until ringCount) {
            if (abs(ringTs[i] - jumpTimestampMs) <= PEAK_WINDOW_MS) {
                if (ringCrossed[i]) hadCross = true
                if (ringHighKnee[i]) hadHighKnee = true
                if (ringToadGeom[i]) hadToad = true
                if (ringSideSwing[i]) hadSideSwing = true
                if (ringHeelToe[i]) hadHeelToe = true
                if (ringBoxer[i]) hadBoxer = true
                if (ringSkiers[i]) hadSkiers = true
                if (ringEbBehindBack[i]) hadEbBehindBack = true
                if (ringEb2dLive[i]) hadEb2dLive = true
                if (ringMicRelease[i]) hadMicRelease = true
            }
        }
        // Also scan slightly wider window for Mic Release (handle release precedes catch jump)
        if (!hadMicRelease) {
            for (i in 0 until ringCount) {
                val delta = jumpTimestampMs - ringTs[i]
                if (delta in 0L..420L && ringMicRelease[i]) {
                    hadMicRelease = true
                    break
                }
            }
        }

        // Track inter-jump cadence for Mic Release cadence drop/resume confirmation
        val jumpGapMs = if (lastJumpTsMs > 0L && jumpTimestampMs > lastJumpTsMs) {
            jumpTimestampMs - lastJumpTsMs
        } else {
            -1L
        }
        val cadenceDroppedAndResumed = jumpIntervalSamples >= 2 &&
            jumpGapMs > 0L &&
            jumpGapMs.toFloat() >= emaJumpIntervalMs * MIC_RELEASE_CADENCE_GAP_RATIO

        if (jumpGapMs in 160L..1200L) {
            emaJumpIntervalMs = if (jumpIntervalSamples == 0) {
                jumpGapMs.toFloat()
            } else {
                emaJumpIntervalMs * 0.80f + jumpGapMs.toFloat() * 0.20f
            }
            jumpIntervalSamples++
        }
        lastJumpTsMs = jumpTimestampMs

        lastEbCrossDisambiguated = hadEbBehindBack
        lastEbCross2dLive = hadEb2dLive

        val neuralReady = !temporal.isDegradedFallback
        val ropeIdx = argMax(temporal.ropeMultLogits)
        val ropeLogit = if (ropeIdx in temporal.ropeMultLogits.indices) temporal.ropeMultLogits[ropeIdx] else 0f

        var inFlags = 0
        if (hadCross) inFlags = inFlags or (1 shl 0)
        if (hadHighKnee) inFlags = inFlags or (1 shl 1)
        if (hadToad) inFlags = inFlags or (1 shl 2)
        if (hadSideSwing) inFlags = inFlags or (1 shl 3)
        if (hadHeelToe) inFlags = inFlags or (1 shl 4)
        if (hadBoxer) inFlags = inFlags or (1 shl 5)
        if (hadSkiers) inFlags = inFlags or (1 shl 6)
        if (hadEbBehindBack) inFlags = inFlags or (1 shl 7)
        if (hadMicRelease) inFlags = inFlags or (1 shl 8)
        if (cadenceDroppedAndResumed) inFlags = inFlags or (1 shl 9)
        if (neuralReady) inFlags = inFlags or (1 shl 10)
        if (temporal.ropeMultLogits.size >= 3) {
            inFlags = inFlags or (1 shl 11)
            for (k in 0 until 3) {
                trickFactorInBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET + k * 4, temporal.ropeMultLogits[k])
            }
        }
        if (temporal.armLogits.size >= 4) {
            inFlags = inFlags or (1 shl 12)
            for (k in 0 until 4) {
                trickFactorInBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_ARM_LOGITS_OFFSET + k * 4, temporal.armLogits[k])
            }
        }
        if (temporal.legLogits.size >= 5) {
            inFlags = inFlags or (1 shl 13)
            for (k in 0 until 5) {
                trickFactorInBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_LEG_LOGITS_OFFSET + k * 4, temporal.legLogits[k])
            }
        }

        trickFactorInBuf.putLong(JumpvexNativeBridge.TRICK_FACTOR_IN_FLIGHT_MS_OFFSET, flightMs)
        trickFactorInBuf.putLong(JumpvexNativeBridge.TRICK_FACTOR_IN_JUMP_GAP_MS_OFFSET, jumpGapMs)
        trickFactorInBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_JUMP_AMP_OFFSET, jumpAmplitude)
        trickFactorInBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_ROLLING_AMP_OFFSET, rollingJumpAmp)
        trickFactorInBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_AUDIO_BURSTS_OFFSET, audioBurstsInFlight)
        trickFactorInBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_VISUAL_PASSES_OFFSET, visualRopePassesInFlight)
        trickFactorInBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_FLAGS_OFFSET, inFlags)
        trickFactorInBuf.putInt(JumpvexNativeBridge.TRICK_FACTOR_IN_NEURAL_ROPE_IDX_OFFSET, ropeIdx)
        trickFactorInBuf.putFloat(JumpvexNativeBridge.TRICK_FACTOR_IN_NEURAL_ROPE_LOGIT_OFFSET, ropeLogit)
        trickFactorInBuf.putInt(92, 0)

        if (!JumpvexNativeBridge.resolveTrickFactorizedDirect(trickFactorInBuf, trickFactorOutBuf)) {
            return TrickPrediction(
                top1 = KineticMove.REGULAR,
                top1Confidence = 0.40f,
                top2 = KineticMove.REGULAR,
                top2Confidence = 0.40f,
                usedWorld3D = hasWorld3D,
                releaseFactor = ReleaseFactor.HELD,
                isEbBehindBack = hadEbBehindBack
            )
        }

        val top1Ord = trickFactorOutBuf.getInt(JumpvexNativeBridge.TRICK_FACTOR_OUT_TOP1_MOVE_OFFSET)
        val top1Conf = trickFactorOutBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_TOP1_CONF_OFFSET)
        val top2Ord = trickFactorOutBuf.getInt(JumpvexNativeBridge.TRICK_FACTOR_OUT_TOP2_MOVE_OFFSET)
        val top2Conf = trickFactorOutBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_TOP2_CONF_OFFSET)
        val armOrd = trickFactorOutBuf.getInt(JumpvexNativeBridge.TRICK_FACTOR_OUT_ARM_FACTOR_OFFSET)
        val legOrd = trickFactorOutBuf.getInt(JumpvexNativeBridge.TRICK_FACTOR_OUT_LEG_FACTOR_OFFSET)
        val multOrd = trickFactorOutBuf.getInt(JumpvexNativeBridge.TRICK_FACTOR_OUT_MULT_FACTOR_OFFSET)
        val relOrd = trickFactorOutBuf.getInt(JumpvexNativeBridge.TRICK_FACTOR_OUT_RELEASE_FACTOR_OFFSET)
        val outFlags = trickFactorOutBuf.getInt(JumpvexNativeBridge.TRICK_FACTOR_OUT_FLAGS_OFFSET)

        for (k in 0 until 5) {
            armLogOdds[k] = trickFactorOutBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_ARM_LOG_ODDS_OFFSET + k * 4)
            legLogOdds[k] = trickFactorOutBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_LEG_LOG_ODDS_OFFSET + k * 4)
        }
        for (k in 0 until 3) {
            multLogOdds[k] = trickFactorOutBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_MULT_LOG_ODDS_OFFSET + k * 4)
        }
        for (k in 0 until 2) {
            releaseLogOdds[k] = trickFactorOutBuf.getFloat(JumpvexNativeBridge.TRICK_FACTOR_OUT_REL_LOG_ODDS_OFFSET + k * 4)
        }

        val isDoubleUnder = (outFlags and 1) != 0
        val isTripleUnder = (outFlags and 2) != 0
        val isMicRelease = (outFlags and 4) != 0

        // Freeze rollingJumpAmp during DU/TU streaks so consecutive reps never degrade
        if (isDoubleUnder || isTripleUnder) {
            consecutiveMultiUnderStreak++
        } else {
            consecutiveMultiUnderStreak = 0
            if (jumpAmplitude.isFinite() && jumpAmplitude > 0.04f) {
                rollingJumpAmp = if (rollingJumpAmpSamples == 0) {
                    jumpAmplitude
                } else {
                    rollingJumpAmp * 0.88f + jumpAmplitude * 0.12f
                }
                rollingJumpAmpSamples++
            }
        }

        val armFactor = ALL_ARM_FACTORS[armOrd.coerceIn(0, ALL_ARM_FACTORS.size - 1)]
        val legFactor = ALL_LEG_FACTORS[legOrd.coerceIn(0, ALL_LEG_FACTORS.size - 1)]
        val multFactor = ALL_MULT_FACTORS[multOrd.coerceIn(0, ALL_MULT_FACTORS.size - 1)]
        val releaseFactor = ALL_RELEASE_FACTORS[relOrd.coerceIn(0, ALL_RELEASE_FACTORS.size - 1)]
        val top1Move = ALL_MOVES[top1Ord.coerceIn(0, ALL_MOVES.size - 1)]
        val top2Move = ALL_MOVES[top2Ord.coerceIn(0, ALL_MOVES.size - 1)]

        lastMicReleaseDetected = isMicRelease
        lastArmFactor = armFactor
        lastLegFactor = legFactor
        lastMultFactor = multFactor
        lastReleaseFactor = releaseFactor

        return TrickPrediction(
            top1 = top1Move,
            top1Confidence = top1Conf,
            top2 = top2Move,
            top2Confidence = top2Conf,
            usedWorld3D = hasWorld3D,
            releaseFactor = releaseFactor,
            isEbBehindBack = hadEbBehindBack
        )
    }

    private fun argMax(arr: FloatArray): Int {
        if (arr.isEmpty()) return 0
        var best = 0
        var bestVal = if (arr[0].isFinite()) arr[0] else Float.NEGATIVE_INFINITY
        for (i in 1 until arr.size) {
            val v = arr[i]
            if (v.isFinite() && v > bestVal) {
                bestVal = v
                best = i
            }
        }
        return best
    }
}
