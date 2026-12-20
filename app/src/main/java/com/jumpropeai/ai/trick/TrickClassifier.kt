package com.jumpropeai.ai.trick

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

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
        /**
         * Soft-disable switch for trick labels in Live Camera & Video Studio outputs
         * until ONNX trick heads (ch 5..18) are retrained on real event-labeled trick data.
         * Underlying classifiers stay intact and covered by unit tests.
         */
        const val TRICKS_ENABLED = false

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

        /**
         * Shared Zero-GC multiplicity classifier used by both [TrickClassifier] and
         * [com.jumpropeai.ai.KineticTrickCoach] so Double-Under and Triple-Under gates
         * remain 100% consistent across Live and Studio pipelines.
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
            val safeAmp = if (jumpAmplitude.isFinite() && jumpAmplitude > 0f) jumpAmplitude else 0f
            val safeBase = if (rollingJumpAmp.isFinite()) max(rollingJumpAmp, 0.06f) else 0.08f
            val ampRatio = safeAmp / safeBase
            val safeLogit = if (neuralRopeLogit.isFinite()) neuralRopeLogit else 0f

            val isTripleUnder =
                (flightMs >= UNIFIED_TU_FLIGHT_MS_WITH_PASSES &&
                    multiPassEvidence >= 3 &&
                    safeAmp >= UNIFIED_TU_MIN_ABS_AMP &&
                    ampRatio >= UNIFIED_TU_AMP_RATIO_WITH_PASSES) ||
                    (flightMs >= UNIFIED_TU_FLIGHT_MS_KINEMATIC &&
                        safeAmp >= max(UNIFIED_TU_MIN_ABS_AMP, 0.16f) &&
                        ampRatio >= UNIFIED_TU_AMP_RATIO_KINEMATIC) ||
                    (neuralReady && neuralRopeIdx == 2 && safeLogit > 1.2f && flightMs >= UNIFIED_TU_FLIGHT_MS_WITH_PASSES)

            if (isTripleUnder) return MultFactor.TRIPLE_UNDER

            val isDoubleUnder =
                (flightMs >= UNIFIED_DU_FLIGHT_MS_WITH_PASSES &&
                    multiPassEvidence >= 2 &&
                    safeAmp >= UNIFIED_DU_MIN_ABS_AMP &&
                    ampRatio >= UNIFIED_DU_AMP_RATIO_WITH_PASSES) ||
                    (flightMs >= UNIFIED_DU_FLIGHT_MS_KINEMATIC &&
                        (multiPassEvidence >= 2 || (safeAmp >= UNIFIED_DU_MIN_ABS_AMP && ampRatio >= UNIFIED_DU_AMP_RATIO_KINEMATIC))) ||
                    (neuralReady && neuralRopeIdx == 1 && safeLogit > 1.0f && ampRatio >= 1.35f)

            return if (isDoubleUnder) MultFactor.DOUBLE_UNDER else MultFactor.SINGLE_UNDER
        }

        /**
         * Writes factorized multiplicity log-odds into a pre-allocated 3-element array
         * `[SINGLE_UNDER, DOUBLE_UNDER, TRIPLE_UNDER]` without heap allocation.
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
            val safeAmp = if (jumpAmplitude.isFinite() && jumpAmplitude > 0f) jumpAmplitude else 0f
            val safeBase = if (rollingJumpAmp.isFinite()) max(rollingJumpAmp, 0.06f) else 0.08f
            val ampRatio = safeAmp / safeBase

            var loSingle = 0.4f
            var loDouble = -1.6f
            var loTriple = -2.6f

            if (flightMs >= UNIFIED_DU_FLIGHT_MS_WITH_PASSES) {
                loDouble += ((flightMs - UNIFIED_DU_FLIGHT_MS_WITH_PASSES) / 90f).coerceIn(0f, 1.8f)
            }
            if (ampRatio >= UNIFIED_DU_AMP_RATIO_WITH_PASSES) {
                loDouble += ((ampRatio - UNIFIED_DU_AMP_RATIO_WITH_PASSES) * 2.4f).coerceIn(0f, 1.8f)
            }
            if (multiPassEvidence >= 2) {
                loDouble += 1.6f
                loSingle -= 0.8f
            }

            if (flightMs >= UNIFIED_TU_FLIGHT_MS_WITH_PASSES) {
                loTriple += ((flightMs - UNIFIED_TU_FLIGHT_MS_WITH_PASSES) / 80f).coerceIn(0f, 2.2f)
            }
            if (ampRatio >= UNIFIED_TU_AMP_RATIO_WITH_PASSES) {
                loTriple += ((ampRatio - UNIFIED_TU_AMP_RATIO_WITH_PASSES) * 2.5f).coerceIn(0f, 2.0f)
            }
            if (multiPassEvidence >= 3) {
                loTriple += 2.2f
                loDouble -= 0.4f
            }

            if (neuralReady && ropeMultLogits != null && ropeMultLogits.size >= 3) {
                val n0 = if (ropeMultLogits[0].isFinite()) ropeMultLogits[0].coerceIn(-4f, 4f) else 0f
                val n1 = if (ropeMultLogits[1].isFinite()) ropeMultLogits[1].coerceIn(-4f, 4f) else 0f
                val n2 = if (ropeMultLogits[2].isFinite()) ropeMultLogits[2].coerceIn(-4f, 4f) else 0f
                loSingle += n0 * 0.45f
                loDouble += n1 * 0.65f
                loTriple += n2 * 0.70f
            }

            outLogOdds[0] = loSingle
            outLogOdds[1] = loDouble
            outLogOdds[2] = loTriple
        }

        internal fun sigmoid(x: Float): Float {
            if (!x.isFinite()) return 0.5f
            val clamped = x.coerceIn(-12f, 12f)
            return (1.0 / (1.0 + exp(-clamped.toDouble()))).toFloat()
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

    // Pre-allocated Zero-GC factorized log-odds buffers (Arm x Leg x Mult x Release)
    private val armLogOdds = FloatArray(ArmFactor.entries.size)
    private val legLogOdds = FloatArray(LegFactor.entries.size)
    private val multLogOdds = FloatArray(MultFactor.entries.size)
    private val releaseLogOdds = FloatArray(ReleaseFactor.entries.size)

    private var crissCrossStreakFrames = 0
    private var eb2dStreakFrames = 0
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

        val lWrist = frame.landmarks[BodyLandmark.LEFT_WRIST]
        val rWrist = frame.landmarks[BodyLandmark.RIGHT_WRIST]
        val lElbow = frame.landmarks[BodyLandmark.LEFT_ELBOW]
        val rElbow = frame.landmarks[BodyLandmark.RIGHT_ELBOW]
        val lShoulder = frame.landmarks[BodyLandmark.LEFT_SHOULDER]
        val rShoulder = frame.landmarks[BodyLandmark.RIGHT_SHOULDER]
        val lKnee = frame.landmarks[BodyLandmark.LEFT_KNEE]
        val rKnee = frame.landmarks[BodyLandmark.RIGHT_KNEE]
        val lHip = frame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = frame.landmarks[BodyLandmark.RIGHT_HIP]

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
        val eb3d = feature.hasWorld3D && abs(wristDiffZNorm) >= 0.35f &&
            feature.wristZOffsetNorm.isFinite() && feature.wristZOffsetNorm >= 0.30f

        // 2) 2D-Live EB path when hasWorld3D == false:
        //    Uses 2D wrist-behind-hip / narrow wrist-X / shoulder-elbow foreshortening geometry proxy
        val eb2dCandidate = if (!feature.hasWorld3D && yawOk && lWrist != null && rWrist != null &&
            lWrist.x.isFinite() && lWrist.y.isFinite() && rWrist.x.isFinite() && rWrist.y.isFinite()
        ) {
            val bothSameSideOfHip = (lWrist.x > hipMidX && rWrist.x > hipMidX) ||
                (lWrist.x < hipMidX && rWrist.x < hipMidX)
            val narrowWristX = wristSpanNorm < EB_2D_MAX_WRIST_SPAN_NORM
            val bothNearHipHeight = abs(lWrist.y - hipMidY) <= torsoScale * EB_2D_MAX_WRIST_HIP_DY_NORM &&
                abs(rWrist.y - hipMidY) <= torsoScale * EB_2D_MAX_WRIST_HIP_DY_NORM

            // Check shoulder-elbow-wrist foreshortening or behind-hip tuck on at least one arm
            val leftBehindProxy = isArmTuckedBehindHip2D(lShoulder, lElbow, lWrist, hipMidX, torsoScale)
            val rightBehindProxy = isArmTuckedBehindHip2D(rShoulder, rElbow, rWrist, hipMidX, torsoScale)
            val oneWristLowConfOccluded = (lWrist.confidence < 0.65f && rWrist.confidence >= 0.78f) ||
                (rWrist.confidence < 0.65f && lWrist.confidence >= 0.78f)

            bothSameSideOfHip && narrowWristX && bothNearHipHeight &&
                (leftBehindProxy || rightBehindProxy || oneWristLowConfOccluded)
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

    /**
     * 2D geometric proxy for an arm tucked behind the back during an EB cross:
     * detects forearm foreshortening relative to upper arm OR elbow pulled close to torso
     * while the wrist crosses behind/near the hip midline.
     */
    private fun isArmTuckedBehindHip2D(
        shoulder: com.jumpropeai.ai.LandmarkPoint?,
        elbow: com.jumpropeai.ai.LandmarkPoint?,
        wrist: com.jumpropeai.ai.LandmarkPoint?,
        hipMidX: Float,
        torsoScale: Float
    ): Boolean {
        if (shoulder == null || elbow == null || wrist == null) return false
        if (!shoulder.x.isFinite() || !shoulder.y.isFinite() ||
            !elbow.x.isFinite() || !elbow.y.isFinite() ||
            !wrist.x.isFinite() || !wrist.y.isFinite()
        ) return false

        val upperArmLen = hypot((elbow.x - shoulder.x).toDouble(), (elbow.y - shoulder.y).toDouble()).toFloat()
        val forearmLen = hypot((wrist.x - elbow.x).toDouble(), (wrist.y - elbow.y).toDouble()).toFloat()
        if (upperArmLen < torsoScale * 0.15f) return false

        val foreshortened = (forearmLen / max(upperArmLen, 1e-3f)) <= EB_2D_FORESHORTEN_RATIO_MAX
        // Elbow stays on its own shoulder side while wrist crosses to the opposite side of hip midline
        val shoulderSide = shoulder.x - hipMidX
        val wristSide = wrist.x - hipMidX
        val crossedBehindMidline = (shoulderSide * wristSide) < 0f && abs(wristSide) <= torsoScale * 0.65f
        val elbowNearTorso = abs(elbow.x - hipMidX) <= torsoScale * 0.55f

        return (foreshortened && crossedBehindMidline) || (crossedBehindMidline && elbowNearTorso)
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

        // Factorized neural primitive posteriors (if not degraded)
        val neuralReady = !temporal.isDegradedFallback
        val armIdx = argMax(temporal.armLogits)
        val legIdx = argMax(temporal.legLogits)
        val ropeIdx = argMax(temporal.ropeMultLogits)

        // 1. Multiplicity Factor (unified threshold contract with KineticTrickCoach)
        val multiPassEvidence = max(audioBurstsInFlight, visualRopePassesInFlight)
        val ropeLogit = if (ropeIdx in temporal.ropeMultLogits.indices) temporal.ropeMultLogits[ropeIdx] else 0f
        fillMultiplicityLogOdds(
            outLogOdds = multLogOdds,
            flightMs = flightMs,
            jumpAmplitude = jumpAmplitude,
            rollingJumpAmp = rollingJumpAmp,
            multiPassEvidence = multiPassEvidence,
            neuralReady = neuralReady,
            ropeMultLogits = temporal.ropeMultLogits
        )
        val multFactor = classifyMultiplicity(
            flightMs = flightMs,
            jumpAmplitude = jumpAmplitude,
            rollingJumpAmp = rollingJumpAmp,
            multiPassEvidence = multiPassEvidence,
            neuralReady = neuralReady,
            neuralRopeIdx = ropeIdx,
            neuralRopeLogit = ropeLogit
        )
        val isTripleUnder = multFactor == MultFactor.TRIPLE_UNDER &&
            (jumpGapMs <= 0L || jumpGapMs >= 580L) && flightMs >= 420L
        val isDoubleUnder = !isTripleUnder && multFactor == MultFactor.DOUBLE_UNDER &&
            (jumpGapMs <= 0L || jumpGapMs >= 490L || flightMs >= 300L)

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

        // 2. Arm Factor log-odds
        armLogOdds[ArmFactor.OPEN.ordinal] = 0.25f
        armLogOdds[ArmFactor.CRISS_CROSS.ordinal] = -1.40f
        armLogOdds[ArmFactor.EB_CROSS.ordinal] = -1.60f
        armLogOdds[ArmFactor.SIDE_SWING.ordinal] = -1.50f
        armLogOdds[ArmFactor.TOAD_ARM.ordinal] = -1.80f

        if (hadCross) armLogOdds[ArmFactor.CRISS_CROSS.ordinal] += 3.10f
        if (hadEbBehindBack) armLogOdds[ArmFactor.EB_CROSS.ordinal] += 3.50f
        if (hadSideSwing && !hadEbBehindBack) armLogOdds[ArmFactor.SIDE_SWING.ordinal] += 2.95f
        if (hadToad) armLogOdds[ArmFactor.TOAD_ARM.ordinal] += 3.80f
        if (neuralReady && temporal.armLogits.size >= 4) {
            val nOpen = sanitizeLogit(temporal.armLogits[0])
            val nCross = sanitizeLogit(temporal.armLogits[1])
            val nEb = sanitizeLogit(temporal.armLogits[2])
            val nSide = sanitizeLogit(temporal.armLogits[3])
            armLogOdds[ArmFactor.OPEN.ordinal] += nOpen * 0.40f
            armLogOdds[ArmFactor.CRISS_CROSS.ordinal] += max(nCross, nEb) * 1.35f
            armLogOdds[ArmFactor.EB_CROSS.ordinal] += nEb * 1.15f
            armLogOdds[ArmFactor.SIDE_SWING.ordinal] += nSide * 1.25f
        }
        val armFactor = ArmFactor.entries[argMax(armLogOdds)]

        // 3. Leg Factor log-odds
        legLogOdds[LegFactor.NEUTRAL.ordinal] = 0.25f
        legLogOdds[LegFactor.BOXER_STEP.ordinal] = -1.30f
        legLogOdds[LegFactor.HIGH_KNEES.ordinal] = -1.40f
        legLogOdds[LegFactor.HEEL_TOE.ordinal] = -1.45f
        legLogOdds[LegFactor.SKIERS.ordinal] = -1.45f

        if (hadBoxer) legLogOdds[LegFactor.BOXER_STEP.ordinal] += 2.60f
        if (hadHighKnee) legLogOdds[LegFactor.HIGH_KNEES.ordinal] += 2.85f
        if (hadHeelToe) legLogOdds[LegFactor.HEEL_TOE.ordinal] += 3.00f
        if (hadSkiers) legLogOdds[LegFactor.SKIERS.ordinal] += 2.75f
        if (neuralReady && temporal.legLogits.size >= 5) {
            legLogOdds[LegFactor.NEUTRAL.ordinal] += sanitizeLogit(temporal.legLogits[0]) * 0.40f
            legLogOdds[LegFactor.BOXER_STEP.ordinal] += sanitizeLogit(temporal.legLogits[1]) * 1.25f
            legLogOdds[LegFactor.HIGH_KNEES.ordinal] += sanitizeLogit(temporal.legLogits[2]) * 1.30f
            legLogOdds[LegFactor.HEEL_TOE.ordinal] += sanitizeLogit(temporal.legLogits[3]) * 1.35f
            legLogOdds[LegFactor.SKIERS.ordinal] += sanitizeLogit(temporal.legLogits[4]) * 1.30f
        }
        val legFactor = LegFactor.entries[argMax(legLogOdds)]

        // 4. Release Factor log-odds (Mic Release)
        releaseLogOdds[ReleaseFactor.HELD.ordinal] = 0.50f
        releaseLogOdds[ReleaseFactor.MIC_RELEASE.ordinal] = -1.80f
        if (hadMicRelease) {
            releaseLogOdds[ReleaseFactor.MIC_RELEASE.ordinal] += 2.40f
            if (cadenceDroppedAndResumed || audioBurstsInFlight == 0) {
                releaseLogOdds[ReleaseFactor.MIC_RELEASE.ordinal] += 1.20f
            }
        }
        val releaseFactor = ReleaseFactor.entries[argMax(releaseLogOdds)]
        val isMicRelease = releaseFactor == ReleaseFactor.MIC_RELEASE
        lastMicReleaseDetected = isMicRelease
        lastArmFactor = armFactor
        lastLegFactor = legFactor
        lastMultFactor = multFactor
        lastReleaseFactor = releaseFactor

        // Zero-GC factorized priority resolution across Tier-A moves
        var top1Move = KineticMove.REGULAR
        var top1Conf = 0.40f
        var top2Move = KineticMove.REGULAR
        var top2Conf = 0.40f

        fun consider(move: KineticMove, score: Float) {
            val s = if (score.isFinite()) score.coerceIn(0f, 0.99f) else 0f
            if (s > top1Conf) {
                top2Move = top1Move
                top2Conf = top1Conf
                top1Move = move
                top1Conf = s
            } else if (s > top2Conf || top2Move == top1Move) {
                top2Move = move
                top2Conf = s
            }
        }

        val neuralCrossConfirm = neuralReady && (armIdx == 1 || armIdx == 2) &&
            temporal.armLogits.size >= 3 && max(temporal.armLogits[1], temporal.armLogits[2]) > 1.1f
        val anyCross = hadEbBehindBack || hadCross || neuralCrossConfirm

        if (isTripleUnder) {
            consider(KineticMove.TRIPLE_UNDER, max(0.94f, sigmoid(multLogOdds[2])))
        }
        val duScore = max(0.90f, sigmoid(multLogOdds[1]).coerceAtMost(0.98f))
        if (isDoubleUnder && anyCross) {
            consider(KineticMove.DOUBLE_UNDER_CROSS, max(0.92f, duScore + 0.015f).coerceAtMost(0.995f))
        }
        if (isDoubleUnder) {
            consider(KineticMove.DOUBLE_UNDER, duScore)
        }
        if (hadToad) {
            consider(KineticMove.TOAD, max(0.88f, sigmoid(armLogOdds[ArmFactor.TOAD_ARM.ordinal])))
        }
        if (hadEbBehindBack) {
            consider(KineticMove.CRISS_CROSS, max(0.88f, sigmoid(armLogOdds[ArmFactor.EB_CROSS.ordinal])))
        } else if (hadCross || neuralCrossConfirm) {
            consider(KineticMove.CRISS_CROSS, max(0.86f, sigmoid(armLogOdds[ArmFactor.CRISS_CROSS.ordinal])))
        }
        if (hadSideSwing || (neuralReady && armIdx == 3 && temporal.armLogits.size > 3 && temporal.armLogits[3] > 1.1f)) {
            consider(KineticMove.SIDE_SWING, max(0.82f, sigmoid(armLogOdds[ArmFactor.SIDE_SWING.ordinal])))
        }
        if (hadHeelToe || (neuralReady && legIdx == 3 && temporal.legLogits.size > 3 && temporal.legLogits[3] > 1.1f)) {
            consider(KineticMove.HEEL_TOE, max(0.80f, sigmoid(legLogOdds[LegFactor.HEEL_TOE.ordinal])))
        }
        if (hadHighKnee || (neuralReady && legIdx == 2 && temporal.legLogits.size > 2 && temporal.legLogits[2] > 1.1f)) {
            consider(KineticMove.HIGH_KNEES, max(0.78f, sigmoid(legLogOdds[LegFactor.HIGH_KNEES.ordinal])))
        }
        if (hadSkiers || (neuralReady && legIdx == 4 && temporal.legLogits.size > 4 && temporal.legLogits[4] > 1.1f)) {
            consider(KineticMove.SKIERS, max(0.76f, sigmoid(legLogOdds[LegFactor.SKIERS.ordinal])))
        }
        if (hadBoxer || (neuralReady && legIdx == 1 && temporal.legLogits.size > 1 && temporal.legLogits[1] > 1.0f)) {
            consider(KineticMove.BOXER_STEP, max(0.74f, sigmoid(legLogOdds[LegFactor.BOXER_STEP.ordinal])))
        }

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

    private fun sanitizeLogit(v: Float): Float = if (v.isFinite()) v.coerceIn(-5f, 5f) else 0f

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
