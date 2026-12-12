package com.jumpropeai.ai.trick

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import kotlin.math.abs
import kotlin.math.max

data class TrickPrediction(
    val top1: KineticMove,
    val top1Confidence: Float,
    val top2: KineticMove,
    val top2Confidence: Float,
    val usedWorld3D: Boolean
)

/**
 * AI Engine v18 — Tier-A 10-Trick Classifier (+ 3D-gated `EB_CROSS` disambiguator).
 *
 * Fixes all six concrete v17 `KineticTrickCoach` defects:
 * 1. `EB_CROSS` uses torso-normalized `torsoNormalizedZ` gated on `hasWorld3D == true` (never raw pixel Z).
 * 2. Criss-cross requires `wristsCrossedNow && crissCrossStreakFrames >= 2` (removing the `||` single-frame bypass).
 * 3. Freezes `rollingJumpAmp` baseline updates during `DOUBLE_UNDER`/`TRIPLE_UNDER` streaks so consecutive reps do not drift to `REGULAR`.
 * 4. Uses a 128-frame time-indexed ring buffer (`>= 2s` at 60 FPS) instead of `BUF_SIZE = 32`.
 * 5. Supports 45° diagonal camera angles (`yawRatio >= 0.24f`) via wrist-to-hip crossing trajectory.
 * 6. Implements true arm-under-leg `TOAD` geometry (wrist Y below raised knee Y + contralateral crossing) and complete `reset()`.
 *
 * Hides the 5 unimplemented `KineticMove` enum values (`BACKWARD_SKIP`, `BELL_JUMP`, `SPIN_360`,
 * `SHUFFLE_POLLY_POCKET`, `SHUFFLE_KICK_BALL_CHANGE`) from active output while retaining enum compatibility.
 */
class TrickClassifier {

    companion object {
        const val RING_SIZE = 128 // >= 2.1s at 60 FPS
        const val PEAK_WINDOW_MS = 130L
        const val DIAGONAL_YAW_MIN = 0.24f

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
    }

    private val ringTs = LongArray(RING_SIZE)
    private val ringCrossed = BooleanArray(RING_SIZE)
    private val ringHighKnee = BooleanArray(RING_SIZE)
    private val ringToadGeom = BooleanArray(RING_SIZE)
    private val ringSideSwing = BooleanArray(RING_SIZE)
    private val ringHeelToe = BooleanArray(RING_SIZE)
    private val ringBoxer = BooleanArray(RING_SIZE)
    private val ringSkiers = BooleanArray(RING_SIZE)
    private val ringEbBehindBack = BooleanArray(RING_SIZE)
    private var ringCursor = 0
    private var ringCount = 0

    private var crissCrossStreakFrames = 0
    private var rollingJumpAmp = 0.14f
    private var consecutiveMultiUnderStreak = 0
    private var prevHipCenterX = Float.NaN
    private var prevHipTsMs = -1L

    var lastEbCrossDisambiguated: Boolean = false
        private set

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
        ringCursor = 0
        ringCount = 0
        crissCrossStreakFrames = 0
        rollingJumpAmp = 0.14f
        consecutiveMultiUnderStreak = 0
        prevHipCenterX = Float.NaN
        prevHipTsMs = -1L
        lastEbCrossDisambiguated = false
    }

    fun observeFrame(frame: PoseFrame, feature: FeatureFrame) {
        val ch = feature.channels
        val yawOk = ch[13] >= DIAGONAL_YAW_MIN

        // Bug Fix #2: Strict 2-frame debounce for Criss-Cross (`&&`, never `||`)
        val wristsCrossedNow = yawOk && ch[11] < -0.10f
        if (wristsCrossedNow) crissCrossStreakFrames++ else crissCrossStreakFrames = 0
        val debouncedCross = wristsCrossedNow && crissCrossStreakFrames >= 2

        // High Knees: strong knee flexion or high vertical knee lift
        val highKnee = max(ch[5], ch[6]) > 1.05f || abs(ch[7]) > 0.28f

        // Bug Fix #6: True arm-under-leg TOAD geometry (wrist below raised knee + contralateral crossing)
        val lWrist = frame.landmarks[BodyLandmark.LEFT_WRIST]
        val rWrist = frame.landmarks[BodyLandmark.RIGHT_WRIST]
        val lKnee = frame.landmarks[BodyLandmark.LEFT_KNEE]
        val rKnee = frame.landmarks[BodyLandmark.RIGHT_KNEE]
        val toadGeom = debouncedCross && highKnee && (
            (lWrist != null && rKnee != null && lWrist.y >= rKnee.y - feature.torsoScalePx * 0.12f) ||
                (rWrist != null && lKnee != null && rWrist.y >= lKnee.y - feature.torsoScalePx * 0.12f)
            )

        // [CAM-02] 3D behind-the-back EB wrap disambiguation (never confuses EB wrap with 2D Side Swing)
        val ebBehindBack = feature.hasWorld3D && abs(ch[12]) >= 0.35f && feature.wristZOffsetNorm >= 0.30f

        // Side Swing: both wrists displaced together to one side of hip midline
        val lHip = frame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = frame.landmarks[BodyLandmark.RIGHT_HIP]
        val hipMidX = if (lHip != null && rHip != null) 0.5f * (lHip.x + rHip.x) else frame.imageWidth * 0.5f
        val sideSwing = yawOk && !ebBehindBack && lWrist != null && rWrist != null && ch[10] < 0.55f && (
            (lWrist.x > hipMidX && rWrist.x > hipMidX) || (lWrist.x < hipMidX && rWrist.x < hipMidX)
            )

        // Heel-Toe: strong opposite foot-triangle pitch contrast
        val heelToe = abs(ch[8] - ch[9]) > 0.24f

        // Boxer Step: alternating ankle height shift with low vertical bounce
        val boxer = abs(ch[4]) > 0.11f && !highKnee && !heelToe

        // Skiers: FPS-normalized lateral hip speed relative to torso scale (resets across tracking gaps)
        val dtMs = if (prevHipTsMs >= 0L) feature.timestampMs - prevHipTsMs else -1L
        val skiers = if (prevHipCenterX.isFinite() && dtMs in 1L..250L) {
            val dtSec = (dtMs / 1000f).coerceAtLeast(0.010f)
            val lateralSpeed = (abs(hipMidX - prevHipCenterX) / max(feature.torsoScalePx, 24f)) / dtSec
            lateralSpeed > 4.8f
        } else {
            false
        }
        prevHipCenterX = if (lHip != null && rHip != null) hipMidX else Float.NaN
        prevHipTsMs = if (lHip != null && rHip != null) feature.timestampMs else -1L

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

        ringCursor = (ringCursor + 1) % RING_SIZE
        if (ringCount < RING_SIZE) ringCount++
    }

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
            }
        }
        lastEbCrossDisambiguated = hadEbBehindBack

        // Factorized neural primitive posteriors (if not degraded)
        val neuralReady = !temporal.isDegradedFallback
        val armIdx = argMax(temporal.armLogits)
        val legIdx = argMax(temporal.legLogits)
        val ropeIdx = argMax(temporal.ropeMultLogits)

        // Rope multiplicity (Double Under / Triple Under) with frozen rollingJumpAmp during streaks!
        val ampRatio = jumpAmplitude / max(rollingJumpAmp, 0.08f)
        val multiPassEvidence = max(audioBurstsInFlight, visualRopePassesInFlight)
        val isTripleUnder = (flightMs >= 460L && multiPassEvidence >= 3) ||
            (neuralReady && ropeIdx == 2 && temporal.ropeMultLogits[2] > 1.2f && flightMs >= 420L)
        val isDoubleUnder = !isTripleUnder && (
            (flightMs >= 320L && (multiPassEvidence >= 2 || ampRatio >= 1.45f)) ||
                (neuralReady && ropeIdx == 1 && temporal.ropeMultLogits[1] > 1.0f && ampRatio >= 1.35f)
            )

        // Bug Fix #3: Freeze rollingJumpAmp during DU/TU streaks so consecutive reps never degrade!
        if (isDoubleUnder || isTripleUnder) {
            consecutiveMultiUnderStreak++
        } else {
            consecutiveMultiUnderStreak = 0
            if (jumpAmplitude > 0.04f) {
                rollingJumpAmp = rollingJumpAmp * 0.88f + jumpAmplitude * 0.12f
            }
        }

        // Zero-GC priority resolution across Tier-A 10 tricks (arm logit index 2 folded into CRISS_CROSS)
        var top1Move = KineticMove.REGULAR
        var top1Conf = 0.40f
        var top2Move = KineticMove.REGULAR
        var top2Conf = 0.40f

        fun consider(move: KineticMove, score: Float) {
            if (score > top1Conf) {
                top2Move = top1Move
                top2Conf = top1Conf
                top1Move = move
                top1Conf = score
            } else if (score > top2Conf || top2Move == top1Move) {
                top2Move = move
                top2Conf = score
            }
        }

        if (isTripleUnder) consider(KineticMove.TRIPLE_UNDER, 0.94f)
        if (isDoubleUnder) consider(KineticMove.DOUBLE_UNDER, 0.90f)
        if (hadToad) consider(KineticMove.TOAD, 0.88f)
        val neuralCrossConfirm = neuralReady && (armIdx == 1 || armIdx == 2) &&
            max(temporal.armLogits[1], temporal.armLogits[2]) > 1.1f
        if (hadEbBehindBack) {
            consider(KineticMove.CRISS_CROSS, 0.88f)
        } else if (hadCross || neuralCrossConfirm) {
            consider(KineticMove.CRISS_CROSS, 0.86f)
        }
        if (hadSideSwing || (neuralReady && armIdx == 3 && temporal.armLogits[3] > 1.1f)) {
            consider(KineticMove.SIDE_SWING, 0.82f)
        }
        if (hadHeelToe || (neuralReady && legIdx == 3 && temporal.legLogits[3] > 1.1f)) {
            consider(KineticMove.HEEL_TOE, 0.80f)
        }
        if (hadHighKnee || (neuralReady && legIdx == 2 && temporal.legLogits[2] > 1.1f)) {
            consider(KineticMove.HIGH_KNEES, 0.78f)
        }
        if (hadSkiers || (neuralReady && legIdx == 4 && temporal.legLogits[4] > 1.1f)) {
            consider(KineticMove.SKIERS, 0.76f)
        }
        if (hadBoxer || (neuralReady && legIdx == 1 && temporal.legLogits[1] > 1.0f)) {
            consider(KineticMove.BOXER_STEP, 0.74f)
        }

        return TrickPrediction(
            top1 = top1Move,
            top1Confidence = top1Conf,
            top2 = top2Move,
            top2Confidence = top2Conf,
            usedWorld3D = hasWorld3D
        )
    }

    private fun argMax(arr: FloatArray): Int {
        var best = 0
        for (i in 1 until arr.size) if (arr[i] > arr[best]) best = i
        return best
    }
}
