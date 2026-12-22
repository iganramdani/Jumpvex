package com.jumpropeai.ai

import com.jumpropeai.ai.trick.MultFactor
import com.jumpropeai.ai.trick.TrickClassifier
import com.jumpropeai.audio.FluxSample
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sign
import kotlin.math.sqrt

enum class KineticMove(val label: String, val isShuffle: Boolean = false) {
    REGULAR("Regular"),
    BOXER_STEP("Boxer Step"),
    HEEL_TOE("Heel-Toe"),
    CRISS_CROSS("Criss-Cross"),
    DOUBLE_UNDER("Double Under"),
    TRIPLE_UNDER("Triple Under"),
    HIGH_KNEES("High Knees"),
    SIDE_SWING("Side Swing"),
    TOAD("Toad"),
    BACKWARD_SKIP("Backward Skip"),
    DOUBLE_UNDER_CROSS("DU Criss-Cross"),
    SKIERS("Skiers"),
    BELL_JUMP("Bell Jump"),
    SPIN_360("360° Spin"),
    SHUFFLE_RUNNING_MAN("Running Man", isShuffle = true),
    SHUFFLE_T_STEP("T-Step", isShuffle = true),
    SHUFFLE_CHARLESTON("Charleston", isShuffle = true),
    SHUFFLE_POLLY_POCKET("Polly Pocket", isShuffle = true),
    SHUFFLE_KICK_BALL_CHANGE("Kick-Ball-Change", isShuffle = true)
}

data class TripAutopsyResult(
    val causeCode: String,
    val headline: String,
    val coachingFix: String
)

data class FormCoachSnapshot(
    val overallScore: Int = 0,
    val postureScore: Int = 0,
    val handSymmetryScore: Int = 0,
    val rhythmConsistencyScore: Int = 0,
    val landingSoftnessScore: Int = 0,
    val coachingTip: String = "Start moving for live AI Form Coach",
    val sampleCount: Int = 0
)

data class KineticFrameResult(
    val currentMove: KineticMove,
    val shuffleStepDetected: Boolean,
    val shuffleStepTimestampMs: Long,
    val formSnapshot: FormCoachSnapshot,
    val moveCounts: Map<KineticMove, Int>,
    val comboCount: Int = 0
)

/**
 * Jumpvex AI Engine v20 ([AI-20]) - Unified Factorized Kinetic Trick Coach,
 * Peak-Aligned Foot-Triangle Classifier, 2D-Live EB & Mic Release Detector,
 * Authentic Melbourne Shuffle Engine & 3D Form Coach (Zero-GC).
 *
 * Shares Double-Under / Triple-Under flight-time & amplitude thresholds and peak windowing
 * directly with [TrickClassifier] so Live and Studio trick detection never conflict.
 */
class KineticTrickCoach {

    private companion object {
        const val BUF_SIZE = 64
        const val MIN_CONF = 0.45f
        const val FOOT_MIN_CONF = 0.40f
        const val FRONT_VIEW_MIN_SH_RATIO = 0.40f
        const val SHUFFLE_REFRACTORY_MS = 250L
    }

    // Reusable primitive circular buffers (Zero-GC hot path)
    private val timesMs = LongArray(BUF_SIZE)
    private val leftAnkleX = FloatArray(BUF_SIZE)
    private val leftAnkleY = FloatArray(BUF_SIZE)
    private val rightAnkleX = FloatArray(BUF_SIZE)
    private val rightAnkleY = FloatArray(BUF_SIZE)
    private val leftFootYawBuf = FloatArray(BUF_SIZE)
    private val rightFootYawBuf = FloatArray(BUF_SIZE)
    private val leftFootPitchBuf = FloatArray(BUF_SIZE)
    private val rightFootPitchBuf = FloatArray(BUF_SIZE)
    private val hasBothFeetBuf = BooleanArray(BUF_SIZE)
    private val crossMetricBuf = FloatArray(BUF_SIZE)
    private val minKneeLiftBuf = FloatArray(BUF_SIZE)
    private val kneeAsymBuf = FloatArray(BUF_SIZE)
    private val hipXBuf = FloatArray(BUF_SIZE)
    private val hipYBuf = FloatArray(BUF_SIZE)
    private val wristMidXBuf = FloatArray(BUF_SIZE)
    private val wristMidYBuf = FloatArray(BUF_SIZE)
    private val eb2dBuf = BooleanArray(BUF_SIZE)
    private val micReleaseBuf = BooleanArray(BUF_SIZE)
    private var bufHead = 0
    private var bufCount = 0

    // Jump / step rolling stats
    private val intervalBuf = FloatArray(16)
    private var intervalHead = 0
    private var intervalCount = 0
    private var lastEventTimeMs = -1L
    private var lastJumpAcceptedMs = -10_000L

    private var baselineJumpCount = 0
    private var rollingJumpAmp = 0.08f
    private var airborneStartMs = -1L
    private var lastAirborneDurationMs = 0L

    // Real-data temporal confirmation states (eliminate 1-frame noise)
    private var crissCrossStreakFrames = 0
    private var eb2dStreakFrames = 0
    private var lastBoxerAnkleSign = 0
    private var boxerFlipConfirmCount = 0
    private var sideSwingCooldownUntilMs = 0L

    // Mic Release tracking primitives (Zero-GC)
    private var prevLWristX = Float.NaN
    private var prevLWristY = Float.NaN
    private var prevRWristX = Float.NaN
    private var prevRWristY = Float.NaN
    private var prevWristTsMs = -1L

    @Volatile
    var lastEbCross2dLive: Boolean = false
        private set

    @Volatile
    var lastMicReleaseDetected: Boolean = false
        private set

    // Shuffle 2-beat confirmation state (rejects walking false positives)
    private var lastShuffleCandidateMs = -10_000L
    private var pendingShuffleMove: KineticMove? = null
    private var lastShuffleStepMs = -10_000L
    private var prevAnkleSep = 0f
    private var prevAnkleSepVel = 0f
    private var prevToeInOut = 0f
    private var charlestonTwistCount = 0
    private var lastCharlestonTwistMs = -10_000L

    // Combo chain tracker
    private var prevNonRegularMove: KineticMove? = null
    @Volatile
    var comboCount: Int = 0
        private set

    // AI Engine v15 Trip Root-Cause Autopsy telemetry (Zero-GC)
    private var lastWristDyNorm: Float = 0f
    private var lastWristSpanRatio: Float = 1.0f
    private var lastJumpClearanceRatio: Float = 1.0f
    private var lastCrossFrameMs: Long = -10_000L
    @Volatile
    var lastTripAutopsy: TripAutopsyResult? = null
        private set

    // Form coach running averages
    private var postureAccum = 0f
    private var handAccum = 0f
    private var softnessAccum = 0f
    private var formSamples = 0
    private var lastFormTip = "Start moving for live AI Form Coach"

    // Zero-GC cached immutable snapshots (rebuilt ONLY when a move or form sample changes)
    private var cachedFormSnapshot = FormCoachSnapshot()
    private var cachedMoveCounts: Map<KineticMove, Int> = emptyMap()

    // Zero-GC last-frame kinematic telemetry (read by optional SessionDiagnosticLogger)
    var lastShRatio: Float = 0f; private set
    var lastAnkSep: Float = 0f; private set
    var lastAnkDy: Float = 0f; private set
    var lastKnAsym: Float = 0f; private set
    var lastVLxTimesVRx: Float = 0f; private set
    var lastHipVx: Float = 0f; private set
    var lastHipStd: Float = 0f; private set
    var lastLPitch: Float = 0f; private set
    var lastRPitch: Float = 0f; private set
    var lastVYawL: Float = 0f; private set
    var lastVYawR: Float = 0f; private set

    // Current move & fixed enum counters
    private var currentMove: KineticMove = KineticMove.REGULAR
    private val moveCounter = IntArray(KineticMove.entries.size)

    @Synchronized
    fun reset() {
        bufHead = 0
        bufCount = 0
        eb2dBuf.fill(false)
        micReleaseBuf.fill(false)
        intervalHead = 0
        intervalCount = 0
        lastEventTimeMs = -1L
        lastJumpAcceptedMs = -10_000L
        baselineJumpCount = 0
        rollingJumpAmp = 0.08f
        airborneStartMs = -1L
        lastAirborneDurationMs = 0L
        crissCrossStreakFrames = 0
        eb2dStreakFrames = 0
        lastBoxerAnkleSign = 0
        boxerFlipConfirmCount = 0
        sideSwingCooldownUntilMs = 0L
        prevLWristX = Float.NaN
        prevLWristY = Float.NaN
        prevRWristX = Float.NaN
        prevRWristY = Float.NaN
        prevWristTsMs = -1L
        lastEbCross2dLive = false
        lastMicReleaseDetected = false
        lastShuffleCandidateMs = -10_000L
        pendingShuffleMove = null
        lastShuffleStepMs = -10_000L
        prevAnkleSep = 0f
        prevAnkleSepVel = 0f
        prevToeInOut = 0f
        charlestonTwistCount = 0
        lastCharlestonTwistMs = -10_000L
        prevNonRegularMove = null
        comboCount = 0
        lastWristDyNorm = 0f
        lastWristSpanRatio = 1.0f
        lastJumpClearanceRatio = 1.0f
        lastCrossFrameMs = -10_000L
        lastTripAutopsy = null
        postureAccum = 0f
        handAccum = 0f
        softnessAccum = 0f
        formSamples = 0
        lastFormTip = "Start moving for live AI Form Coach"
        cachedFormSnapshot = FormCoachSnapshot()
        cachedMoveCounts = emptyMap()
        lastShRatio = 0f; lastAnkSep = 0f; lastAnkDy = 0f; lastKnAsym = 0f
        lastVLxTimesVRx = 0f; lastHipVx = 0f; lastHipStd = 0f
        lastLPitch = 0f; lastRPitch = 0f; lastVYawL = 0f; lastVYawR = 0f
        currentMove = KineticMove.REGULAR
        moveCounter.fill(0)
    }

    @Synchronized
    fun snapshotMoveCounts(): Map<KineticMove, Int> = cachedMoveCounts

    private fun rebuildMoveCountsCache() {
        val map = LinkedHashMap<KineticMove, Int>()
        for (move in KineticMove.entries) {
            val c = moveCounter[move.ordinal]
            if (c > 0) map[move] = c
        }
        cachedMoveCounts = map
    }

    @Synchronized
    fun currentFormSnapshot(): FormCoachSnapshot = cachedFormSnapshot

    private fun rebuildFormSnapshotCache() {
        if (formSamples == 0) {
            cachedFormSnapshot = FormCoachSnapshot()
            return
        }
        val posture = (postureAccum / formSamples).roundToInt().coerceIn(0, 100)
        val hands = (handAccum / formSamples).roundToInt().coerceIn(0, 100)
        val softness = (softnessAccum / formSamples).roundToInt().coerceIn(0, 100)
        val rhythm = computeRhythmConsistency()
        val overall = (posture * 0.28f + hands * 0.27f + rhythm * 0.25f + softness * 0.20f)
            .roundToInt()
            .coerceIn(0, 100)

        cachedFormSnapshot = FormCoachSnapshot(
            overallScore = overall,
            postureScore = posture,
            handSymmetryScore = hands,
            rhythmConsistencyScore = rhythm,
            landingSoftnessScore = softness,
            coachingTip = lastFormTip,
            sampleCount = formSamples
        )
    }

    @Synchronized
    fun processFrame(
        frame: PoseFrame,
        isAirborne: Boolean,
        jumpAccepted: Boolean,
        jumpAmplitude: Float,
        audioHistory: List<FluxSample>,
        isShuffleMode: Boolean,
        jumpPeakTimeMs: Long = frame.timestampMs,
        visualRopePassesInFlight: Int = 0
    ): KineticFrameResult {
        val nowMs = frame.timestampMs
        val lm = frame.landmarks

        val lShoulder = lm[BodyLandmark.LEFT_SHOULDER]
        val rShoulder = lm[BodyLandmark.RIGHT_SHOULDER]
        val lHip = lm[BodyLandmark.LEFT_HIP]
        val rHip = lm[BodyLandmark.RIGHT_HIP]

        if (lShoulder == null || rShoulder == null || lHip == null || rHip == null ||
            lShoulder.confidence < MIN_CONF || rShoulder.confidence < MIN_CONF ||
            lHip.confidence < MIN_CONF || rHip.confidence < MIN_CONF ||
            !lShoulder.x.isFinite() || !lShoulder.y.isFinite() ||
            !rShoulder.x.isFinite() || !rShoulder.y.isFinite() ||
            !lHip.x.isFinite() || !lHip.y.isFinite() ||
            !rHip.x.isFinite() || !rHip.y.isFinite()
        ) {
            return KineticFrameResult(
                currentMove = currentMove,
                shuffleStepDetected = false,
                shuffleStepTimestampMs = 0L,
                formSnapshot = currentFormSnapshot(),
                moveCounts = snapshotMoveCounts(),
                comboCount = comboCount
            )
        }

        val shoulderMidX = (lShoulder.x + rShoulder.x) * 0.5f
        val shoulderMidY = (lShoulder.y + rShoulder.y) * 0.5f
        val shoulderMidZ = (lShoulder.z + rShoulder.z) * 0.5f
        val hipMidX = (lHip.x + rHip.x) * 0.5f
        val hipMidY = (lHip.y + rHip.y) * 0.5f
        val hipMidZ = (lHip.z + rHip.z) * 0.5f
        val torsoH = max(1e-3f, abs(hipMidY - shoulderMidY))
        val shoulderDir = lShoulder.x - rShoulder.x
        val shoulderSpan = abs(shoulderDir)
        val isFrontFacing = (shoulderSpan / torsoH) >= FRONT_VIEW_MIN_SH_RATIO

        val lElbow = lm[BodyLandmark.LEFT_ELBOW]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val rElbow = lm[BodyLandmark.RIGHT_ELBOW]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val lWrist = lm[BodyLandmark.LEFT_WRIST]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val rWrist = lm[BodyLandmark.RIGHT_WRIST]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val lKnee = lm[BodyLandmark.LEFT_KNEE]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val rKnee = lm[BodyLandmark.RIGHT_KNEE]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val lAnkle = lm[BodyLandmark.LEFT_ANKLE]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val rAnkle = lm[BodyLandmark.RIGHT_ANKLE]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val lHeel = lm[BodyLandmark.LEFT_HEEL]?.takeIf { it.confidence >= FOOT_MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val rHeel = lm[BodyLandmark.RIGHT_HEEL]?.takeIf { it.confidence >= FOOT_MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val lToe = lm[BodyLandmark.LEFT_FOOT_INDEX]?.takeIf { it.confidence >= FOOT_MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val rToe = lm[BodyLandmark.RIGHT_FOOT_INDEX]?.takeIf { it.confidence >= FOOT_MIN_CONF && it.x.isFinite() && it.y.isFinite() }
        val nose = lm[BodyLandmark.NOSE]?.takeIf { it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }

        // Track airborne duration for Double & Triple Under detection
        if (isAirborne) {
            if (airborneStartMs < 0L) airborneStartMs = nowMs
        } else if (airborneStartMs >= 0L) {
            lastAirborneDurationMs = nowMs - airborneStartMs
            airborneStartMs = -1L
        }
        val activeFlightMs = if (isAirborne && airborneStartMs >= 0L) {
            (nowMs - airborneStartMs).coerceAtLeast(0L)
        } else {
            lastAirborneDurationMs
        }

        val prevIdx = if (bufCount > 0) (bufHead - 1 + BUF_SIZE) % BUF_SIZE else -1
        val dtSec = if (prevIdx >= 0) ((nowMs - timesMs[prevIdx]).coerceIn(10L, 250L)) / 1000f else 0.033f

        val lAx = lAnkle?.x ?: (hipMidX - shoulderSpan * 0.35f)
        val lAy = lAnkle?.y ?: (hipMidY + torsoH * 1.45f)
        val rAx = rAnkle?.x ?: (hipMidX + shoulderSpan * 0.35f)
        val rAy = rAnkle?.y ?: (hipMidY + torsoH * 1.45f)
        val wMidX = if (lWrist != null && rWrist != null) (lWrist.x + rWrist.x) * 0.5f else hipMidX
        val wMidY = if (lWrist != null && rWrist != null) (lWrist.y + rWrist.y) * 0.5f else hipMidY

        // Full Heel-to-Toe Foot-Triangle Kinematics
        val hasLeftFoot = lHeel != null && lToe != null
        val hasRightFoot = rHeel != null && rToe != null
        val hasBothFeet = hasLeftFoot && hasRightFoot

        val lFootPitch = if (lToe != null && lHeel != null) (lToe.y - lHeel.y) / torsoH else 0.16f
        val rFootPitch = if (rToe != null && rHeel != null) (rToe.y - rHeel.y) / torsoH else 0.16f
        val lFootYaw = if (lToe != null && lHeel != null) (lToe.x - lHeel.x) / torsoH else 0f
        val rFootYaw = if (rToe != null && rHeel != null) (rToe.x - rHeel.x) / torsoH else 0f

        val instCrossMetric = if (isFrontFacing && lWrist != null && rWrist != null && shoulderSpan > 1e-3f) {
            ((lWrist.x - rWrist.x) * sign(shoulderDir)) / shoulderSpan
        } else {
            1f
        }
        val instMinKneeLift = if (lKnee != null && rKnee != null) {
            min((lKnee.y - hipMidY) / torsoH, (rKnee.y - hipMidY) / torsoH)
        } else {
            1f
        }
        val knAsymVal = if (lKnee != null && rKnee != null) abs(lKnee.y - rKnee.y) / torsoH else 0f

        val vLx = if (prevIdx >= 0) (lAx - leftAnkleX[prevIdx]) / (torsoH * dtSec) else 0f
        val vLy = if (prevIdx >= 0) (lAy - leftAnkleY[prevIdx]) / (torsoH * dtSec) else 0f
        val vRx = if (prevIdx >= 0) (rAx - rightAnkleX[prevIdx]) / (torsoH * dtSec) else 0f
        val vRy = if (prevIdx >= 0) (rAy - rightAnkleY[prevIdx]) / (torsoH * dtSec) else 0f
        val vYawL = if (prevIdx >= 0 && hasLeftFoot) (lFootYaw - leftFootYawBuf[prevIdx]) / dtSec else 0f
        val vYawR = if (prevIdx >= 0 && hasRightFoot) (rFootYaw - rightFootYawBuf[prevIdx]) / dtSec else 0f
        val hipVx = if (prevIdx >= 0) (hipMidX - hipXBuf[prevIdx]) / (torsoH * dtSec) else 0f
        val wristSpeed = if (prevIdx >= 0) {
            val dwx = (wMidX - wristMidXBuf[prevIdx]) / (torsoH * dtSec)
            val dwy = (wMidY - wristMidYBuf[prevIdx]) / (torsoH * dtSec)
            sqrt(dwx * dwx + dwy * dwy)
        } else {
            0f
        }

        // [AI-20] 2D-Live EB (Behind-the-Back Cross) geometry proxy
        val eb2dCandidate = if (isFrontFacing && shoulderSpan >= torsoH * 0.55f && lWrist != null && rWrist != null && shoulderSpan > 1e-3f) {
            val wristSpanNorm = abs(lWrist.x - rWrist.x) / shoulderSpan
            val bothSameSide = (lWrist.x > hipMidX && rWrist.x > hipMidX) ||
                (lWrist.x < hipMidX && rWrist.x < hipMidX)
            val nearHipHeight = abs(lWrist.y - hipMidY) <= torsoH * TrickClassifier.EB_2D_MAX_WRIST_HIP_DY_NORM &&
                abs(rWrist.y - hipMidY) <= torsoH * TrickClassifier.EB_2D_MAX_WRIST_HIP_DY_NORM
            val leftBehind = isArmTuckedBehindHip2D(lShoulder, lElbow, lWrist, hipMidX, torsoH)
            val rightBehind = isArmTuckedBehindHip2D(rShoulder, rElbow, rWrist, hipMidX, torsoH)
            bothSameSide && wristSpanNorm < TrickClassifier.EB_2D_MAX_WRIST_SPAN_NORM &&
                nearHipHeight && (leftBehind || rightBehind)
        } else {
            false
        }
        if (eb2dCandidate) eb2dStreakFrames++ else eb2dStreakFrames = 0
        val isEb2dNow = eb2dCandidate && eb2dStreakFrames >= TrickClassifier.UNIFIED_EB_2D_DEBOUNCE_FRAMES

        // [AI-20] Mic Release frame kinematics
        val wristDtMs = if (prevWristTsMs >= 0L) nowMs - prevWristTsMs else -1L
        val isMicReleaseNow = if (lWrist != null && rWrist != null &&
            prevLWristX.isFinite() && prevLWristY.isFinite() &&
            prevRWristX.isFinite() && prevRWristY.isFinite() &&
            wristDtMs in 1L..250L && shoulderSpan > 1e-3f
        ) {
            val wDtSec = (wristDtMs / 1000f).coerceAtLeast(0.010f)
            val lDrop = ((lWrist.y - prevLWristY) / torsoH) / wDtSec
            val rDrop = ((rWrist.y - prevRWristY) / torsoH) / wDtSec
            val lLat = (abs(lWrist.x - prevLWristX) / torsoH) / wDtSec
            val rLat = (abs(rWrist.x - prevRWristX) / torsoH) / wDtSec
            val lAnchor = abs(lWrist.y - hipMidY) / torsoH <= TrickClassifier.MIC_RELEASE_ANCHOR_MAX_DY_NORM &&
                abs(lDrop) < 1.2f
            val rAnchor = abs(rWrist.y - hipMidY) / torsoH <= TrickClassifier.MIC_RELEASE_ANCHOR_MAX_DY_NORM &&
                abs(rDrop) < 1.2f
            val asymY = abs(lWrist.y - rWrist.y) / torsoH
            val spanNorm = abs(lWrist.x - rWrist.x) / shoulderSpan
            val rRel = lAnchor &&
                (rDrop >= TrickClassifier.MIC_RELEASE_MIN_DROP_SPEED || rLat >= TrickClassifier.MIC_RELEASE_MIN_LAT_SPEED) &&
                (asymY >= TrickClassifier.MIC_RELEASE_MIN_WRIST_ASYM_Y || spanNorm >= TrickClassifier.MIC_RELEASE_MIN_WRIST_SPAN)
            val lRel = rAnchor &&
                (lDrop >= TrickClassifier.MIC_RELEASE_MIN_DROP_SPEED || lLat >= TrickClassifier.MIC_RELEASE_MIN_LAT_SPEED) &&
                (asymY >= TrickClassifier.MIC_RELEASE_MIN_WRIST_ASYM_Y || spanNorm >= TrickClassifier.MIC_RELEASE_MIN_WRIST_SPAN)
            rRel || lRel
        } else {
            false
        }
        if (lWrist != null && rWrist != null) {
            prevLWristX = lWrist.x
            prevLWristY = lWrist.y
            prevRWristX = rWrist.x
            prevRWristY = rWrist.y
            prevWristTsMs = nowMs
        }

        // Store frame into Zero-GC circular buffers BEFORE peak-window evaluation
        timesMs[bufHead] = nowMs
        leftAnkleX[bufHead] = lAx
        leftAnkleY[bufHead] = lAy
        rightAnkleX[bufHead] = rAx
        rightAnkleY[bufHead] = rAy
        leftFootYawBuf[bufHead] = lFootYaw
        rightFootYawBuf[bufHead] = rFootYaw
        leftFootPitchBuf[bufHead] = lFootPitch
        rightFootPitchBuf[bufHead] = rFootPitch
        hasBothFeetBuf[bufHead] = hasBothFeet
        crossMetricBuf[bufHead] = instCrossMetric
        minKneeLiftBuf[bufHead] = instMinKneeLift
        kneeAsymBuf[bufHead] = knAsymVal
        hipXBuf[bufHead] = hipMidX
        hipYBuf[bufHead] = hipMidY
        wristMidXBuf[bufHead] = wMidX
        wristMidYBuf[bufHead] = wMidY
        eb2dBuf[bufHead] = isEb2dNow
        micReleaseBuf[bufHead] = isMicReleaseNow
        bufHead = (bufHead + 1) % BUF_SIZE
        if (bufCount < BUF_SIZE) bufCount++

        // 1. Criss-Cross (strict 2-frame debounce `&&` + peak-windowed lookback across +-PEAK_WINDOW_MS)
        val wristsCrossedNow = instCrossMetric < -0.35f
        if (wristsCrossedNow) crissCrossStreakFrames++ else crissCrossStreakFrames = 0
        val isCrissCrossNow = (wristsCrossedNow && crissCrossStreakFrames >= TrickClassifier.UNIFIED_CRISS_CROSS_DEBOUNCE_FRAMES) || isEb2dNow

        // 2. Side Swing (active skipping window, front-facing, both wrists clearly past hip + swinging, excluding EB)
        val hipMinX = min(lHip.x, rHip.x)
        val hipMaxX = max(lHip.x, rHip.x)
        val recentlySkipping = (nowMs - lastJumpAcceptedMs) in 250L..1600L
        val isSideSwing = if (
            !isShuffleMode &&
            recentlySkipping &&
            isFrontFacing &&
            !isAirborne &&
            !isCrissCrossNow &&
            !isEb2dNow &&
            nowMs >= sideSwingCooldownUntilMs &&
            lWrist != null &&
            rWrist != null &&
            wristSpeed > 1.15f
        ) {
            val bothFarLeft = lWrist.x < hipMinX - shoulderSpan * 0.22f && rWrist.x < hipMinX - shoulderSpan * 0.05f
            val bothFarRight = lWrist.x > hipMaxX + shoulderSpan * 0.05f && rWrist.x > hipMaxX + shoulderSpan * 0.22f
            bothFarLeft || bothFarRight
        } else {
            false
        }

        // 3. Instantaneous High Knees & Heel-Toe (also evaluated across peak window below when jumpAccepted)
        val isHighKneesNow = instMinKneeLift < 0.30f && knAsymVal > 0.32f
        val isHeelToeNow = evaluateHeelToeFrame(hasBothFeet, lFootPitch, rFootPitch)

        // 4. Authentic Melbourne Shuffle Dance Footwork (camera-angle aware)
        val ankleSep = abs(lAx - rAx) / torsoH
        val ankleSepVel = (ankleSep - prevAnkleSep) / dtSec
        val hasAnkles = lAnkle != null && rAnkle != null
        val hipVertStd = computeRecentHipVertStd(torsoH)
        val ankDyVal = if (hasAnkles) abs(lAy - rAy) / torsoH else 0f
        val vProd = vLx * vRx
        val shRatioVal = shoulderSpan / torsoH
        val isSideView = shRatioVal < 0.32f

        lastShRatio = shRatioVal
        lastAnkSep = ankleSep
        lastAnkDy = ankDyVal
        lastKnAsym = knAsymVal
        lastVLxTimesVRx = vProd
        lastHipVx = hipVx
        lastHipStd = hipVertStd
        lastLPitch = lFootPitch
        lastRPitch = rFootPitch
        lastVYawL = vYawL
        lastVYawR = vYawR

        var shuffleStepDetected = false
        var detectedShuffleMove: KineticMove? = null

        if (hasAnkles && bufCount >= 6) {
            if (nowMs - lastCharlestonTwistMs > 750L) {
                charlestonTwistCount = 0
            }

            val sustainedHipShiftX = computeRecentHipShiftX(torsoH)
            val runningManBounceOk = hipVertStd < 0.22f

            val minRmSep = if (isSideView) 0.72f else 0.45f
            val minRmVProd = if (isSideView) -3.80f else -2.20f
            val opposingGlide = (vProd < minRmVProd) && ankleSep > minRmSep
            val kneeDrive = knAsymVal > 0.20f

            val lateralTravel = sustainedHipShiftX >= 0.26f && abs(hipVx) > 0.55f
            val footYawPivot = hasBothFeet && (abs(vYawL) > 1.45f || abs(vYawR) > 1.45f)
            val tStepMotion = lateralTravel && (
                footYawPivot ||
                    (abs(vLx) > 1.35f && abs(vRy) > 0.85f && abs(vRx) < 0.55f) ||
                    (abs(vRx) > 1.35f && abs(vLy) > 0.85f && abs(vLx) < 0.55f)
                )

            val toeInOut = if (lToe != null && rToe != null && lHeel != null && rHeel != null) {
                ((abs(lToe.x - rToe.x) - abs(lHeel.x - rHeel.x)) / torsoH)
            } else {
                0f
            }
            val toesFlipped = hasBothFeet && (prevToeInOut * toeInOut < -0.004f) && abs(toeInOut - prevToeInOut) > 0.14f
            if (toesFlipped) {
                if (nowMs - lastCharlestonTwistMs <= 750L) {
                    charlestonTwistCount++
                } else {
                    charlestonTwistCount = 1
                }
                lastCharlestonTwistMs = nowMs
            }
            prevToeInOut = toeInOut
            val charlestonMotion = sustainedHipShiftX < 0.18f &&
                charlestonTwistCount >= 3 &&
                hasBothFeet &&
                (abs(vYawL) + abs(vYawR) > 2.2f)

            val candidateMove = when {
                !isHeelToeNow && runningManBounceOk && opposingGlide && kneeDrive -> KineticMove.SHUFFLE_RUNNING_MAN
                tStepMotion -> KineticMove.SHUFFLE_T_STEP
                charlestonMotion -> KineticMove.SHUFFLE_CHARLESTON
                else -> null
            }

            if (candidateMove != null && (nowMs - lastShuffleStepMs) >= SHUFFLE_REFRACTORY_MS) {
                val sincePrevBeat = nowMs - lastShuffleCandidateMs
                if (sincePrevBeat in 200L..850L && pendingShuffleMove == candidateMove) {
                    detectedShuffleMove = candidateMove
                    lastShuffleStepMs = nowMs
                    pendingShuffleMove = candidateMove
                    lastShuffleCandidateMs = nowMs
                    if (isShuffleMode) {
                        shuffleStepDetected = true
                        if (!jumpAccepted) {
                            recordMoveAndInterval(candidateMove, nowMs)
                        }
                    }
                } else if (sincePrevBeat >= 200L) {
                    pendingShuffleMove = candidateMove
                    lastShuffleCandidateMs = nowMs
                }
            }
        }
        prevAnkleSep = ankleSep
        prevAnkleSepVel = ankleSepVel

        // 5. Classify Jump Move when a real Jump is accepted (Unified [AI-20] Factorized Thresholds)
        if (jumpAccepted) {
            lastJumpAcceptedMs = nowMs
            baselineJumpCount++

            val audioBursts = countHighAudioBursts(audioHistory, jumpPeakTimeMs)
            val verifiedPasses = max(audioBursts, visualRopePassesInFlight)
            val cycleDtMs = if (lastEventTimeMs > 0L) (nowMs - lastEventTimeMs) else 700L

            val multFactor = if (baselineJumpCount >= 3) {
                TrickClassifier.classifyMultiplicity(
                    flightMs = activeFlightMs,
                    jumpAmplitude = jumpAmplitude,
                    rollingJumpAmp = rollingJumpAmp,
                    multiPassEvidence = verifiedPasses
                )
            } else {
                MultFactor.SINGLE_UNDER
            }
            lastAirborneDurationMs = 0L
            val isTripleUnder = lastEventTimeMs > 0L && multFactor == MultFactor.TRIPLE_UNDER && cycleDtMs >= 580L
            val isDoubleUnder = !isTripleUnder && multFactor == MultFactor.DOUBLE_UNDER &&
                (cycleDtMs >= 490L || activeFlightMs >= 300L)

            // Freeze rollingJumpAmp baseline during DU/TU streaks so consecutive reps do not degrade
            if (!isDoubleUnder && !isTripleUnder && jumpAmplitude.isFinite() && jumpAmplitude > 0.01f) {
                rollingJumpAmp = if (baselineJumpCount <= 2) {
                    jumpAmplitude
                } else {
                    rollingJumpAmp * 0.85f + jumpAmplitude * 0.15f
                }
            }

            // Peak-Aligned Window `[jumpPeakTimeMs - PEAK_WINDOW_MS .. jumpPeakTimeMs + PEAK_WINDOW_MS]`
            val hadEb2d = isEb2dNow || hadEb2dNearPeak(jumpPeakTimeMs)
            val hadMicRelease = isMicReleaseNow || hadMicReleaseNearPeak(jumpPeakTimeMs)
            lastEbCross2dLive = hadEb2d
            lastMicReleaseDetected = hadMicRelease

            val isCrissCross = isCrissCrossNow || hadCrissCrossNearPeak(jumpPeakTimeMs) || hadEb2d
            val isHighKnees = isHighKneesNow || hadHighKneesNearPeak(jumpPeakTimeMs)
            val isHeelToe = isHeelToeNow || hadHeelToeNearPeak(jumpPeakTimeMs)

            // Boxer Step (300ms windowed around jump peak/landing)
            val instAnkleDelta = if (hasAnkles) (lAy - rAy) / torsoH else 0f
            val peakWinAnkleDelta = if (hasAnkles) computeRecentPeakSignedAnkleDelta(torsoH, nowMs) else 0f
            val ankleDelta = if (abs(peakWinAnkleDelta) >= abs(instAnkleDelta)) peakWinAnkleDelta else instAnkleDelta
            val pitchDelta = if (hasBothFeet) (lFootPitch - rFootPitch) else 0f
            val absAnkleDelta = abs(ankleDelta)
            val currSign = when {
                ankleDelta > 0.14f || pitchDelta > 0.11f -> 1
                ankleDelta < -0.14f || pitchDelta < -0.11f -> -1
                else -> 0
            }
            if (currSign != 0 && lastBoxerAnkleSign != 0 && currSign != lastBoxerAnkleSign) {
                boxerFlipConfirmCount = (boxerFlipConfirmCount + 1).coerceAtMost(4)
            } else if (currSign == 0) {
                boxerFlipConfirmCount = (boxerFlipConfirmCount - 1).coerceAtLeast(0)
            }
            if (currSign != 0) lastBoxerAnkleSign = currSign

            val isBoxerStep = hasAnkles && (
                (absAnkleDelta > 0.22f) ||
                    ((absAnkleDelta > 0.15f || abs(pitchDelta) > 0.12f) && boxerFlipConfirmCount >= 1)
                )

            val recentShuffleHold = isShuffleMode && (nowMs - lastShuffleStepMs) <= 650L && pendingShuffleMove != null
            val isDoubleUnderCross = isDoubleUnder && isCrissCross
            // True arm-under-leg TOAD geometry (wrist Y below raised knee Y)
            val lKneeLm = frame.landmarks[BodyLandmark.LEFT_KNEE]?.takeIf { it.confidence.isFinite() && it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
            val rKneeLm = frame.landmarks[BodyLandmark.RIGHT_KNEE]?.takeIf { it.confidence.isFinite() && it.confidence >= MIN_CONF && it.x.isFinite() && it.y.isFinite() }
            val hasArmUnderLeg = lWrist != null && rWrist != null && (
                (rKneeLm != null && lWrist.y >= rKneeLm.y - torsoH * 0.12f) ||
                    (lKneeLm != null && rWrist.y >= lKneeLm.y - torsoH * 0.12f)
                )
            val isToad = isCrissCross && isHighKnees && hasArmUnderLeg
            val isSkiers = hasAnkles && !isBoxerStep &&
                abs(hipVx) > 0.45f && ankleSep < 0.22f &&
                computeRecentHipShiftX(torsoH) >= 0.16f

            if (lWrist != null && rWrist != null) {
                lastWristDyNorm = (lWrist.y - rWrist.y) / torsoH
                lastWristSpanRatio = abs(lWrist.x - rWrist.x) / shoulderSpan.coerceAtLeast(0.05f)
            }
            if (isCrissCross) lastCrossFrameMs = nowMs
            lastJumpClearanceRatio = jumpAmplitude / rollingJumpAmp.coerceAtLeast(0.04f)

            val classifiedJump = when {
                isTripleUnder -> KineticMove.TRIPLE_UNDER
                isDoubleUnderCross -> KineticMove.DOUBLE_UNDER_CROSS
                isDoubleUnder -> KineticMove.DOUBLE_UNDER
                isToad -> KineticMove.TOAD
                isCrissCross -> KineticMove.CRISS_CROSS
                isHighKnees -> KineticMove.HIGH_KNEES
                isHeelToe -> KineticMove.HEEL_TOE
                isShuffleMode && detectedShuffleMove != null -> detectedShuffleMove
                isShuffleMode && recentShuffleHold && pendingShuffleMove != null -> pendingShuffleMove ?: KineticMove.REGULAR
                isSkiers -> KineticMove.SKIERS
                isBoxerStep -> KineticMove.BOXER_STEP
                else -> KineticMove.REGULAR
            }
            recordMoveAndInterval(classifiedJump, nowMs)
            evaluateFormSample(
                nose = nose,
                shoulderMidX = shoulderMidX,
                shoulderMidY = shoulderMidY,
                shoulderMidZ = shoulderMidZ,
                hipMidX = hipMidX,
                hipMidY = hipMidY,
                hipMidZ = hipMidZ,
                torsoH = torsoH,
                shoulderSpan = shoulderSpan,
                isFrontFacing = isFrontFacing,
                lWrist = lWrist,
                rWrist = rWrist,
                jumpAmplitude = jumpAmplitude,
                isCrissCross = isCrissCross,
                hasWorld3D = frame.capabilities.hasWorld3D,
                audioHistory = audioHistory,
                nowMs = jumpPeakTimeMs
            )
        } else if (isSideSwing) {
            currentMove = KineticMove.SIDE_SWING
            sideSwingCooldownUntilMs = nowMs + 550L
            moveCounter[KineticMove.SIDE_SWING.ordinal]++
            updateComboChain(KineticMove.SIDE_SWING)
            rebuildMoveCountsCache()
        } else if (shuffleStepDetected && detectedShuffleMove != null) {
            evaluateFormSample(
                nose = nose,
                shoulderMidX = shoulderMidX,
                shoulderMidY = shoulderMidY,
                shoulderMidZ = shoulderMidZ,
                hipMidX = hipMidX,
                hipMidY = hipMidY,
                hipMidZ = hipMidZ,
                torsoH = torsoH,
                shoulderSpan = shoulderSpan,
                isFrontFacing = isFrontFacing,
                lWrist = lWrist,
                rWrist = rWrist,
                jumpAmplitude = 0f,
                isCrissCross = false,
                hasWorld3D = frame.capabilities.hasWorld3D,
                audioHistory = audioHistory,
                nowMs = nowMs
            )
        }

        return KineticFrameResult(
            currentMove = currentMove,
            shuffleStepDetected = shuffleStepDetected,
            shuffleStepTimestampMs = if (shuffleStepDetected) nowMs else 0L,
            formSnapshot = cachedFormSnapshot,
            moveCounts = cachedMoveCounts,
            comboCount = comboCount
        )
    }

    private fun isArmTuckedBehindHip2D(
        shoulder: LandmarkPoint,
        elbow: LandmarkPoint?,
        wrist: LandmarkPoint,
        hipMidX: Float,
        torsoH: Float
    ): Boolean {
        if (elbow == null) return false
        val upperArmLen = hypot((elbow.x - shoulder.x).toDouble(), (elbow.y - shoulder.y).toDouble()).toFloat()
        val forearmLen = hypot((wrist.x - elbow.x).toDouble(), (wrist.y - elbow.y).toDouble()).toFloat()
        if (upperArmLen < torsoH * 0.15f) return false
        val foreshortened = (forearmLen / max(upperArmLen, 1e-3f)) <= TrickClassifier.EB_2D_FORESHORTEN_RATIO_MAX
        val shoulderSide = shoulder.x - hipMidX
        val wristSide = wrist.x - hipMidX
        val crossedBehindMidline = (shoulderSide * wristSide) < 0f &&
            abs(wristSide) >= torsoH * 0.12f &&
            abs(wristSide) <= torsoH * 0.65f
        val elbowNearTorso = abs(elbow.x - hipMidX) <= torsoH * 0.55f
        return foreshortened && crossedBehindMidline && elbowNearTorso
    }

    private fun evaluateHeelToeFrame(hasBothFeet: Boolean, lFootPitch: Float, rFootPitch: Float): Boolean {
        if (!hasBothFeet) return false
        val pitchContrast = abs(lFootPitch - rFootPitch)
        val minFootPitch = min(lFootPitch, rFootPitch)
        // Require genuine dorsiflexed heel-tap (toes raised at or above heel level: pitch <= 0.025)
        // with clear opposite plantar-flexed support foot (contrast >= 0.145)
        return minFootPitch <= 0.025f && pitchContrast >= 0.145f
    }

    private fun hadCrissCrossNearPeak(peakMs: Long): Boolean {
        val minTs = peakMs - TrickClassifier.PEAK_WINDOW_MS
        val maxTs = peakMs + TrickClassifier.PEAK_WINDOW_MS
        var consecutive = 0
        for (i in 0 until bufCount) {
            val idx = (bufHead - 1 - i + BUF_SIZE) % BUF_SIZE
            val ts = timesMs[idx]
            if (ts < minTs) break
            if (ts <= maxTs && crossMetricBuf[idx] < -0.35f) {
                consecutive++
                if (consecutive >= TrickClassifier.UNIFIED_CRISS_CROSS_DEBOUNCE_FRAMES) return true
            } else {
                consecutive = 0
            }
        }
        return false
    }

    private fun hadEb2dNearPeak(peakMs: Long): Boolean {
        val minTs = peakMs - TrickClassifier.PEAK_WINDOW_MS
        val maxTs = peakMs + TrickClassifier.PEAK_WINDOW_MS
        for (i in 0 until bufCount) {
            val idx = (bufHead - 1 - i + BUF_SIZE) % BUF_SIZE
            val ts = timesMs[idx]
            if (ts < minTs) break
            if (ts <= maxTs && eb2dBuf[idx]) return true
        }
        return false
    }

    private fun hadMicReleaseNearPeak(peakMs: Long): Boolean {
        val minTs = peakMs - 420L
        val maxTs = peakMs + TrickClassifier.PEAK_WINDOW_MS
        for (i in 0 until bufCount) {
            val idx = (bufHead - 1 - i + BUF_SIZE) % BUF_SIZE
            val ts = timesMs[idx]
            if (ts < minTs) break
            if (ts <= maxTs && micReleaseBuf[idx]) return true
        }
        return false
    }

    private fun hadHighKneesNearPeak(peakMs: Long): Boolean {
        val minTs = peakMs - TrickClassifier.PEAK_WINDOW_MS
        val maxTs = peakMs + TrickClassifier.PEAK_WINDOW_MS
        for (i in 0 until bufCount) {
            val idx = (bufHead - 1 - i + BUF_SIZE) % BUF_SIZE
            val ts = timesMs[idx]
            if (ts < minTs) break
            if (ts <= maxTs && minKneeLiftBuf[idx] < 0.30f && kneeAsymBuf[idx] > 0.32f) return true
        }
        return false
    }

    private fun hadHeelToeNearPeak(peakMs: Long): Boolean {
        val minTs = peakMs - TrickClassifier.PEAK_WINDOW_MS
        val maxTs = peakMs + TrickClassifier.PEAK_WINDOW_MS
        for (i in 0 until bufCount) {
            val idx = (bufHead - 1 - i + BUF_SIZE) % BUF_SIZE
            val ts = timesMs[idx]
            if (ts < minTs) break
            if (ts <= maxTs && evaluateHeelToeFrame(hasBothFeetBuf[idx], leftFootPitchBuf[idx], rightFootPitchBuf[idx])) {
                return true
            }
        }
        return false
    }

    private fun updateComboChain(move: KineticMove) {
        if (move != KineticMove.REGULAR) {
            if (prevNonRegularMove != null && prevNonRegularMove != move) {
                comboCount++
            }
            prevNonRegularMove = move
        }
    }

    private fun computeRecentHipVertStd(torsoH: Float): Float {
        val n = min(bufCount, 12)
        if (n < 4) return 0f
        var sum = 0f
        for (k in 0 until n) {
            val idx = (bufHead - 1 - k + BUF_SIZE) % BUF_SIZE
            sum += hipYBuf[idx]
        }
        val mean = sum / n
        var v = 0f
        for (k in 0 until n) {
            val idx = (bufHead - 1 - k + BUF_SIZE) % BUF_SIZE
            val d = (hipYBuf[idx] - mean) / torsoH
            v += d * d
        }
        return sqrt(v / n)
    }

    private fun computeRecentHipShiftX(torsoH: Float): Float {
        if (bufCount < 4) return 0f
        val newestIdx = (bufHead - 1 + BUF_SIZE) % BUF_SIZE
        val newestMs = timesMs[newestIdx]
        val newestX = hipXBuf[newestIdx]
        var refX = newestX
        val limit = min(bufCount, 14)
        for (k in 1 until limit) {
            val idx = (bufHead - 1 - k + BUF_SIZE) % BUF_SIZE
            refX = hipXBuf[idx]
            if (newestMs - timesMs[idx] >= 350L) break
        }
        return abs(newestX - refX) / torsoH
    }

    private fun recordMoveAndInterval(move: KineticMove, nowMs: Long) {
        currentMove = move
        moveCounter[move.ordinal]++
        updateComboChain(move)
        rebuildMoveCountsCache()

        if (lastEventTimeMs > 0L) {
            val dt = (nowMs - lastEventTimeMs).toFloat()
            if (dt in 160f..1400f) {
                intervalBuf[intervalHead] = dt
                intervalHead = (intervalHead + 1) % intervalBuf.size
                if (intervalCount < intervalBuf.size) intervalCount++
            }
        }
        lastEventTimeMs = nowMs
    }

    private fun evaluateFormSample(
        nose: LandmarkPoint?,
        shoulderMidX: Float,
        shoulderMidY: Float,
        shoulderMidZ: Float,
        hipMidX: Float,
        hipMidY: Float,
        hipMidZ: Float,
        torsoH: Float,
        shoulderSpan: Float,
        isFrontFacing: Boolean,
        lWrist: LandmarkPoint?,
        rWrist: LandmarkPoint?,
        jumpAmplitude: Float,
        isCrissCross: Boolean,
        hasWorld3D: Boolean,
        audioHistory: List<FluxSample>,
        nowMs: Long
    ) {
        val torsoTilt = abs(shoulderMidX - hipMidX) / torsoH
        val headForward = if (nose != null && isFrontFacing) abs(nose.x - shoulderMidX) / torsoH else 0f
        // Incorporate 3D forward lean (Z depth normalized by torsoH) strictly when verified World-3D is present
        val forwardLean3d = if (hasWorld3D && shoulderMidZ.isFinite() && hipMidZ.isFinite() && (shoulderMidZ != 0f || hipMidZ != 0f)) {
            max(0f, (abs(shoulderMidZ - hipMidZ) / torsoH) - 0.18f) * 55f
        } else {
            0f
        }
        val posture = (100f - torsoTilt * 140f - headForward * 45f - forwardLean3d).coerceIn(45f, 100f)

        val hands = if (isFrontFacing && lWrist != null && rWrist != null && !isCrissCross && shoulderSpan > 1e-3f) {
            val yDiff = abs(lWrist.y - rWrist.y) / torsoH
            val avgWristY = (lWrist.y + rWrist.y) * 0.5f
            val tooHighPenalty = max(0f, (hipMidY - torsoH * 0.45f) - avgWristY) / torsoH * 95f
            val wristSpread = abs(lWrist.x - rWrist.x) / shoulderSpan
            val tooWidePenalty = max(0f, wristSpread - 2.35f) * 32f
            (100f - yDiff * 110f - tooHighPenalty - tooWidePenalty).coerceIn(40f, 100f)
        } else {
            92f
        }

        val excessiveHeightPenalty = max(0f, jumpAmplitude - 0.16f) * 180f
        val impactSpike = samplePeakAudioMid(audioHistory, nowMs)
        val heavyStompPenalty = max(0f, impactSpike - 18f) * 1.4f
        val softness = (100f - excessiveHeightPenalty - heavyStompPenalty).coerceIn(50f, 100f)

        postureAccum += posture
        handAccum += hands
        softnessAccum += softness
        formSamples++

        lastFormTip = when {
            hands < 74f -> "Keep hands symmetrical & near hips"
            posture < 76f -> "Lift your chest & stay upright"
            softness < 74f -> "Land softer on the balls of your feet"
            computeRhythmConsistency() < 75 && intervalCount >= 5 -> "Keep a steady rhythm"
            else -> "Great form! Clean & efficient"
        }
        rebuildFormSnapshotCache()
    }

    private fun computeRhythmConsistency(): Int {
        if (intervalCount < 3) return 90
        var sum = 0f
        for (i in 0 until intervalCount) sum += intervalBuf[i]
        val mean = sum / intervalCount
        if (mean <= 1f) return 90
        var varSum = 0f
        for (i in 0 until intervalCount) {
            val d = intervalBuf[i] - mean
            varSum += d * d
        }
        val cv = sqrt(varSum / intervalCount) / mean
        return (100f - cv * 145f).roundToInt().coerceIn(45, 100)
    }

    private fun countHighAudioBursts(audioHistory: List<FluxSample>, peakMs: Long): Int {
        if (audioHistory.size < 20) return 0
        val startMs = peakMs - 240L
        val endMs = peakMs + 160L
        var peaks = 0
        var lastPeakMs = -10_000L
        var mean = 0f
        var count = 0
        var lo = 0
        var hi = audioHistory.size - 1
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (audioHistory[mid].timestampMs < startMs) lo = mid + 1 else hi = mid
        }
        var idx = lo
        while (idx < audioHistory.size && audioHistory[idx].timestampMs <= endMs) {
            val wh = audioHistory[idx].wideHigh
            if (wh.isFinite()) {
                mean += wh
                count++
            }
            idx++
        }
        if (count < 6) return 0
        val thresh = (mean / count) * 1.75f + 1.0f
        idx = lo + 1
        val endIdx = min(audioHistory.size - 2, lo + count - 2)
        while (idx <= endIdx) {
            val v = audioHistory[idx].wideHigh
            val vPrev = audioHistory[idx - 1].wideHigh
            val vNext = audioHistory[idx + 1].wideHigh
            if (v.isFinite() && v > thresh && (!vPrev.isFinite() || v >= vPrev) && (!vNext.isFinite() || v >= vNext)) {
                val ts = audioHistory[idx].timestampMs
                if (lastPeakMs < 0L || (ts - lastPeakMs) >= 65L) {
                    peaks++
                    lastPeakMs = ts
                }
            }
            idx++
        }
        return peaks
    }

    private fun computeRecentPeakSignedAnkleDelta(torsoH: Float, nowMs: Long): Float {
        if (bufCount < 2) return 0f
        val startMs = nowMs - 300L
        var best = 0f
        var bestAbs = 0f
        for (i in 0 until bufCount) {
            val idx = (bufHead - 1 - i + BUF_SIZE) % BUF_SIZE
            if (timesMs[idx] < startMs) break
            val delta = (leftAnkleY[idx] - rightAnkleY[idx]) / torsoH
            val a = abs(delta)
            if (a > bestAbs) {
                bestAbs = a
                best = delta
            }
        }
        return best
    }

    private fun samplePeakAudioMid(audioHistory: List<FluxSample>, nowMs: Long): Float {
        if (audioHistory.isEmpty()) return 0f
        val startMs = nowMs - 180L
        var lo = 0
        var hi = audioHistory.size - 1
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (audioHistory[mid].timestampMs < startMs) lo = mid + 1 else hi = mid
        }
        if (audioHistory[lo].timestampMs < startMs) return 0f
        var peak = 0f
        var i = lo
        while (i < audioHistory.size && audioHistory[i].timestampMs <= nowMs + 60L) {
            val v = audioHistory[i].mid
            if (v.isFinite() && v > peak) peak = v
            i++
        }
        return peak
    }

    /**
     * AI Engine v15 - Trip Root-Cause Autopsy.
     * Inspects the last 1,500 ms of wrist symmetry, wrist width, jump clearance, and cross timing
     * to explain why the rope caught on the athlete's shoes.
     */
    @Synchronized
    fun diagnoseTrip(nowMs: Long): TripAutopsyResult {
        val result = when {
            (nowMs - lastCrossFrameMs) in 0L..900L -> TripAutopsyResult(
                causeCode = "EARLY_UNCROSS",
                headline = "Uncrossed Too Early",
                coachingFix = "Hold wrists past opposite hips 60ms longer until rope clears toes"
            )
            abs(lastWristDyNorm) > 0.16f -> {
                val higherSide = if (lastWristDyNorm < 0f) "Left" else "Right"
                TripAutopsyResult(
                    causeCode = "HAND_DRIFT",
                    headline = "$higherSide Hand Drifted High",
                    coachingFix = "Keep both hands level at hip height to prevent a tilted rope arc"
                )
            }
            lastWristSpanRatio > 1.65f -> TripAutopsyResult(
                causeCode = "HANDS_WIDE",
                headline = "Hands Widened Too Far",
                coachingFix = "Tuck elbows closer to ribs so the rope arc stays full length"
            )
            lastJumpClearanceRatio < 0.72f -> TripAutopsyResult(
                causeCode = "LOW_CLEARANCE",
                headline = "Jump Clearance Dropped",
                coachingFix = "Calf fatigue detected - bounce crisply 2-4 cm on the balls of your feet"
            )
            else -> TripAutopsyResult(
                causeCode = "TIMING_DRIFT",
                headline = "Rhythm Timing Drift",
                coachingFix = "Lock wrist flicks to your landing cadence using the Audio Pacemaker"
            )
        }
        lastTripAutopsy = result
        return result
    }
}
