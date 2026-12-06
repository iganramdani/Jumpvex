package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput
import kotlin.math.abs
import kotlin.math.max

data class IjrcSprintSummaryV18(
    val rightFootJudgeScore: Int,
    val totalAlternatingSteps: Int,
    val tripCount: Int,
    val buzzerStartMs: Long?,
    val buzzerEndMs: Long?,
    val durationWindowMs: Long,
    val audioDegradedNyquistRisk: Boolean,
    val ambientSnrDb: Float
)

/**
 * AI Engine v18 — Unified IJRC Fast Speed Sprint Decoder (Shared Across Live Camera & Video Studio).
 *
 * Fixes all v17 `IjrcSpeedSprintEngine` limitations:
 * - Works in BOTH Live streaming (`processFrame`) and Studio batch (`finalizeBatch`).
 * - Supports 30s Speed Sprint, 180s Endurance Sprint, and untrimmed practice clips (no 30s-only gate).
 * - Lowers alternating-step refractory to `95 ms` (~630 SPM) with `40–75 ms` whip-vs-slap doublet
 *   clustering to prevent acoustic double-counting.
 * - Replaces naive `i % 2 == 0` parity with explicit left/right leg phase attribution (`pRightStep`
 *   vs. `pLeftStep` + confidence-filtered ankle/knee velocity) and trip-reset resynchronization.
 * - Emits `audioDegradedNyquistRisk` when pre-sprint ambient SNR < 6 dB.
 */
class IjrcSprintDecoder(
    private val targetDurationMs: Long = 30_000L // 30_000L for 30s, 180_000L for 180s, 0L for practice
) : ModeDecoder {

    companion object {
        const val MIN_ALTERNATING_REFRACTORY_MS = 95L
        const val DOUBLET_CLUSTER_MAX_MS = 75L
        const val DEGRADED_AUDIO_SNR_THRESHOLD_DB = 6.0f
        const val STEP_PROB_THRESHOLD = 0.44f
        const val TRIP_PROB_THRESHOLD = 0.72f
    }

    var rightFootCount: Int = 0
        private set
    var totalSteps: Int = 0
        private set
    var tripCount: Int = 0
        private set
    var audioDegradedNyquistRisk: Boolean = false
        private set
    var ambientSnrDb: Float = 12f
        private set
    var buzzerStartMs: Long? = null
        private set
    var buzzerEndMs: Long? = null
        private set

    private var lastStepMs = -10_000L
    private var lastRawAudioPulseMs = -10_000L
    private var lastWasRightFoot = false
    private var prevStepScore = 0f
    private var prevPrevStepScore = 0f
    private var prevTs = 0L
    private var prevRightBias = 0f
    private var prevAudioZ = 0f
    private var prevOptE = 0f
    private var lastTripMs = -10_000L
    private var prevBlockedByWalk = false

    override fun reset() {
        rightFootCount = 0
        totalSteps = 0
        tripCount = 0
        audioDegradedNyquistRisk = false
        ambientSnrDb = 12f
        buzzerStartMs = null
        buzzerEndMs = null
        lastStepMs = -10_000L
        lastRawAudioPulseMs = -10_000L
        lastWasRightFoot = false
        prevStepScore = 0f
        prevPrevStepScore = 0f
        prevTs = 0L
        prevRightBias = 0f
        prevAudioZ = 0f
        prevOptE = 0f
        lastTripMs = -10_000L
        prevBlockedByWalk = false
    }

    fun updateAmbientSnr(snrDb: Float) {
        ambientSnrDb = snrDb
        audioDegradedNyquistRisk = snrDb < DEGRADED_AUDIO_SNR_THRESHOLD_DB
    }

    fun lockBuzzerStart(startMs: Long) {
        if (buzzerStartMs == null) {
            buzzerStartMs = startMs
            if (targetDurationMs > 0L) {
                buzzerEndMs = startMs + targetDurationMs
            }
        }
    }

    fun snapshotSummary(): IjrcSprintSummaryV18 = IjrcSprintSummaryV18(
        rightFootJudgeScore = rightFootCount,
        totalAlternatingSteps = totalSteps,
        tripCount = tripCount,
        buzzerStartMs = buzzerStartMs,
        buzzerEndMs = buzzerEndMs,
        durationWindowMs = targetDurationMs,
        audioDegradedNyquistRisk = audioDegradedNyquistRisk,
        ambientSnrDb = ambientSnrDb
    )

    override fun processFrame(feature: FeatureFrame, temporal: TemporalOutput): DecodedEvent? {
        val ts = feature.timestampMs

        // Enforce competition buzzer window if locked
        val bStart = buzzerStartMs
        val bEnd = buzzerEndMs
        if (bStart != null && ts < bStart) return null
        if (bEnd != null && ts > bEnd) return null

        // Trip detection resets left/right parity anchor and suppresses false jump shockwaves
        if (temporal.pTrip >= TRIP_PROB_THRESHOLD || feature.isTripJerkFlag) {
            val emitTrip = (ts - lastTripMs) > 450L
            lastTripMs = ts
            lastWasRightFoot = false
            prevPrevStepScore = 0f
            prevStepScore = 0f
            prevTs = ts
            prevBlockedByWalk = true
            if (emitTrip) {
                tripCount++
                return DecodedEvent(
                    ts,
                    isRightFoot = false,
                    confidence = maxOf(temporal.pTrip, 0.85f),
                    source = StepSource.FUSED,
                    isTrip = true
                )
            }
            return null
        }

        val audioZ = feature.channels[17]
        val optE = feature.channels[18]
        val neuralStep = max(temporal.pLeftStep, temporal.pRightStep) * (0.30f + 0.70f * temporal.pActive)

        // Fuse 200 Hz audio local MAD + knee-to-ankle optical-flow energy + neural step probability
        val audioBoost = if (!audioDegradedNyquistRisk && audioZ > 1.2f) ((audioZ - 1.2f) * 0.14f).coerceIn(0f, 0.35f) else 0f
        val optBoost = if (optE > 0.6f) ((optE - 0.6f) * 0.10f).coerceIn(0f, 0.25f) else 0f
        val fusedScore = (neuralStep + audioBoost + optBoost).coerceIn(0f, 1.2f)

        // Explicit right-foot phase bias: neural (pRight - pLeft) + kinematic ankle/knee diff
        val kinRightBias = (feature.channels[4] * 0.55f + feature.channels[7] * 0.45f)
        val rightBias = (temporal.pRightStep - temporal.pLeftStep) * 0.65f + kinRightBias * 0.35f

        var event: DecodedEvent? = null
        val blocked = prevBlockedByWalk || feature.isWalkingStepFlag || (prevTs - lastTripMs) <= 220L
        if (!blocked &&
            prevStepScore >= STEP_PROB_THRESHOLD &&
            prevStepScore >= prevPrevStepScore &&
            prevStepScore > fusedScore
        ) {
            val dt = prevTs - lastStepMs
            // Cluster intra-step whip+slap acoustic doublets (40–75 ms apart) into a single step
            val isDoubletCluster = dt in 1L..DOUBLET_CLUSTER_MAX_MS && (prevTs - lastRawAudioPulseMs) <= DOUBLET_CLUSTER_MAX_MS
            if (!isDoubletCluster && dt >= MIN_ALTERNATING_REFRACTORY_MS) {
                // Explicit right-foot attribution anchored by phase bias & alternating transition
                val isRight = when {
                    abs(prevRightBias) >= 0.18f -> prevRightBias > 0f
                    else -> !lastWasRightFoot
                }
                lastStepMs = prevTs
                if (prevAudioZ > 1.2f) lastRawAudioPulseMs = prevTs
                lastWasRightFoot = isRight
                totalSteps++
                if (isRight) rightFootCount++

                val src = when {
                    !audioDegradedNyquistRisk && prevAudioZ > 1.2f && (prevOptE > 0.5f || neuralStep > 0.4f) -> StepSource.FUSED
                    !audioDegradedNyquistRisk && prevAudioZ > 1.5f -> StepSource.AUDIO
                    else -> StepSource.VISION
                }
                event = DecodedEvent(
                    timestampMs = prevTs,
                    isRightFoot = isRight,
                    confidence = prevStepScore.coerceIn(0f, 1f),
                    source = src
                )
            }
        }

        prevPrevStepScore = prevStepScore
        prevStepScore = fusedScore
        prevTs = ts
        prevRightBias = rightBias
        prevAudioZ = audioZ
        prevOptE = optE
        prevBlockedByWalk = feature.isWalkingStepFlag
        return event
    }

    override fun finalizeBatch(features: List<FeatureFrame>, temporals: List<TemporalOutput>): List<DecodedEvent> {
        reset()
        val n = minOf(features.size, temporals.size)
        if (n < 3) return emptyList()
        val events = ArrayList<DecodedEvent>()
        for (i in 0 until n) {
            val ev = processFrame(features[i], temporals[i])
            if (ev != null) events.add(ev)
        }
        return events
    }
}
