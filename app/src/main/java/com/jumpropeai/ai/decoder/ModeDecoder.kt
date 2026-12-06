package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.PhysicalScaleCalibrator
import com.jumpropeai.ai.temporal.TemporalOutput
import kotlin.math.max

enum class SessionMode {
    AUTO,
    IJRU_SPEED_30S,
    IJRU_ENDURANCE_180S,
    FREESTYLE,
    SHUFFLE
}

enum class StepSource {
    VISION,
    AUDIO,
    FUSED
}

data class DecodedEvent(
    val timestampMs: Long,
    val isRightFoot: Boolean,
    val confidence: Float,
    val source: StepSource,
    val jumpAmplitude: Float = 0f,
    val flightMs: Long = 0L,
    val isTrip: Boolean = false
)

interface ModeDecoder {
    fun reset()
    fun processFrame(feature: FeatureFrame, temporal: TemporalOutput): DecodedEvent?
    fun finalizeBatch(features: List<FeatureFrame>, temporals: List<TemporalOutput>): List<DecodedEvent>
}

/**
 * Unified standard jump decoder for Regular / Freestyle / Shuffle sessions.
 * Combines neural `pJump` & `pActive` with calibrated kinematic hip/ankle phase lock (`>= 1.5 cm`)
 * and physical refractory cooldown gating (`>= 100 ms`).
 */
class StandardSkipDecoder(
    private var scaleCalibrator: PhysicalScaleCalibrator? = null
) : ModeDecoder {

    companion object {
        private const val MIN_JUMP_REFRACTORY_MS = 165L
        const val MIN_PHYSICAL_REFRACTORY_MS = 100L
        const val MIN_CALIBRATED_LIFT_MM = 15.0f
        private const val DEFAULT_LEG_HEIGHT_MM = PhysicalScaleCalibrator.DEFAULT_ATHLETE_HEIGHT_MM * 0.50f
        private const val POST_TRIP_COOLDOWN_MS = 220L
        private const val TRIP_COOLDOWN_DEDUP_MS = 450L
        private const val PROB_THRESHOLD_LIVE = 0.48f
        private const val PROB_THRESHOLD_STUDIO = 0.54f
        private const val TRIP_PROB_THRESHOLD = 0.72f
    }

    private var lastJumpMs = -10_000L
    private var lastTripMs = -10_000L
    private var prevProb = 0f
    private var prevPrevProb = 0f
    private var prevTs = 0L
    private var prevHipLift = 0f
    private var prevLiftMm = 0f
    private var prevPrevLiftMm = 0f
    private var prevBlockedByTripOrWalk = false
    private var airborneStartMs = -1L
    private var lastFlightMs = 0L

    fun bindScaleCalibrator(calibrator: PhysicalScaleCalibrator?) {
        scaleCalibrator = calibrator
    }

    override fun reset() {
        lastJumpMs = -10_000L
        lastTripMs = -10_000L
        prevProb = 0f
        prevPrevProb = 0f
        prevTs = 0L
        prevHipLift = 0f
        prevLiftMm = 0f
        prevPrevLiftMm = 0f
        prevBlockedByTripOrWalk = false
        airborneStartMs = -1L
        lastFlightMs = 0L
    }

    private fun computeVerticalLiftMm(feature: FeatureFrame): Float {
        val ch = feature.channels
        val torso = if (feature.torsoScalePx.isFinite()) feature.torsoScalePx else 0f
        val leg = if (feature.legScalePx.isFinite()) feature.legScalePx else 0f
        val hipPx = if (ch[0].isFinite() && ch[0] > 0f) ch[0] * torso else 0f
        val lAnkPx = if (ch[2].isFinite() && ch[2] > 0f) ch[2] * leg else 0f
        val rAnkPx = if (ch[3].isFinite() && ch[3] > 0f) ch[3] * leg else 0f
        val liftPx = maxOf(hipPx, lAnkPx, rAnkPx)
        val cal = scaleCalibrator
        val mm = if (cal != null) {
            if (cal.isLocked) cal.pixelsToMm(liftPx)
            else cal.pixelsToMm(liftPx) * cal.pitchCompensationFactor
        } else {
            liftPx * (DEFAULT_LEG_HEIGHT_MM / max(leg, 24f))
        }
        return if (mm.isFinite()) mm else 0f
    }

    override fun processFrame(feature: FeatureFrame, temporal: TemporalOutput): DecodedEvent? {
        val ts = feature.timestampMs
        if (feature.isTripJerkFlag || temporal.pTrip >= TRIP_PROB_THRESHOLD) {
            val emitTrip = (ts - lastTripMs) > TRIP_COOLDOWN_DEDUP_MS
            lastTripMs = ts
            prevPrevProb = 0f
            prevProb = 0f
            prevTs = ts
            prevHipLift = feature.channels[0]
            prevPrevLiftMm = 0f
            prevLiftMm = 0f
            prevBlockedByTripOrWalk = true
            airborneStartMs = -1L
            return if (emitTrip) {
                DecodedEvent(
                    timestampMs = ts,
                    isRightFoot = false,
                    confidence = maxOf(temporal.pTrip, 0.85f),
                    source = StepSource.VISION,
                    isTrip = true
                )
            } else {
                null
            }
        }

        val hipLift = feature.channels[0]
        val currLiftMm = computeVerticalLiftMm(feature)
        val isAirborneNow = hipLift > 0.08f
        if (isAirborneNow && airborneStartMs < 0L) {
            airborneStartMs = ts
        } else if (!isAirborneNow && airborneStartMs >= 0L) {
            lastFlightMs = (ts - airborneStartMs).coerceIn(40L, 900L)
            airborneStartMs = -1L
        }

        val p = if (temporal.isDegradedFallback) {
            // Deterministic fallback combines hip lift + audio MAD
            (temporal.pJump * 0.7f + (if (feature.channels[17] > 1.5f) 0.3f else 0f)).coerceIn(0f, 1f)
        } else {
            temporal.pJump * (0.35f + 0.65f * temporal.pActive)
        }

        var event: DecodedEvent? = null
        val blocked = prevBlockedByTripOrWalk ||
            feature.isWalkingStepFlag ||
            (prevTs - lastTripMs) <= POST_TRIP_COOLDOWN_MS
        val hasCalibratedLift = maxOf(prevPrevLiftMm, prevLiftMm, currLiftMm) >= MIN_CALIBRATED_LIFT_MM
        // 3-point local peak detector on causal probability stream + calibrated kinematic phase lock
        if (!blocked &&
            hasCalibratedLift &&
            prevProb >= PROB_THRESHOLD_LIVE &&
            prevProb >= prevPrevProb &&
            prevProb > p &&
            (prevTs - lastJumpMs) >= MIN_JUMP_REFRACTORY_MS
        ) {
            lastJumpMs = prevTs
            val src = when {
                feature.channels[17] > 1.4f && prevHipLift > 0.06f -> StepSource.FUSED
                feature.channels[17] > 1.6f -> StepSource.AUDIO
                else -> StepSource.VISION
            }
            event = DecodedEvent(
                timestampMs = prevTs,
                isRightFoot = true,
                confidence = prevProb,
                source = src,
                jumpAmplitude = max(0f, prevHipLift),
                flightMs = lastFlightMs
            )
        }

        prevPrevProb = prevProb
        prevProb = p
        prevTs = ts
        prevHipLift = hipLift
        prevPrevLiftMm = prevLiftMm
        prevLiftMm = currLiftMm
        prevBlockedByTripOrWalk = feature.isWalkingStepFlag
        return event
    }

    override fun finalizeBatch(features: List<FeatureFrame>, temporals: List<TemporalOutput>): List<DecodedEvent> {
        reset()
        val n = minOf(features.size, temporals.size)
        if (n < 3) return emptyList()
        val events = ArrayList<DecodedEvent>()
        var lastMs = -10_000L
        var batchLastTripMs = -10_000L

        for (i in 1 until n - 1) {
            val f = features[i]
            val t = temporals[i]
            if (f.isTripJerkFlag || t.pTrip >= TRIP_PROB_THRESHOLD) {
                val emitTrip = (f.timestampMs - batchLastTripMs) > TRIP_COOLDOWN_DEDUP_MS
                batchLastTripMs = f.timestampMs
                if (emitTrip) {
                    events.add(
                        DecodedEvent(
                            timestampMs = f.timestampMs,
                            isRightFoot = false,
                            confidence = maxOf(t.pTrip, 0.85f),
                            source = StepSource.VISION,
                            isTrip = true
                        )
                    )
                }
                continue
            }
            if (f.isWalkingStepFlag || (f.timestampMs - batchLastTripMs) <= POST_TRIP_COOLDOWN_MS) {
                continue
            }
            val liftPrev = computeVerticalLiftMm(features[i - 1])
            val liftCur = computeVerticalLiftMm(f)
            val liftNext = computeVerticalLiftMm(features[i + 1])
            if (maxOf(liftPrev, liftCur, liftNext) < MIN_CALIBRATED_LIFT_MM) {
                continue
            }
            val pPrev = temporals[i - 1].pJump * (0.35f + 0.65f * temporals[i - 1].pActive)
            val pCur = t.pJump * (0.35f + 0.65f * t.pActive)
            val pNext = temporals[i + 1].pJump * (0.35f + 0.65f * temporals[i + 1].pActive)

            if (pCur >= PROB_THRESHOLD_STUDIO &&
                pCur >= pPrev &&
                pCur > pNext &&
                (f.timestampMs - lastMs) >= MIN_JUMP_REFRACTORY_MS
            ) {
                lastMs = f.timestampMs
                val src = when {
                    f.channels[17] > 1.3f && f.channels[0] > 0.05f -> StepSource.FUSED
                    f.channels[17] > 1.5f -> StepSource.AUDIO
                    else -> StepSource.VISION
                }
                events.add(
                    DecodedEvent(
                        timestampMs = f.timestampMs,
                        isRightFoot = true,
                        confidence = pCur,
                        source = src,
                        jumpAmplitude = max(0f, f.channels[0]),
                        flightMs = 0L
                    )
                )
            }
        }
        return events
    }
}
