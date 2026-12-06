package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.TemporalOutput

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
 * Combines neural `pJump` & `pActive` with kinematic hip/ankle prominence and cooldown gating.
 */
class StandardSkipDecoder : ModeDecoder {

    companion object {
        private const val MIN_JUMP_REFRACTORY_MS = 165L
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
    private var prevBlockedByTripOrWalk = false
    private var airborneStartMs = -1L
    private var lastFlightMs = 0L

    override fun reset() {
        lastJumpMs = -10_000L
        lastTripMs = -10_000L
        prevProb = 0f
        prevPrevProb = 0f
        prevTs = 0L
        prevHipLift = 0f
        prevBlockedByTripOrWalk = false
        airborneStartMs = -1L
        lastFlightMs = 0L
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
        // 3-point local peak detector on causal probability stream
        if (!blocked &&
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
                jumpAmplitude = kotlin.math.max(0f, prevHipLift),
                flightMs = lastFlightMs
            )
        }

        prevPrevProb = prevProb
        prevProb = p
        prevTs = ts
        prevHipLift = hipLift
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
                        jumpAmplitude = kotlin.math.max(0f, f.channels[0]),
                        flightMs = 0L
                    )
                )
            }
        }
        return events
    }
}
