package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.PhysicalScaleCalibrator
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.audio.FluxSample
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong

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
    val isTrip: Boolean = false,
    val subFrameTimestampMs: Double = timestampMs.toDouble(),
    val ropeToLandingMs: Float = Float.NaN
)

data class RopeToLandingSummary(
    val perJumpLatencyMs: FloatArray = FloatArray(0),
    val meanLatencyMs: Float = Float.NaN,
    val medianLatencyMs: Float = Float.NaN,
    val validPairs: Int = 0
)

object RopeToLandingEstimator {

    private fun ankleYAt(pose: PoseFrame): Float {
        val lAnk = pose.landmarks[BodyLandmark.LEFT_ANKLE] ?: pose.landmarks[BodyLandmark.LEFT_HEEL]
        val rAnk = pose.landmarks[BodyLandmark.RIGHT_ANKLE] ?: pose.landmarks[BodyLandmark.RIGHT_HEEL]
        val ly = lAnk?.y?.takeIf { it.isFinite() }
        val ry = rAnk?.y?.takeIf { it.isFinite() }
        return when {
            ly != null && ry != null -> 0.5f * (ly + ry)
            ly != null -> ly
            ry != null -> ry
            else -> Float.NaN
        }
    }

    private fun lowerBoundPose(poses: List<PoseFrame>, targetMs: Double): Int {
        var lo = 0
        var hi = poses.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (poses[mid].timestampMs.toDouble() < targetMs) lo = mid + 1 else hi = mid
        }
        return lo
    }

    private fun lowerBoundFlux(flux: List<FluxSample>, targetMs: Double): Int {
        var lo = 0
        var hi = flux.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (flux[mid].timestampMs.toDouble() < targetMs) lo = mid + 1 else hi = mid
        }
        return lo
    }

    fun computeLatencies(
        poses: List<PoseFrame>,
        audioFlux200Hz: List<FluxSample>,
        jumpTimestampsMs: List<Double>
    ): RopeToLandingSummary {
        if (poses.size < 3 || audioFlux200Hz.size < 3 || jumpTimestampsMs.isEmpty()) {
            return RopeToLandingSummary()
        }
        val collected = ArrayList<Float>(jumpTimestampsMs.size)
        for (tJump in jumpTimestampsMs) {
            if (!tJump.isFinite()) continue
            val landWinStart = tJump - 120.0
            val landWinEnd = tJump + 180.0
            var bestPoseIdx = -1
            var bestAnkleY = Float.NEGATIVE_INFINITY

            var i = max(1, lowerBoundPose(poses, landWinStart))
            while (i < poses.size - 1) {
                val ts = poses[i].timestampMs.toDouble()
                if (ts > landWinEnd) break
                val yPrev = ankleYAt(poses[i - 1])
                val yCurr = ankleYAt(poses[i])
                val yNext = ankleYAt(poses[i + 1])
                if (yPrev.isFinite() && yCurr.isFinite() && yNext.isFinite() &&
                    yCurr >= yPrev && yCurr > yNext && yCurr > min(yPrev, yNext) &&
                    yCurr > bestAnkleY
                ) {
                    bestAnkleY = yCurr
                    bestPoseIdx = i
                }
                i++
            }
            if (bestPoseIdx < 0) continue

            val pPrev = poses[bestPoseIdx - 1]
            val pCurr = poses[bestPoseIdx]
            val pNext = poses[bestPoseIdx + 1]
            val poseStepMs = if (pNext.timestampMs > pPrev.timestampMs) {
                ((pNext.timestampMs - pPrev.timestampMs) * 0.5).coerceIn(5.0, 100.0)
            } else {
                33.3333
            }
            val tLandMs = JumpvexNativeBridge.interpolatePeakMs(
                yPrev = ankleYAt(pPrev),
                yCurr = ankleYAt(pCurr),
                yNext = ankleYAt(pNext),
                frameTimestampMs = pCurr.timestampMs.toDouble(),
                frameStepMs = poseStepMs
            )

            val ropeWinStart = tLandMs - 80.0
            val ropeWinEnd = tLandMs + 20.0
            val fluxStart = lowerBoundFlux(audioFlux200Hz, ropeWinStart)
            var hasCoincident = false
            var j = fluxStart
            while (j < audioFlux200Hz.size) {
                val ft = audioFlux200Hz[j].timestampMs.toDouble()
                if (ft > ropeWinEnd) break
                if (audioFlux200Hz[j].coincidentJumpEnergy > 0f) {
                    hasCoincident = true
                    break
                }
                j++
            }
            var bestAudioIdx = -1
            var bestAudioEnergy = 0f
            j = max(1, fluxStart)
            while (j < audioFlux200Hz.size - 1) {
                val ft = audioFlux200Hz[j].timestampMs.toDouble()
                if (ft > ropeWinEnd) break
                val sPrev = audioFlux200Hz[j - 1]
                val sCurr = audioFlux200Hz[j]
                val sNext = audioFlux200Hz[j + 1]
                val ePrev = if (hasCoincident) sPrev.coincidentJumpEnergy else max(sPrev.whooshHigh, sPrev.wideHigh)
                val eCurr = if (hasCoincident) sCurr.coincidentJumpEnergy else max(sCurr.whooshHigh, sCurr.wideHigh)
                val eNext = if (hasCoincident) sNext.coincidentJumpEnergy else max(sNext.whooshHigh, sNext.wideHigh)
                if (eCurr > 0f && eCurr >= ePrev && eCurr > eNext && eCurr > bestAudioEnergy) {
                    bestAudioEnergy = eCurr
                    bestAudioIdx = j
                }
                j++
            }
            if (bestAudioIdx < 0) continue

            val aPrev = audioFlux200Hz[bestAudioIdx - 1]
            val aCurr = audioFlux200Hz[bestAudioIdx]
            val aNext = audioFlux200Hz[bestAudioIdx + 1]
            val ePrev = if (hasCoincident) aPrev.coincidentJumpEnergy else max(aPrev.whooshHigh, aPrev.wideHigh)
            val eCurr = if (hasCoincident) aCurr.coincidentJumpEnergy else max(aCurr.whooshHigh, aCurr.wideHigh)
            val eNext = if (hasCoincident) aNext.coincidentJumpEnergy else max(aNext.whooshHigh, aNext.wideHigh)
            val audioStepMs = if (aNext.timestampMs > aPrev.timestampMs) {
                ((aNext.timestampMs - aPrev.timestampMs) * 0.5).coerceIn(2.0, 25.0)
            } else {
                5.0
            }
            val tRopeMs = JumpvexNativeBridge.interpolatePeakMs(
                yPrev = ePrev,
                yCurr = eCurr,
                yNext = eNext,
                frameTimestampMs = aCurr.timestampMs.toDouble(),
                frameStepMs = audioStepMs
            )

            val latencyMs = (tLandMs - tRopeMs).toFloat()
            if (latencyMs.isFinite() && latencyMs in -10f..120f) {
                collected.add(latencyMs)
            }
        }
        if (collected.isEmpty()) {
            return RopeToLandingSummary()
        }
        val arr = FloatArray(collected.size) { collected[it] }
        var sum = 0.0
        for (v in arr) sum += v.toDouble()
        val mean = (sum / arr.size).toFloat()
        val sorted = arr.copyOf()
        sorted.sort()
        val mid = sorted.size / 2
        val median = if ((sorted.size and 1) == 1) sorted[mid] else 0.5f * (sorted[mid - 1] + sorted[mid])
        return RopeToLandingSummary(
            perJumpLatencyMs = arr,
            meanLatencyMs = mean,
            medianLatencyMs = median,
            validPairs = arr.size
        )
    }
}

interface ModeDecoder {
    fun reset()
    fun processFrame(feature: FeatureFrame, temporal: TemporalOutput): DecodedEvent?
    fun finalizeBatch(features: List<FeatureFrame>, temporals: List<TemporalOutput>): List<DecodedEvent>
}

/**
 * Unified standard jump decoder for Regular / Freestyle / Shuffle sessions.
 * Combines neural `pJump` & `pActive` with calibrated kinematic hip/ankle phase lock (`>= 1.5 cm`),
 * physical refractory cooldown gating (`>= 100 ms`), and sub-frame parabolic peak interpolation (`[CAM-05]`).
 */
class StandardSkipDecoder(
    private var scaleCalibrator: PhysicalScaleCalibrator? = null,
    /** Experimental offline gate only; Live processFrame and existing callers retain the baseline. */
    private val batchSessionConsensusEnabled: Boolean = false,
    private val consensusMinModelScore: Double = 0.54,
    private val consensusMinKinematicLift: Double = 0.020,
    private val consensusMinHipLift: Double = 0.012,
    private val consensusMinDistalConf: Double = 0.40,
    private val consensusMinWristActivity: Double = 0.0
) : ModeDecoder {

    companion object {
        /** Physical lower bound: no more than 600 jumps per minute. */
        const val MIN_JUMP_REFRACTORY_MS = 100L
        /** Python hold-out parity gap used by selectPeakIndices / consensus batch tests. */
        const val MAX_CAPTURE_GAP_MS = 40L
        /** Live & general batch gap tolerance: avoids false resets on 20-24 FPS mid-range cameras (42-50 ms dt). */
        const val LIVE_MAX_CAPTURE_GAP_MS = 150L
        const val MIN_PHYSICAL_REFRACTORY_MS = 100L
        const val MIN_CALIBRATED_LIFT_MM = 15.0f
        private const val DEFAULT_LEG_HEIGHT_MM = PhysicalScaleCalibrator.DEFAULT_ATHLETE_HEIGHT_MM * 0.50f
        private const val POST_TRIP_COOLDOWN_MS = 220L
        private const val TRIP_COOLDOWN_DEDUP_MS = 450L
        private const val PROB_THRESHOLD_LIVE = 0.48f
        private const val PROB_THRESHOLD_STUDIO = 0.54f
        private const val TRIP_PROB_THRESHOLD = 0.72f

        /** Numerical parity helper for the Python Studio decoder and batch tests. */
        internal fun selectPeakIndices(scores: FloatArray, timestamps: LongArray,
            threshold: Float): IntArray {
            require(scores.size == timestamps.size)
            if (scores.size < 3 || !threshold.isFinite()) return IntArray(0)
            val selected = IntArray(scores.size)
            var count = 0
            var lastTs: Long? = null
            var i = 1
            while (i < scores.lastIndex) {
                val ts = timestamps[i]
                val previousFrameTs = timestamps[i - 1]
                if (ts <= previousFrameTs ||
                    (previousFrameTs <= Long.MAX_VALUE - MAX_CAPTURE_GAP_MS &&
                        ts > previousFrameTs + MAX_CAPTURE_GAP_MS)) {
                    lastTs = null
                }
                val prev = scores[i - 1]
                val current = scores[i]
                val next = scores[i + 1]
                if (prev.isFinite() && current.isFinite() && next.isFinite() &&
                    current >= threshold && current >= prev && current > next) {
                    if (lastTs == null || ts - lastTs!! >= MIN_JUMP_REFRACTORY_MS) {
                        selected[count++] = i
                        lastTs = ts
                    }
                }
                i++
            }
            return selected.copyOf(count)
        }
    }

    private var lastJumpMs = -10_000L
    private var lastTripMs = -10_000L
    private var prevProb = 0f
    private var prevPrevProb = 0f
    private var prevTs = 0L
    private var prevPrevTs = 0L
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
        prevPrevTs = 0L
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
        if (prevTs != 0L && (ts <= prevTs ||
                (prevTs <= Long.MAX_VALUE - LIVE_MAX_CAPTURE_GAP_MS &&
                    ts > prevTs + LIVE_MAX_CAPTURE_GAP_MS))) {
            // Capture sessions are independent; never carry a peak or refractory state across a gap.
            lastJumpMs = -10_000L
            prevProb = 0f
            prevPrevProb = 0f
            prevPrevTs = 0L
            prevTs = 0L
            prevHipLift = 0f
            prevPrevLiftMm = 0f
            prevLiftMm = 0f
            prevBlockedByTripOrWalk = false
            airborneStartMs = -1L
        }
        if (feature.isTripJerkFlag || temporal.pTrip >= TRIP_PROB_THRESHOLD) {
            val emitTrip = (ts - lastTripMs) > TRIP_COOLDOWN_DEDUP_MS
            lastTripMs = ts
            prevPrevProb = 0f
            prevProb = 0f
            prevPrevTs = 0L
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
        if (!p.isFinite()) {
            prevPrevProb = prevProb
            prevProb = 0f
            prevPrevTs = prevTs
            prevTs = ts
            prevHipLift = hipLift
            prevPrevLiftMm = prevLiftMm
            prevLiftMm = currLiftMm
            return null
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
            val stepMs = if (prevPrevTs > 0L && prevTs > prevPrevTs) {
                (prevTs - prevPrevTs).toDouble().coerceIn(5.0, 100.0)
            } else {
                33.3333
            }
            val refinedMs = JumpvexNativeBridge.interpolatePeakMs(
                yPrev = prevPrevProb,
                yCurr = prevProb,
                yNext = p,
                frameTimestampMs = prevTs.toDouble(),
                frameStepMs = stepMs
            )
            val roundedMs = refinedMs.roundToLong()
            lastJumpMs = roundedMs
            val src = when {
                feature.channels[17] > 1.4f && prevHipLift > 0.06f -> StepSource.FUSED
                feature.channels[17] > 1.6f -> StepSource.AUDIO
                else -> StepSource.VISION
            }
            event = DecodedEvent(
                timestampMs = roundedMs,
                isRightFoot = true,
                confidence = prevProb,
                source = src,
                jumpAmplitude = max(0f, prevHipLift),
                flightMs = lastFlightMs,
                subFrameTimestampMs = refinedMs
            )
        }

        prevPrevProb = prevProb
        prevProb = p
        prevPrevTs = prevTs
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
        if (batchSessionConsensusEnabled) return finalizeConsensusBatch(features, temporals, n)
        val events = ArrayList<DecodedEvent>()
        var lastMs = -10_000L
        var batchLastTripMs = -10_000L
        var previousTs = features[0].timestampMs
        var batchAirborneStartMs = if (features[0].channels[0] > 0.08f) features[0].timestampMs else -1L
        var batchLastFlightMs = 0L

        for (i in 1 until n - 1) {
            val f = features[i]
            val t = temporals[i]
            val captureReset = f.timestampMs <= previousTs ||
                (previousTs <= Long.MAX_VALUE - LIVE_MAX_CAPTURE_GAP_MS &&
                    f.timestampMs > previousTs + LIVE_MAX_CAPTURE_GAP_MS)
            if (captureReset) {
                lastMs = Long.MIN_VALUE
                batchAirborneStartMs = -1L
            }
            previousTs = f.timestampMs
            val isAirborneNow = f.channels[0] > 0.08f
            if (isAirborneNow && batchAirborneStartMs < 0L) {
                batchAirborneStartMs = f.timestampMs
            } else if (!isAirborneNow && batchAirborneStartMs >= 0L) {
                batchLastFlightMs = (f.timestampMs - batchAirborneStartMs).coerceIn(40L, 900L)
                batchAirborneStartMs = -1L
            }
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
            if (!pPrev.isFinite() || !pCur.isFinite() || !pNext.isFinite()) continue

            if (pCur >= PROB_THRESHOLD_STUDIO &&
                pCur >= pPrev &&
                pCur > pNext &&
                (lastMs == Long.MIN_VALUE || f.timestampMs - lastMs >= MIN_JUMP_REFRACTORY_MS)
            ) {
                val stepMs = ((features[i + 1].timestampMs - features[i - 1].timestampMs) * 0.5)
                    .coerceIn(5.0, 100.0)
                val refinedMs = JumpvexNativeBridge.interpolatePeakMs(
                    yPrev = pPrev,
                    yCurr = pCur,
                    yNext = pNext,
                    frameTimestampMs = f.timestampMs.toDouble(),
                    frameStepMs = stepMs
                )
                val roundedMs = refinedMs.roundToLong()
                lastMs = roundedMs
                val src = when {
                    f.channels[17] > 1.3f && f.channels[0] > 0.05f -> StepSource.FUSED
                    f.channels[17] > 1.5f -> StepSource.AUDIO
                    else -> StepSource.VISION
                }
                events.add(
                    DecodedEvent(
                        timestampMs = roundedMs,
                        isRightFoot = true,
                        confidence = pCur,
                        source = src,
                        jumpAmplitude = max(0f, f.channels[0]),
                        flightMs = if (batchAirborneStartMs >= 0L) (f.timestampMs - batchAirborneStartMs).coerceIn(40L, 900L) else batchLastFlightMs,
                        subFrameTimestampMs = refinedMs
                    )
                )
            }
        }
        return events
    }

    /** Offline lookahead is required to remove complete inactive runs and bound bounce windows.
     * This gates already-computed model outputs; it does not rerun/reset neural inference.
     * Scratch storage is allocated once per batch, never in the frame/gate loops.
     */
    private fun finalizeConsensusBatch(
        features: List<FeatureFrame>, temporals: List<TemporalOutput>, n: Int
    ): List<DecodedEvent> {
        val gate = SessionConsensusGate(n)
        gate.splitSessions(features, frameCount = n, maxGapMs = LIVE_MAX_CAPTURE_GAP_MS)
        val events = ArrayList<DecodedEvent>()
        var session = 0
        while (session < gate.sessionCount) {
            val start = gate.sessionStart(session)
            val end = gate.sessionEnd(session)
            var lastMs = Long.MIN_VALUE
            var airborneStartMs = if (start < end && features[start].channels[0] > 0.08f) features[start].timestampMs else -1L
            var lastFlightMs = 0L
            var i = start + 1
            while (i < end - 1) {
                val curTs = features[i].timestampMs
                val isAirNow = features[i].channels[0] > 0.08f
                if (isAirNow && airborneStartMs < 0L) {
                    airborneStartMs = curTs
                } else if (!isAirNow && airborneStartMs >= 0L) {
                    lastFlightMs = (curTs - airborneStartMs).coerceIn(40L, 900L)
                    airborneStartMs = -1L
                }
                val previous = temporals[i - 1]
                val current = temporals[i]
                val next = temporals[i + 1]
                val pPrevious = previous.pJump * (0.35f + 0.65f * previous.pActive)
                val score = current.pJump * (0.35f + 0.65f * current.pActive)
                val pNext = next.pJump * (0.35f + 0.65f * next.pActive)
                val ts = features[i].timestampMs
                if (!features[i].isWalkingStepFlag && !features[i].isTripJerkFlag &&
                    current.pTrip < TRIP_PROB_THRESHOLD &&
                    score >= pPrevious && score > pNext &&
                    (lastMs == Long.MIN_VALUE || ts - lastMs >= MIN_JUMP_REFRACTORY_MS) &&
                    gate.passesPeakConsensusGate(
                        features,
                        score.toDouble(),
                        maxOf(start, i - 7),
                        minOf(end, i + 8),
                        minModelScore = consensusMinModelScore,
                        minKinematicLift = consensusMinKinematicLift,
                        minHipLift = consensusMinHipLift,
                        minDistalConf = consensusMinDistalConf,
                        minWristActivity = consensusMinWristActivity
                    )
                ) {
                    // Preserve frame-index order even when capture timestamps reset between sessions.
                    var audioSupported = false
                    var j = maxOf(start, i - 7)
                    val windowEnd = minOf(end, i + 8)
                    while (j < windowEnd) {
                        val channels = features[j].channels
                        if (channels[16] >= 0.60f && channels[17] >= 1.50f) audioSupported = true
                        j++
                    }
                    val stepMs = ((features[i + 1].timestampMs - features[i - 1].timestampMs) * 0.5)
                        .coerceIn(5.0, 100.0)
                    val refinedMs = JumpvexNativeBridge.interpolatePeakMs(
                        yPrev = pPrevious,
                        yCurr = score,
                        yNext = pNext,
                        frameTimestampMs = ts.toDouble(),
                        frameStepMs = stepMs
                    )
                    val evFlightMs = if (airborneStartMs >= 0L) (ts - airborneStartMs).coerceIn(40L, 900L) else lastFlightMs
                    events.add(
                        DecodedEvent(
                            timestampMs = ts,
                            isRightFoot = true,
                            confidence = score,
                            source = if (audioSupported) StepSource.FUSED else StepSource.VISION,
                            jumpAmplitude = kotlin.math.abs(features[i].channels[0]),
                            flightMs = evFlightMs,
                            subFrameTimestampMs = refinedMs
                        )
                    )
                    lastMs = ts
                }
                i++
            }
            session++
        }
        return events
    }

}
