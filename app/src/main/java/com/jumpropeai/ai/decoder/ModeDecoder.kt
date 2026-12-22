package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.PhysicalScaleCalibrator
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.audio.FluxSample
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong

enum class SessionMode {
    AUTO,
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
                fun safeE(s: FluxSample): Float {
                    val raw = if (hasCoincident) {
                        s.coincidentJumpEnergy
                    } else {
                        max(if (s.whooshHigh.isFinite()) s.whooshHigh else 0f, if (s.wideHigh.isFinite()) s.wideHigh else 0f)
                    }
                    return if (raw.isFinite()) raw else 0f
                }
                val ePrev = safeE(sPrev)
                val eCurr = safeE(sCurr)
                val eNext = safeE(sNext)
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
 * physical refractory cooldown gating (`>= 100 ms`), sub-frame parabolic peak interpolation (`[CAM-05]`),
 * and offline Zero-GC 2-State Viterbi HMM Session Gate + Cadence-Aware Semi-Markov DP decoding (`[AI-19]`).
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

        // [AI-19] 2-State Viterbi HMM (IDLE=0, ACTIVE=1) log-transition parameters
        private const val HMM_LOG_STAY_IDLE = -0.05f
        private const val HMM_LOG_IDLE_TO_ACTIVE = -2.30f
        private const val HMM_LOG_STAY_ACTIVE = -0.08f
        private const val HMM_LOG_ACTIVE_TO_IDLE = -2.10f
        private const val HMM_MIN_BOUT_PEAKS = 2
        private const val HMM_BOUT_MAX_GAP_MS = 1600L
        private const val HMM_SHORT_CLIP_EXEMPT_MS = 1200L

        // [AI-19] Cadence-Aware Semi-Markov DP bounds
        private const val DP_MAX_LOOKBACK_MS = 2500L
        private const val DP_ADAPTIVE_REFRACTORY_FRAC = 0.55f
        private const val DP_ADAPTIVE_REFRACTORY_CAP_MS = 260L
        private const val DP_CADENCE_BONUS_WEIGHT = 0.08f

        /** Numerical parity helper for the Python Studio decoder and batch tests. */
        internal fun selectPeakIndices(
            scores: FloatArray,
            timestamps: LongArray,
            threshold: Float
        ): IntArray {
            require(scores.size == timestamps.size)
            if (scores.size < 3 || !threshold.isFinite()) return IntArray(0)
            val selected = IntArray(scores.size)
            var count = 0
            var hasLastTs = false
            var lastTs = 0L
            var i = 1
            while (i < scores.lastIndex) {
                val ts = timestamps[i]
                val previousFrameTs = timestamps[i - 1]
                if (ts <= previousFrameTs ||
                    (previousFrameTs <= Long.MAX_VALUE - MAX_CAPTURE_GAP_MS &&
                        ts > previousFrameTs + MAX_CAPTURE_GAP_MS)
                ) {
                    hasLastTs = false
                }
                val prev = scores[i - 1]
                val current = scores[i]
                val next = scores[i + 1]
                if (prev.isFinite() && current.isFinite() && next.isFinite() &&
                    current >= threshold && current >= prev && current > next
                ) {
                    if (!hasLastTs || ts - lastTs >= MIN_JUMP_REFRACTORY_MS) {
                        selected[count++] = i
                        lastTs = ts
                        hasLastTs = true
                    }
                }
                i++
            }
            return selected.copyOf(count)
        }

        /**
         * [AI-19] Zero-GC 2-State Viterbi HMM Session Gate (IDLE vs ACTIVE).
         *
         * Writes the optimal Viterbi state path (`true` = ACTIVE, `false` = IDLE) into [outActive]
         * for frames `[start, end)` using caller-owned scratch arrays (`dpIdle`, `dpActive`,
         * `backIdle`, `backActive`) with zero per-frame allocations.
         */
        internal fun runViterbiSessionGate(
            features: List<FeatureFrame>,
            temporals: List<TemporalOutput>,
            start: Int,
            end: Int,
            activeWeight: Float,
            dpIdle: FloatArray,
            dpActive: FloatArray,
            backIdle: ByteArray,
            backActive: ByteArray,
            outActive: BooleanArray
        ) {
            val len = end - start
            if (len <= 0) return
            val baseWeight = 1f - activeWeight

            for (offset in 0 until len) {
                val idx = start + offset
                val f = features[idx]
                val t = temporals[idx]
                val rawActive = if (t.pActive.isFinite()) t.pActive.coerceIn(0f, 1f) else 0f
                val rawJump = if (t.pJump.isFinite()) t.pJump.coerceIn(0f, 1f) else 0f
                val combined = (rawJump * (baseWeight + activeWeight * rawActive)).coerceIn(0f, 1f)
                val obs = if (f.isTripJerkFlag || f.isWalkingStepFlag || t.pTrip >= TRIP_PROB_THRESHOLD) {
                    0.02f
                } else {
                    (0.65f * rawActive + 0.35f * combined).coerceIn(0.01f, 0.99f)
                }
                val emitActive = ln(obs.toDouble()).toFloat()
                val emitIdle = ln((1f - obs).toDouble()).toFloat()

                if (offset == 0) {
                    dpIdle[0] = emitIdle
                    dpActive[0] = HMM_LOG_IDLE_TO_ACTIVE * 0.5f + emitActive
                    backIdle[0] = 0
                    backActive[0] = 1
                } else {
                    val stayIdle = dpIdle[offset - 1] + HMM_LOG_STAY_IDLE
                    val activeToIdle = dpActive[offset - 1] + HMM_LOG_ACTIVE_TO_IDLE
                    if (stayIdle >= activeToIdle) {
                        dpIdle[offset] = stayIdle + emitIdle
                        backIdle[offset] = 0
                    } else {
                        dpIdle[offset] = activeToIdle + emitIdle
                        backIdle[offset] = 1
                    }

                    val stayActive = dpActive[offset - 1] + HMM_LOG_STAY_ACTIVE
                    val idleToActive = dpIdle[offset - 1] + HMM_LOG_IDLE_TO_ACTIVE
                    if (stayActive >= idleToActive) {
                        dpActive[offset] = stayActive + emitActive
                        backActive[offset] = 1
                    } else {
                        dpActive[offset] = idleToActive + emitActive
                        backActive[offset] = 0
                    }
                }
            }

            // Backtrace optimal Viterbi state path
            var state = if (dpActive[len - 1] > dpIdle[len - 1]) 1 else 0
            for (offset in len - 1 downTo 0) {
                outActive[start + offset] = (state == 1)
                state = if (state == 1) backActive[offset].toInt() else backIdle[offset].toInt()
            }
        }

        /**
         * [AI-19] Zero-GC Cadence-Aware Semi-Markov DP Decoder.
         *
         * Selects the globally optimal sequence of jump peaks from `[0, candCount)` subject to an
         * adaptive cadence refractory window (always enforcing `>= minRefractoryMs >= 100 ms`),
         * then applies the Viterbi bout gate (requiring `>= 2` rhythmic peaks in bouts within
         * recordings `>= 1200 ms`, while keeping short `< 1200 ms` synthetic single-jump clips
         * backward-compatible).
         *
         * Writes selected candidate indices (in chronological order) into [outSelected] and returns
         * the count of selected peaks.
         */
        internal fun decodeCandidatesSemiMarkovDp(
            candFrameIdx: IntArray,
            candTsMs: LongArray,
            candScores: FloatArray,
            candCount: Int,
            minRefractoryMs: Long,
            scoreThreshold: Float,
            sessionDurationMs: Long,
            isActiveFrame: BooleanArray,
            dpScore: FloatArray,
            dpParent: IntArray,
            cadenceScratch: LongArray,
            outSelected: IntArray
        ): Int {
            if (candCount <= 0) return 0
            val physFloorMs = max(MIN_PHYSICAL_REFRACTORY_MS, minRefractoryMs)

            // 1. Estimate median local cadence from strong peaks to adapt refractory window
            var strongCount = 0
            var prevStrongTs = Long.MIN_VALUE
            val strongThreshold = min(0.95f, scoreThreshold + 0.08f)
            for (k in 0 until candCount) {
                if (candScores[k] >= strongThreshold) {
                    val ts = candTsMs[k]
                    if (prevStrongTs != Long.MIN_VALUE) {
                        val dt = ts - prevStrongTs
                        if (dt in physFloorMs..HMM_BOUT_MAX_GAP_MS) {
                            cadenceScratch[strongCount++] = dt
                        }
                    }
                    prevStrongTs = ts
                }
            }
            val medianCadenceMs = if (strongCount >= 2) {
                cadenceScratch.sort(0, strongCount)
                cadenceScratch[strongCount / 2]
            } else {
                0L
            }
            val adaptiveRefractoryMs = if (medianCadenceMs > 0L) {
                val scaled = (medianCadenceMs * DP_ADAPTIVE_REFRACTORY_FRAC).toLong()
                max(physFloorMs, min(scaled, DP_ADAPTIVE_REFRACTORY_CAP_MS))
            } else {
                physFloorMs
            }

            // 2. Semi-Markov DP forward pass (O(candCount) amortized with bounded lookback + O(1) prefix-max post-pause)
            var bestEnd = 0
            var bestTotal = Float.NEGATIVE_INFINITY
            var farPtr = 0
            var farBestVal = Float.NEGATIVE_INFINITY
            var farBestIdx = -1
            for (k in 0 until candCount) {
                val tsK = candTsMs[k]
                while (farPtr < k && tsK - candTsMs[farPtr] > DP_MAX_LOOKBACK_MS) {
                    val farScore = dpScore[farPtr]
                    if (farScore > farBestVal) {
                        farBestVal = farScore
                        farBestIdx = farPtr
                    }
                    farPtr++
                }

                val baseScore = candScores[k]
                var bestVal = baseScore
                var bestPrev = -1

                // Allow starting a new bout after a long pause (> DP_MAX_LOOKBACK_MS) from the optimal prior peak
                if (farBestIdx >= 0) {
                    val total = farBestVal + baseScore
                    if (total > bestVal) {
                        bestVal = total
                        bestPrev = farBestIdx
                    }
                }

                var j = k - 1
                while (j >= farPtr) {
                    val dt = tsK - candTsMs[j]
                    if (dt > DP_MAX_LOOKBACK_MS) {
                        val total = dpScore[j] + baseScore
                        if (total > bestVal) {
                            bestVal = total
                            bestPrev = j
                        }
                    } else if (dt >= adaptiveRefractoryMs) {
                        val cadenceBonus = if (medianCadenceMs > 0L && dt <= HMM_BOUT_MAX_GAP_MS) {
                            val ratio = dt.toFloat() / medianCadenceMs.toFloat()
                            val diff = ratio - 1f
                            DP_CADENCE_BONUS_WEIGHT * exp((-(diff * diff) / 0.18f).toDouble()).toFloat()
                        } else {
                            0f
                        }
                        val total = dpScore[j] + baseScore + cadenceBonus
                        if (total > bestVal) {
                            bestVal = total
                            bestPrev = j
                        }
                    }
                    j--
                }

                dpScore[k] = bestVal
                dpParent[k] = bestPrev
                if (bestVal > bestTotal) {
                    bestTotal = bestVal
                    bestEnd = k
                }
            }

            // 3. Backtrack optimal peak chain into outSelected (reversed, then flip in-place)
            var selCount = 0
            var cur = bestEnd
            while (cur >= 0) {
                outSelected[selCount++] = cur
                cur = dpParent[cur]
            }
            var lo = 0
            var hi = selCount - 1
            while (lo < hi) {
                val tmp = outSelected[lo]
                outSelected[lo] = outSelected[hi]
                outSelected[hi] = tmp
                lo++
                hi--
            }

            // 4. Viterbi HMM Bout Confirmation Gate:
            // On recordings >= 1200 ms, require >= 2 rhythmic peaks (within 1600 ms) per bout,
            // suppressing isolated single-spike false positives in IDLE regions.
            if (sessionDurationMs < HMM_SHORT_CLIP_EXEMPT_MS) {
                return selCount
            }

            var writeIdx = 0
            var boutStart = 0
            while (boutStart < selCount) {
                var boutEnd = boutStart + 1
                while (boutEnd < selCount) {
                    val gapMs = candTsMs[outSelected[boutEnd]] - candTsMs[outSelected[boutEnd - 1]]
                    if (gapMs > HMM_BOUT_MAX_GAP_MS) break
                    boutEnd++
                }
                val boutLen = boutEnd - boutStart
                if (boutLen >= HMM_MIN_BOUT_PEAKS) {
                    var activeHits = 0
                    for (b in boutStart until boutEnd) {
                        val fIdx = candFrameIdx[outSelected[b]]
                        if (fIdx in isActiveFrame.indices && isActiveFrame[fIdx]) {
                            activeHits++
                        }
                    }
                    // Confirm bout only if Viterbi HMM marked at least 1 peak ACTIVE (or mask unavailable)
                    if (isActiveFrame.isEmpty() || activeHits > 0) {
                        for (b in boutStart until boutEnd) {
                            outSelected[writeIdx++] = outSelected[b]
                        }
                    }
                }
                boutStart = boutEnd
            }
            return writeIdx
        }
    }

    private var lastJumpMs = Long.MIN_VALUE
    private var lastTripMs = Long.MIN_VALUE
    private var prevProb = 0f
    private var prevPrevProb = 0f
    private var prevTs = Long.MIN_VALUE
    private var prevPrevTs = Long.MIN_VALUE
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
        lastJumpMs = Long.MIN_VALUE
        lastTripMs = Long.MIN_VALUE
        prevProb = 0f
        prevPrevProb = 0f
        prevTs = Long.MIN_VALUE
        prevPrevTs = Long.MIN_VALUE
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
        if (prevTs != Long.MIN_VALUE && (ts <= prevTs ||
                (prevTs <= Long.MAX_VALUE - LIVE_MAX_CAPTURE_GAP_MS &&
                    ts > prevTs + LIVE_MAX_CAPTURE_GAP_MS))
        ) {
            // Capture sessions are independent; never carry a peak or refractory state across a gap.
            lastJumpMs = Long.MIN_VALUE
            lastTripMs = Long.MIN_VALUE
            prevProb = 0f
            prevPrevProb = 0f
            prevPrevTs = Long.MIN_VALUE
            prevTs = Long.MIN_VALUE
            prevHipLift = 0f
            prevPrevLiftMm = 0f
            prevLiftMm = 0f
            prevBlockedByTripOrWalk = false
            airborneStartMs = -1L
        }
        if (feature.isTripJerkFlag || temporal.pTrip >= TRIP_PROB_THRESHOLD) {
            val emitTrip = lastTripMs == Long.MIN_VALUE || (ts - lastTripMs) > TRIP_COOLDOWN_DEDUP_MS
            lastTripMs = ts
            prevPrevProb = 0f
            prevProb = 0f
            prevPrevTs = Long.MIN_VALUE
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

        val audioZ = if (feature.channels.size > 17 && feature.channels[17].isFinite()) feature.channels[17] else 0f
        val p = if (temporal.isDegradedFallback) {
            // Deterministic fallback combines hip lift + audio MAD
            (temporal.pJump * 0.7f + (if (audioZ > 1.5f) 0.3f else 0f)).coerceIn(0f, 1f)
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
        val inPostTripCooldown = prevTs != Long.MIN_VALUE &&
            lastTripMs != Long.MIN_VALUE &&
            (prevTs - lastTripMs) <= POST_TRIP_COOLDOWN_MS
        val blocked = prevBlockedByTripOrWalk ||
            feature.isWalkingStepFlag ||
            inPostTripCooldown
        val hasCalibratedLift = maxOf(prevPrevLiftMm, prevLiftMm, currLiftMm) >= MIN_CALIBRATED_LIFT_MM
        val rawRefractoryOk = prevTs != Long.MIN_VALUE &&
            (lastJumpMs == Long.MIN_VALUE || (prevTs - lastJumpMs) >= MIN_JUMP_REFRACTORY_MS)
        // 3-point local peak detector on causal probability stream + calibrated kinematic phase lock
        if (!blocked &&
            hasCalibratedLift &&
            prevProb >= PROB_THRESHOLD_LIVE &&
            prevProb >= prevPrevProb &&
            prevProb > p &&
            rawRefractoryOk
        ) {
            val stepMs = if (prevPrevTs != Long.MIN_VALUE && prevTs > prevPrevTs) {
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
            val safeRefinedMs = if (refinedMs.isFinite()) refinedMs else prevTs.toDouble()
            val roundedMs = safeRefinedMs.roundToLong()
            if (lastJumpMs == Long.MIN_VALUE || (roundedMs - lastJumpMs) >= MIN_JUMP_REFRACTORY_MS) {
                lastJumpMs = roundedMs
                val src = when {
                    audioZ > 1.4f && prevHipLift > 0.06f -> StepSource.FUSED
                    audioZ > 1.6f -> StepSource.AUDIO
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
        return decodeOfflineSequence(
            features = features,
            temporals = temporals,
            scoreThreshold = PROB_THRESHOLD_STUDIO,
            activeWeight = 0.65f,
            minRefractoryMs = MIN_JUMP_REFRACTORY_MS
        )
    }

    /**
     * [AI-19] Offline Zero-GC 2-State Viterbi HMM Session Gate + Cadence-Aware Semi-Markov DP Decoder.
     *
     * Used by both `StandardSkipDecoder.finalizeBatch()` and Video Studio's ONNX primary counter.
     * Pre-allocates all primitive DP/HMM scratch buffers once per batch (zero per-frame heap churn).
     */
    fun decodeOfflineSequence(
        features: List<FeatureFrame>,
        temporals: List<TemporalOutput>,
        scoreThreshold: Float = PROB_THRESHOLD_STUDIO,
        activeWeight: Float = 0.65f,
        minRefractoryMs: Long = MIN_JUMP_REFRACTORY_MS,
        minWristActivity: Float = 0.0f,
        minKinematicLift: Float = 0.012f,
        minHipLift: Float = 0.012f,
        minDistalConf: Float = 0.30f
    ): List<DecodedEvent> {
        val n = minOf(features.size, temporals.size)
        if (n < 3) return emptyList()
        val baseWeight = 1f - activeWeight

        // Pre-allocate all HMM & Semi-Markov DP scratch buffers once per batch
        val dpIdle = FloatArray(n)
        val dpActive = FloatArray(n)
        val backIdle = ByteArray(n)
        val backActive = ByteArray(n)
        val isActiveFrame = BooleanArray(n)

        val candFrameIdx = IntArray(n)
        val candTsMs = LongArray(n)
        val candSubMs = DoubleArray(n)
        val candScores = FloatArray(n)
        val candFlightMs = LongArray(n)
        val dpScore = FloatArray(n)
        val dpParent = IntArray(n)
        val cadenceScratch = LongArray(n)
        val selectedBuf = IntArray(n)

        val events = ArrayList<DecodedEvent>()
        val offlineSplitGapMs = SessionConsensusGate.DEFAULT_SESSION_SPLIT_GAP_MS

        if (JumpvexNativeBridge.isAvailable()) {
            val tsArr = LongArray(n)
            val pJumpArr = FloatArray(n)
            val pActiveArr = FloatArray(n)
            val pTripArr = FloatArray(n)
            val liftArr = FloatArray(n)
            val distArr = FloatArray(n)
            val flagsArr = ByteArray(n)
            val flightArr = LongArray(n)

            var segS = 0
            while (segS < n) {
                var segE = segS + 1
                while (segE < n) {
                    val prevT = features[segE - 1].timestampMs
                    val curT = features[segE].timestampMs
                    val gap = curT <= prevT ||
                        (prevT <= Long.MAX_VALUE - offlineSplitGapMs && curT > prevT + offlineSplitGapMs)
                    if (gap) break
                    segE++
                }
                var batchLastTripMs = Long.MIN_VALUE
                var airborneStartMs = if (features[segS].channels[0] > 0.08f) features[segS].timestampMs else -1L
                var lastFlightMs = 0L
                for (i in segS until segE) {
                    val f = features[i]
                    val t = temporals[i]
                    tsArr[i] = f.timestampMs
                    pJumpArr[i] = t.pJump
                    pActiveArr[i] = t.pActive
                    pTripArr[i] = t.pTrip
                    liftArr[i] = computeVerticalLiftMm(f)
                    distArr[i] = f.meanDistalConf
                    var fl = 0
                    if (f.isTripJerkFlag) fl = fl or JumpvexNativeBridge.OFFLINE_FLAG_TRIP_JERK.toInt()
                    if (f.isWalkingStepFlag) fl = fl or JumpvexNativeBridge.OFFLINE_FLAG_WALKING_STEP.toInt()
                    if (minWristActivity > 0f && f.channels.size > 11 && i in (segS + 1) until (segE - 1)) {
                        val wStart = maxOf(segS, i - 4)
                        val wEnd = minOf(segE, i + 5)
                        val wristSpanProm = SessionConsensusGate.prominence(features, wStart, wEnd, 10)
                        val wristCrossProm = SessionConsensusGate.prominence(features, wStart, wEnd, 11)
                        if (max(wristSpanProm, wristCrossProm) < minWristActivity.toDouble()) {
                            fl = fl or JumpvexNativeBridge.OFFLINE_FLAG_WRIST_BLOCKED.toInt()
                        }
                    }
                    flagsArr[i] = fl.toByte()

                    val isAirborneNow = f.channels[0] > 0.08f
                    if (isAirborneNow && airborneStartMs < 0L) {
                        airborneStartMs = f.timestampMs
                    } else if (!isAirborneNow && airborneStartMs >= 0L) {
                        lastFlightMs = (f.timestampMs - airborneStartMs).coerceIn(40L, 900L)
                        airborneStartMs = -1L
                    }
                    flightArr[i] = if (airborneStartMs >= 0L) {
                        (f.timestampMs - airborneStartMs).coerceIn(40L, 900L)
                    } else {
                        lastFlightMs
                    }

                    if (i in (segS + 1) until (segE - 1) && (f.isTripJerkFlag || t.pTrip >= TRIP_PROB_THRESHOLD)) {
                        val emitTrip = batchLastTripMs == Long.MIN_VALUE ||
                            (f.timestampMs - batchLastTripMs) > TRIP_COOLDOWN_DEDUP_MS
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
                    }
                }
                segS = segE
            }

            val nativeKept = JumpvexNativeBridge.decodeOfflineViterbiDp(
                timestampsMs = tsArr,
                pJump = pJumpArr,
                pActive = pActiveArr,
                pTrip = pTripArr,
                liftMm = liftArr,
                distalConf = distArr,
                flags = flagsArr,
                count = n,
                scoreThreshold = scoreThreshold,
                activeWeight = activeWeight,
                minRefractoryMs = minRefractoryMs,
                minKinematicLift = minKinematicLift,
                minHipLift = minHipLift,
                minDistalConf = minDistalConf,
                defaultLegHeightMm = DEFAULT_LEG_HEIGHT_MM,
                offlineSplitGapMs = offlineSplitGapMs,
                outFrameIdx = candFrameIdx,
                outTsMs = candTsMs,
                outSubMs = candSubMs,
                outScores = candScores
            )
            if (nativeKept >= 0) {
                for (k in 0 until nativeKept) {
                    val fIdx = candFrameIdx[k]
                    if (fIdx !in 0 until n) continue
                    val f = features[fIdx]
                    val fAudioZ = if (f.channels.size > 17 && f.channels[17].isFinite()) f.channels[17] else 0f
                    val fHipLift = if (f.channels.isNotEmpty() && f.channels[0].isFinite()) f.channels[0] else 0f
                    val src = when {
                        fAudioZ > 1.3f && fHipLift > 0.05f -> StepSource.FUSED
                        fAudioZ > 1.5f -> StepSource.AUDIO
                        else -> StepSource.VISION
                    }
                    events.add(
                        DecodedEvent(
                            timestampMs = candTsMs[k],
                            isRightFoot = true,
                            confidence = candScores[k],
                            source = src,
                            jumpAmplitude = max(0f, f.channels[0]),
                            flightMs = flightArr[fIdx],
                            subFrameTimestampMs = candSubMs[k]
                        )
                    )
                }
                var firstJumpMs = Long.MAX_VALUE
                var lastJumpMs = Long.MIN_VALUE
                for (ev in events) {
                    if (!ev.isTrip) {
                        if (ev.timestampMs < firstJumpMs) firstJumpMs = ev.timestampMs
                        if (ev.timestampMs > lastJumpMs) lastJumpMs = ev.timestampMs
                    }
                }
                if (firstJumpMs != Long.MAX_VALUE && lastJumpMs != Long.MIN_VALUE) {
                    events.removeAll { ev ->
                        ev.isTrip && (ev.timestampMs <= firstJumpMs || ev.timestampMs >= lastJumpMs)
                    }
                }
                if (events.size > 1) {
                    events.sortBy { it.timestampMs }
                }
                return events
            }
            events.clear()
        }

        var segStart = 0
        while (segStart < n) {
            var segEnd = segStart + 1
            while (segEnd < n) {
                val prevTsVal = features[segEnd - 1].timestampMs
                val curTsVal = features[segEnd].timestampMs
                val isGap = curTsVal <= prevTsVal ||
                    (prevTsVal <= Long.MAX_VALUE - offlineSplitGapMs &&
                        curTsVal > prevTsVal + offlineSplitGapMs)
                if (isGap) break
                segEnd++
            }

            if (segEnd - segStart >= 3) {
                runViterbiSessionGate(
                    features = features,
                    temporals = temporals,
                    start = segStart,
                    end = segEnd,
                    activeWeight = activeWeight,
                    dpIdle = dpIdle,
                    dpActive = dpActive,
                    backIdle = backIdle,
                    backActive = backActive,
                    outActive = isActiveFrame
                )

                var candCount = 0
                var batchLastTripMs = Long.MIN_VALUE
                var batchAirborneStartMs = if (features[segStart].channels[0] > 0.08f) {
                    features[segStart].timestampMs
                } else {
                    -1L
                }
                var batchLastFlightMs = 0L

                for (i in segStart + 1 until segEnd - 1) {
                    val f = features[i]
                    val t = temporals[i]
                    val isAirborneNow = f.channels[0] > 0.08f
                    if (isAirborneNow && batchAirborneStartMs < 0L) {
                        batchAirborneStartMs = f.timestampMs
                    } else if (!isAirborneNow && batchAirborneStartMs >= 0L) {
                        batchLastFlightMs = (f.timestampMs - batchAirborneStartMs).coerceIn(40L, 900L)
                        batchAirborneStartMs = -1L
                    }

                    if (f.isTripJerkFlag || t.pTrip >= TRIP_PROB_THRESHOLD) {
                        val emitTrip = batchLastTripMs == Long.MIN_VALUE ||
                            (f.timestampMs - batchLastTripMs) > TRIP_COOLDOWN_DEDUP_MS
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
                    if (f.isWalkingStepFlag ||
                        (batchLastTripMs != Long.MIN_VALUE && (f.timestampMs - batchLastTripMs) <= POST_TRIP_COOLDOWN_MS)
                    ) {
                        continue
                    }

                    if (f.meanDistalConf.isFinite() && f.meanDistalConf < minDistalConf) {
                        continue
                    }
                    val maxLiftReq = maxOf(minKinematicLift, minHipLift)
                    val effMinLiftMm = if (!maxLiftReq.isFinite() || maxLiftReq <= 0f) {
                        0f
                    } else {
                        (maxLiftReq * DEFAULT_LEG_HEIGHT_MM).coerceIn(5.0f, MIN_CALIBRATED_LIFT_MM)
                    }
                    if (effMinLiftMm > 0f) {
                        val liftPrev = computeVerticalLiftMm(features[i - 1])
                        val liftCur = computeVerticalLiftMm(f)
                        val liftNext = computeVerticalLiftMm(features[i + 1])
                        if (maxOf(liftPrev, liftCur, liftNext) < effMinLiftMm) {
                            continue
                        }
                    }
                    if (minWristActivity > 0f && f.channels.size > 11) {
                        val wStart = maxOf(segStart, i - 4)
                        val wEnd = minOf(segEnd, i + 5)
                        val wristSpanProm = SessionConsensusGate.prominence(features, wStart, wEnd, 10)
                        val wristCrossProm = SessionConsensusGate.prominence(features, wStart, wEnd, 11)
                        if (max(wristSpanProm, wristCrossProm) < minWristActivity.toDouble()) {
                            continue
                        }
                    }

                    val pPrev = temporals[i - 1].pJump * (baseWeight + activeWeight * temporals[i - 1].pActive)
                    val pCur = t.pJump * (baseWeight + activeWeight * t.pActive)
                    val pNext = temporals[i + 1].pJump * (baseWeight + activeWeight * temporals[i + 1].pActive)
                    if (!pPrev.isFinite() || !pCur.isFinite() || !pNext.isFinite()) continue

                    if (pCur >= scoreThreshold && pCur >= pPrev && pCur > pNext) {
                        val stepMs = ((features[i + 1].timestampMs - features[i - 1].timestampMs) * 0.5)
                            .coerceIn(5.0, 100.0)
                        val refinedMs = JumpvexNativeBridge.interpolatePeakMs(
                            yPrev = pPrev,
                            yCurr = pCur,
                            yNext = pNext,
                            frameTimestampMs = f.timestampMs.toDouble(),
                            frameStepMs = stepMs
                        )
                        val safeRefinedMs = if (refinedMs.isFinite()) refinedMs else f.timestampMs.toDouble()
                        val roundedMs = safeRefinedMs.roundToLong()
                        candFrameIdx[candCount] = i
                        candTsMs[candCount] = roundedMs
                        candSubMs[candCount] = safeRefinedMs
                        candScores[candCount] = pCur
                        candFlightMs[candCount] = if (batchAirborneStartMs >= 0L) {
                            (f.timestampMs - batchAirborneStartMs).coerceIn(40L, 900L)
                        } else {
                            batchLastFlightMs
                        }
                        candCount++
                    }
                }

                val sessionDurMs = (features[segEnd - 1].timestampMs - features[segStart].timestampMs)
                    .coerceAtLeast(0L)
                val keptCount = decodeCandidatesSemiMarkovDp(
                    candFrameIdx = candFrameIdx,
                    candTsMs = candTsMs,
                    candScores = candScores,
                    candCount = candCount,
                    minRefractoryMs = minRefractoryMs,
                    scoreThreshold = scoreThreshold,
                    sessionDurationMs = sessionDurMs,
                    isActiveFrame = isActiveFrame,
                    dpScore = dpScore,
                    dpParent = dpParent,
                    cadenceScratch = cadenceScratch,
                    outSelected = selectedBuf
                )

                for (k in 0 until keptCount) {
                    val cIdx = selectedBuf[k]
                    val fIdx = candFrameIdx[cIdx]
                    val f = features[fIdx]
                    val fAudioZ = if (f.channels.size > 17 && f.channels[17].isFinite()) f.channels[17] else 0f
                    val fHipLift = if (f.channels.isNotEmpty() && f.channels[0].isFinite()) f.channels[0] else 0f
                    val src = when {
                        fAudioZ > 1.3f && fHipLift > 0.05f -> StepSource.FUSED
                        fAudioZ > 1.5f -> StepSource.AUDIO
                        else -> StepSource.VISION
                    }
                    events.add(
                        DecodedEvent(
                            timestampMs = candTsMs[cIdx],
                            isRightFoot = true,
                            confidence = candScores[cIdx],
                            source = src,
                            jumpAmplitude = max(0f, f.channels[0]),
                            flightMs = candFlightMs[cIdx],
                            subFrameTimestampMs = candSubMs[cIdx]
                        )
                    )
                }
            }
            segStart = segEnd
        }

        // Drop pre-workout warm-up and post-workout wind-down trip jerks outside active jump span
        var firstJumpMs = Long.MAX_VALUE
        var lastJumpMs = Long.MIN_VALUE
        for (ev in events) {
            if (!ev.isTrip) {
                if (ev.timestampMs < firstJumpMs) firstJumpMs = ev.timestampMs
                if (ev.timestampMs > lastJumpMs) lastJumpMs = ev.timestampMs
            }
        }
        if (firstJumpMs != Long.MAX_VALUE && lastJumpMs != Long.MIN_VALUE) {
            events.removeAll { ev ->
                ev.isTrip && (ev.timestampMs <= firstJumpMs || ev.timestampMs >= lastJumpMs)
            }
        }
        // Preserve chronological order when trip events and decoded jump events coexist
        if (events.size > 1) {
            events.sortBy { it.timestampMs }
        }
        return events
    }

    /** Offline lookahead is required to remove complete inactive runs and bound bounce windows.
     * This gates already-computed model outputs; it does not rerun/reset neural inference.
     * Scratch storage is allocated once per batch, never in the frame/gate loops.
     */
    private fun finalizeConsensusBatch(
        features: List<FeatureFrame>,
        temporals: List<TemporalOutput>,
        n: Int
    ): List<DecodedEvent> {
        val gate = SessionConsensusGate(n)
        gate.splitSessions(features, frameCount = n, maxGapMs = SessionConsensusGate.DEFAULT_SESSION_SPLIT_GAP_MS)

        // Pre-allocate HMM & Semi-Markov DP scratch arrays once per batch
        val dpIdle = FloatArray(n)
        val dpActive = FloatArray(n)
        val backIdle = ByteArray(n)
        val backActive = ByteArray(n)
        val isActiveFrame = BooleanArray(n)

        val candFrameIdx = IntArray(n)
        val candTsMs = LongArray(n)
        val candSubMs = DoubleArray(n)
        val candScores = FloatArray(n)
        val candFlightMs = LongArray(n)
        val candAudioSup = BooleanArray(n)
        val dpScore = FloatArray(n)
        val dpParent = IntArray(n)
        val cadenceScratch = LongArray(n)
        val selectedBuf = IntArray(n)

        val events = ArrayList<DecodedEvent>()
        var session = 0
        while (session < gate.sessionCount) {
            val start = gate.sessionStart(session)
            val end = gate.sessionEnd(session)
            if (end - start >= 3) {
                runViterbiSessionGate(
                    features = features,
                    temporals = temporals,
                    start = start,
                    end = end,
                    activeWeight = 0.65f,
                    dpIdle = dpIdle,
                    dpActive = dpActive,
                    backIdle = backIdle,
                    backActive = backActive,
                    outActive = isActiveFrame
                )

                var candCount = 0
                var airborneStartMs = if (start < end && features[start].channels[0] > 0.08f) {
                    features[start].timestampMs
                } else {
                    -1L
                }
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
                    if (!pPrevious.isFinite() || !score.isFinite() || !pNext.isFinite()) {
                        i++
                        continue
                    }
                    val ts = curTs
                    if (!features[i].isWalkingStepFlag && !features[i].isTripJerkFlag &&
                        current.pTrip < TRIP_PROB_THRESHOLD &&
                        score >= pPrevious && score > pNext &&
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
                        var audioSupported = false
                        var j = maxOf(start, i - 7)
                        val windowEnd = minOf(end, i + 8)
                        while (j < windowEnd) {
                            val channels = features[j].channels
                            if (channels.size > 17 && channels[16].isFinite() && channels[17].isFinite() &&
                                channels[16] >= 0.60f && channels[17] >= 1.50f
                            ) {
                                audioSupported = true
                            }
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
                        val evFlightMs = if (airborneStartMs >= 0L) {
                            (ts - airborneStartMs).coerceIn(40L, 900L)
                        } else {
                            lastFlightMs
                        }
                        candFrameIdx[candCount] = i
                        candTsMs[candCount] = ts
                        candSubMs[candCount] = refinedMs
                        candScores[candCount] = score
                        candFlightMs[candCount] = evFlightMs
                        candAudioSup[candCount] = audioSupported
                        candCount++
                    }
                    i++
                }

                val sessionDurMs = (features[end - 1].timestampMs - features[start].timestampMs)
                    .coerceAtLeast(0L)
                val keptCount = decodeCandidatesSemiMarkovDp(
                    candFrameIdx = candFrameIdx,
                    candTsMs = candTsMs,
                    candScores = candScores,
                    candCount = candCount,
                    minRefractoryMs = MIN_JUMP_REFRACTORY_MS,
                    scoreThreshold = consensusMinModelScore.toFloat(),
                    sessionDurationMs = sessionDurMs,
                    isActiveFrame = isActiveFrame,
                    dpScore = dpScore,
                    dpParent = dpParent,
                    cadenceScratch = cadenceScratch,
                    outSelected = selectedBuf
                )

                // Preserve frame-index order even when capture timestamps reset between sessions.
                for (k in 0 until keptCount) {
                    val cIdx = selectedBuf[k]
                    val fIdx = candFrameIdx[cIdx]
                    events.add(
                        DecodedEvent(
                            timestampMs = candTsMs[cIdx],
                            isRightFoot = true,
                            confidence = candScores[cIdx],
                            source = if (candAudioSup[cIdx]) StepSource.FUSED else StepSource.VISION,
                            jumpAmplitude = abs(features[fIdx].channels[0]),
                            flightMs = candFlightMs[cIdx],
                            subFrameTimestampMs = candSubMs[cIdx]
                        )
                    )
                }
            }
            session++
        }
        return events
    }
}
