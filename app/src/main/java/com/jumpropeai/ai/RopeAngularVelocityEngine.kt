package com.jumpropeai.ai

import com.jumpropeai.audio.FluxSample
import com.jumpropeai.ui.shared.RopePhaseKalmanSolver
import com.jumpropeai.video.VideoTelemetryEvent
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class TelemetryChartPoint(
    val timeMs: Long,
    val stepSps: Float,
    val ropeRps: Float,
    val legOscillator: Float,
    val whipEnergy: Float,
    val isTripZone: Boolean,
    val neuralVarProb: Float = 0f,
    val cleanWhipEnergy: Float = 0f,
    val visualRopePass: Boolean = false
)

data class SplitIntervalBar(
    val label: String,
    val startSec: Int,
    val endSec: Int,
    val rightFootSteps: Int,
    val totalSteps: Int,
    val ropeTurns: Int,
    val avgSps: Float
)

data class RichTelemetrySeries(
    val points: List<TelemetryChartPoint> = emptyList(),
    val splits5s: List<SplitIntervalBar> = emptyList(),
    val fatigueDropPct: Float = 0f,
    val peakStepSps: Float = 0f,
    val peakRopeRps: Float = 0f,
    val totalRopeTurns: Int = 0,
    val verifiedVisualRopePasses: Int = 0,
    val meanNeuralConfidencePct: Int = 0,
    val meanRopeToLandingMs: Float = Float.NaN,
    val medianRopeToLandingMs: Float = Float.NaN,
    val ropeToLandingSamplesMs: FloatArray = FloatArray(0)
)

/**
 * Jumpvex AI Engine v20 ([AI-20]) - Step-Speed, Rope-Rotation Velocity,
 * 2-State Wrapped-Phase EKF Fusion, Neural VAR Probability & Visual Rope Telemetry.
 */
object RopeAngularVelocityEngine {

    fun buildTelemetrySeries(
        durationMs: Long,
        poseFrames: List<PoseFrame>,
        audioFlux: List<FluxSample>,
        telemetryEvents: List<VideoTelemetryEvent>,
        neuralPredictions: Array<NeuralFramePrediction>? = null,
        visualPassTimestampsMs: LongArray? = null
    ): RichTelemetrySeries {
        if (durationMs <= 500L) return RichTelemetrySeries()

        val stepSampleMs = 200L
        val stepDtSec = stepSampleMs / 1000f
        val totalBuckets = ((durationMs / stepSampleMs).toInt() + 1).coerceIn(2, 2400)

        // Normalize acoustic whip envelope (2.5-6.5 kHz wideHigh)
        var rawMaxWhip = 0f
        for (s in audioFlux) {
            val w = s.wideHigh
            if (w.isFinite() && w > rawMaxWhip) rawMaxWhip = w
        }
        val maxWhip = (if (rawMaxWhip > 0f) rawMaxWhip else 1f).coerceAtLeast(0.05f)

        val points = ArrayList<TelemetryChartPoint>(totalBuckets)
        var peakStepSps = 0f
        var peakRopeRps = 0f
        var totalRopeTurns = 0
        var neuralPeakSum = 0f
        var neuralPeakCnt = 0

        for (ev in telemetryEvents) {
            val mult = when (ev.move) {
                KineticMove.TRIPLE_UNDER -> 3
                KineticMove.DOUBLE_UNDER, KineticMove.DOUBLE_UNDER_CROSS -> 2
                else -> 1
            }
            totalRopeTurns += mult
        }

        // 2-state wrapped-phase EKF fused across SPM, wrist orbit, optical rope, and audio whip
        val ekf = RopePhaseKalmanSolver()
        val r2lSamplesBuf = FloatArray(telemetryEvents.size)
        var r2lSampleCount = 0
        var r2lEventIdx = 0

        var poseIdx = 0
        var fluxIdx = 0
        var vPassIdx = 0
        var evWinStart = 0

        for (b in 0 until totalBuckets) {
            val tCenter = b * stepSampleMs
            val winLo = tCenter - 650L
            val winHi = tCenter + 650L
            val winSec = 1.30f

            // Sliding two-pointer O(B + N) count of steps & rope turns inside 1.3s rate window
            var stepsInWin = 0f
            var turnsInWin = 0f
            while (evWinStart < telemetryEvents.size && telemetryEvents[evWinStart].timestampMs < winLo) {
                evWinStart++
            }
            var k = evWinStart
            while (k < telemetryEvents.size && telemetryEvents[k].timestampMs <= winHi) {
                stepsInWin += 1f
                val mult = when (telemetryEvents[k].move) {
                    KineticMove.TRIPLE_UNDER -> 3f
                    KineticMove.DOUBLE_UNDER, KineticMove.DOUBLE_UNDER_CROSS -> 2f
                    else -> 1f
                }
                turnsInWin += mult
                k++
            }

            // Sample local acoustic whip burst energy
            while (fluxIdx < audioFlux.size && audioFlux[fluxIdx].timestampMs < tCenter - 100L) {
                fluxIdx++
            }
            var whipPeak = 0f
            var fk = fluxIdx
            while (fk < audioFlux.size && audioFlux[fk].timestampMs <= tCenter + 100L) {
                val rawW = audioFlux[fk].wideHigh
                if (rawW.isFinite()) {
                    val normW = (rawW / maxWhip).coerceIn(0f, 1f)
                    if (normW.isFinite() && normW > whipPeak) whipPeak = normW
                }
                fk++
            }

            // Sample leg phase wave & bidirectional Neural VAR probability around tCenter
            while (poseIdx + 1 < poseFrames.size && poseFrames[poseIdx + 1].timestampMs <= tCenter - 100L) {
                poseIdx++
            }
            val activePose = if (poseFrames.isNotEmpty()) poseFrames[poseIdx.coerceAtMost(poseFrames.size - 1)] else null
            val legWave = if (activePose != null) computeLegPhaseAt(activePose) else 0f

            var localNeuralProb = 0f
            var localActiveProb = 0f
            var localCleanWhip = whipPeak
            if (neuralPredictions != null && neuralPredictions.size == poseFrames.size && poseFrames.isNotEmpty()) {
                var pk = poseIdx
                while (pk < poseFrames.size && poseFrames[pk].timestampMs <= tCenter + 110L) {
                    if (poseFrames[pk].timestampMs >= tCenter - 110L) {
                        val np = neuralPredictions[pk]
                        if (np.combinedVarProb.isFinite() && np.combinedVarProb > localNeuralProb) {
                            localNeuralProb = np.combinedVarProb
                        }
                        val actP = max(
                            if (np.activeSkippingProb.isFinite()) np.activeSkippingProb else 0f,
                            if (np.combinedVarProb.isFinite()) np.combinedVarProb else 0f
                        )
                        if (actP > localActiveProb) {
                            localActiveProb = actP
                        }
                        if (np.cleanWhipEnergy.isFinite()) {
                            val cw = (np.cleanWhipEnergy * 0.65f).coerceIn(0f, 1f)
                            if (cw > localCleanWhip) localCleanWhip = cw
                        }
                    }
                    pk++
                }
            } else if (stepsInWin > 0.5f) {
                localNeuralProb = (0.72f + 0.24f * whipPeak).coerceIn(0f, 0.99f)
                localActiveProb = localNeuralProb
            }
            if (localNeuralProb >= 0.45f) {
                neuralPeakSum += localNeuralProb
                neuralPeakCnt++
            }

            var hasVisPass = false
            if (visualPassTimestampsMs != null && visualPassTimestampsMs.isNotEmpty()) {
                while (vPassIdx < visualPassTimestampsMs.size && visualPassTimestampsMs[vPassIdx] < tCenter - 100L) {
                    vPassIdx++
                }
                if (vPassIdx < visualPassTimestampsMs.size && visualPassTimestampsMs[vPassIdx] <= tCenter + 100L) {
                    hasVisPass = true
                }
            }

            val stepSps = (stepsInWin / winSec).coerceAtLeast(0f)
            val rawRopeRps = (turnsInWin / winSec).coerceAtLeast(0f)
            // Only dampen ropeRps when audio/vision are silent AND neural VAR is NOT confirming active skipping
            val ropeRps = if (audioFlux.size >= 40 && rawRopeRps > 0.5f && whipPeak < 0.06f && !hasVisPass && localActiveProb < 0.45f) {
                rawRopeRps * 0.45f
            } else {
                rawRopeRps
            }

            // Advance 2-state wrapped-phase EKF and fuse multi-modal observations
            ekf.predict(stepDtSec)
            if (ropeRps > 0.25f) {
                ekf.updateFromSpm(ropeRps * 60f, gain = 0.30f)
            }
            if (activePose != null) {
                val wristPhase = computeWristOrbitPhaseAt(activePose)
                if (wristPhase.isFinite()) {
                    ekf.updateFromWristOrbit(wristPhase, confidence = 0.65f)
                }
            }
            if (hasVisPass) {
                ekf.updateFromOpticalRope(confidence = 0.92f)
            }
            if (whipPeak >= 0.45f) {
                ekf.updateFromAudioWhip(confidence = whipPeak.coerceIn(0.45f, 1.0f))
            }

            // Sample EKF Rope-to-Landing latency at each jump event inside this bucket
            val bucketLo = tCenter - (stepSampleMs / 2L)
            val bucketHi = tCenter + (stepSampleMs / 2L)
            while (r2lEventIdx < telemetryEvents.size && telemetryEvents[r2lEventIdx].timestampMs < bucketLo) {
                r2lEventIdx++
            }
            while (r2lEventIdx < telemetryEvents.size && telemetryEvents[r2lEventIdx].timestampMs <= bucketHi) {
                val r2l = ekf.recordLandingObservation()
                if (r2l.isFinite() && r2lSampleCount < r2lSamplesBuf.size) {
                    r2lSamplesBuf[r2lSampleCount++] = r2l
                }
                r2lEventIdx++
            }

            if (stepSps > peakStepSps) peakStepSps = stepSps
            if (ropeRps > peakRopeRps) peakRopeRps = ropeRps

            val isTrip = stepSps >= 1.5f && ropeRps < stepSps * 0.50f && localActiveProb < 0.40f
            points.add(
                TelemetryChartPoint(
                    timeMs = tCenter,
                    stepSps = stepSps,
                    ropeRps = ropeRps,
                    legOscillator = legWave,
                    whipEnergy = whipPeak,
                    isTripZone = isTrip,
                    neuralVarProb = localNeuralProb,
                    cleanWhipEnergy = localCleanWhip,
                    visualRopePass = hasVisPass
                )
            )
        }

        // Build 5-second split bars starting from the first jump event
        val baseOffsetMs = telemetryEvents.firstOrNull()?.timestampMs?.let { max(0L, it - 200L) } ?: 0L
        val effectiveSpanMs = (durationMs - baseOffsetMs).coerceAtLeast(5_000L)
        val numSplits = ((effectiveSpanMs + 4_999L) / 5_000L).toInt().coerceIn(1, 36)
        val splits = ArrayList<SplitIntervalBar>(numSplits)
        var splitEvIdx = 0

        for (s in 0 until numSplits) {
            val sLo = baseOffsetMs + s * 5_000L
            val sHi = min(baseOffsetMs + effectiveSpanMs, sLo + 5_000L)
            val spanSec = max(1f, (sHi - sLo) / 1000f)
            var totSteps = 0
            var rTurns = 0
            while (splitEvIdx < telemetryEvents.size && telemetryEvents[splitEvIdx].timestampMs < sLo) {
                splitEvIdx++
            }
            while (splitEvIdx < telemetryEvents.size && telemetryEvents[splitEvIdx].timestampMs < sHi) {
                val ev = telemetryEvents[splitEvIdx]
                totSteps++
                rTurns += when (ev.move) {
                    KineticMove.TRIPLE_UNDER -> 3
                    KineticMove.DOUBLE_UNDER, KineticMove.DOUBLE_UNDER_CROSS -> 2
                    else -> 1
                }
                splitEvIdx++
            }
            val rFoot = (totSteps + 1) / 2
            val startSecLabel = s * 5
            val endSecLabel = startSecLabel + 5
            splits.add(
                SplitIntervalBar(
                    label = "${startSecLabel}-${endSecLabel}s",
                    startSec = startSecLabel,
                    endSec = endSecLabel,
                    rightFootSteps = rFoot,
                    totalSteps = totSteps,
                    ropeTurns = rTurns,
                    avgSps = totSteps / spanSec
                )
            )
        }

        val lastJumpMs = telemetryEvents.lastOrNull()?.timestampMs ?: 0L
        val activeSplits = splits.filter { it.totalSteps >= 3 }
        val fullActiveSplits = activeSplits.filter { sp ->
            val splitEndMs = baseOffsetMs + sp.endSec.toLong() * 1000L
            lastJumpMs >= splitEndMs - 1_500L
        }
        val fatiguePool = if (fullActiveSplits.size >= 2) fullActiveSplits else activeSplits
        val fatigueDrop = if (fatiguePool.size >= 2) {
            val firstSps = fatiguePool.first().avgSps.coerceAtLeast(0.1f)
            val lastSps = fatiguePool.last().avgSps
            (((firstSps - lastSps) / firstSps) * 100f).coerceIn(-50f, 80f)
        } else {
            0f
        }

        val meanConfPct = if (neuralPeakCnt > 0) {
            ((neuralPeakSum / neuralPeakCnt) * 100f).roundToInt().coerceIn(0, 100)
        } else 0

        val finalR2lSamples = if (r2lSampleCount > 0) r2lSamplesBuf.copyOf(r2lSampleCount) else FloatArray(0)
        val meanR2l = ekf.meanRopeToLandingMs
        val medianR2l = if (finalR2lSamples.isNotEmpty()) {
            val sorted = finalR2lSamples.copyOf()
            sorted.sort()
            val mid = sorted.size / 2
            if (sorted.size % 2 == 1) sorted[mid] else 0.5f * (sorted[mid - 1] + sorted[mid])
        } else {
            Float.NaN
        }

        return RichTelemetrySeries(
            points = points,
            splits5s = splits,
            fatigueDropPct = fatigueDrop,
            peakStepSps = peakStepSps,
            peakRopeRps = peakRopeRps,
            totalRopeTurns = totalRopeTurns,
            verifiedVisualRopePasses = visualPassTimestampsMs?.size ?: 0,
            meanNeuralConfidencePct = meanConfPct,
            meanRopeToLandingMs = meanR2l,
            medianRopeToLandingMs = medianR2l,
            ropeToLandingSamplesMs = finalR2lSamples
        )
    }

    private fun computeWristOrbitPhaseAt(fr: PoseFrame): Float {
        val lm = fr.landmarks
        val lElbow = lm[BodyLandmark.LEFT_ELBOW]
        val lWrist = lm[BodyLandmark.LEFT_WRIST]
        val rElbow = lm[BodyLandmark.RIGHT_ELBOW]
        val rWrist = lm[BodyLandmark.RIGHT_WRIST]

        val hasLeft = lElbow != null && lWrist != null &&
            lElbow.confidence.isFinite() && lElbow.confidence >= 0.35f &&
            lWrist.confidence.isFinite() && lWrist.confidence >= 0.35f &&
            lElbow.x.isFinite() && lElbow.y.isFinite() &&
            lWrist.x.isFinite() && lWrist.y.isFinite()
        val hasRight = rElbow != null && rWrist != null &&
            rElbow.confidence.isFinite() && rElbow.confidence >= 0.35f &&
            rWrist.confidence.isFinite() && rWrist.confidence >= 0.35f &&
            rElbow.x.isFinite() && rElbow.y.isFinite() &&
            rWrist.x.isFinite() && rWrist.y.isFinite()

        val dx: Float
        val dy: Float
        when {
            hasLeft && hasRight -> {
                dx = 0.5f * ((lWrist!!.x - lElbow!!.x) + (rWrist!!.x - rElbow!!.x))
                dy = 0.5f * ((lWrist.y - lElbow.y) + (rWrist.y - rElbow.y))
            }
            hasLeft -> {
                dx = lWrist!!.x - lElbow!!.x
                dy = lWrist.y - lElbow.y
            }
            hasRight -> {
                dx = rWrist!!.x - rElbow!!.x
                dy = rWrist.y - rElbow.y
            }
            else -> return Float.NaN
        }
        if (dx * dx + dy * dy < 1e-4f) return Float.NaN
        val raw = atan2(dy.toDouble(), dx.toDouble()).toFloat()
        return if (raw.isFinite()) RopePhaseKalmanSolver.wrapToTwoPi(raw) else Float.NaN
    }

    private fun computeLegPhaseAt(fr: PoseFrame): Float {
        val lm = fr.landmarks
        val lHip = lm[BodyLandmark.LEFT_HIP]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
        } ?: return 0f
        val rHip = lm[BodyLandmark.RIGHT_HIP]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
        } ?: return 0f
        val lKnee = lm[BodyLandmark.LEFT_KNEE]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
        }
        val rKnee = lm[BodyLandmark.RIGHT_KNEE]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
        }
        val lAnk = lm[BodyLandmark.LEFT_ANKLE]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
        }
        val rAnk = lm[BodyLandmark.RIGHT_ANKLE]?.takeIf {
            it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
        }
        val scale = max(fr.imageHeight * 0.22f, 1f)
        val kd = if (lKnee != null && rKnee != null) {
            (lKnee.y - rKnee.y) / scale
        } else 0f
        val ad = if (lAnk != null && rAnk != null) {
            (lAnk.y - rAnk.y) / scale
        } else 0f
        val hd = ((lHip.y - rHip.y) / scale) * 0.2f
        val raw = (kd * 0.6f + ad * 0.4f + hd) * 3.2f
        return if (raw.isFinite()) raw.coerceIn(-1f, 1f) else 0f
    }
}
