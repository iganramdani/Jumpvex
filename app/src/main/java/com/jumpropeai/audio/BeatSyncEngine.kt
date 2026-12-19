package com.jumpropeai.audio

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.min
import kotlin.math.roundToInt

data class BeatSyncSnapshot(
    val detectedBpm: Int = 0,
    val beatConfidence: Float = 0f,
    val beatSyncScore: Int = 0,
    val syncedMovesCount: Int = 0,
    val activeSubdivision: Float = 1.0f
)

/**
 * Zero-GC Real-Time Music BPM & Subdivision Beat-Sync Engine (v20 [AI-20]) powered by 100 Hz STFT Flux.
 *
 * Capabilities:
 * - Unbiased lag normalization `(n / (n - lag))` eliminates systematic octave errors on 80-115 BPM tracks.
 * - Prioritizes the 60-250 Hz `BASS` kick-drum band when present so rope-slap transients in high
 *   bands do not self-lock as fake music beats.
 * - Rhythmic subdivision scoring across `{0.5x, 1.0x, 2.0x}` (half-time, 1:1 beat, double-time)
 *   so Double-Unders and slow-bounce freestyle lock cleanly without false off-beat penalties.
 */
class BeatSyncEngine {

    companion object {
        private const val MIN_LAG = 34 // ~176 BPM at 100 Hz (340ms)
        private const val MAX_LAG = 75 // 80 BPM at 100 Hz (750ms)
        private const val WINDOW_SAMPLES = 360 // 3.6 seconds at 100 Hz

        val SUPPORTED_SUBDIVISIONS: FloatArray = floatArrayOf(0.5f, 1.0f, 2.0f)
    }

    private val centeredFlux = FloatArray(WINDOW_SAMPLES)
    private var smoothedBpm = 0f
    private var lastBeatAnchorMs = 0L
    private var beatPeriodMs = 0f
    private var confidence = 0f

    private var syncAccum = 0f
    private var syncCount = 0
    private var lastUpdateMs = -10_000L

    // Zero-GC subdivision lock state
    private var lastMoveTsMs = -1L
    private var emaMoveIntervalMs = 0f
    private var moveIntervalCount = 0
    private var lockedSubdivision = 1.0f
    private var lastSubdivisionScore = 0f

    @Synchronized
    fun reset() {
        smoothedBpm = 0f
        lastBeatAnchorMs = 0L
        beatPeriodMs = 0f
        confidence = 0f
        syncAccum = 0f
        syncCount = 0
        lastUpdateMs = -10_000L
        lastMoveTsMs = -1L
        emaMoveIntervalMs = 0f
        moveIntervalCount = 0
        lockedSubdivision = 1.0f
        lastSubdivisionScore = 0f
    }

    @Synchronized
    fun snapshot(): BeatSyncSnapshot = BeatSyncSnapshot(
        detectedBpm = smoothedBpm.roundToInt(),
        beatConfidence = confidence,
        beatSyncScore = if (syncCount > 0) (syncAccum / syncCount).roundToInt().coerceIn(0, 100) else 0,
        syncedMovesCount = syncCount,
        activeSubdivision = lockedSubdivision
    )

    @Synchronized
    fun getLastSubdivisionScore(): Float = lastSubdivisionScore

    /**
     * Updates BPM estimate from the latest 100 Hz STFT flux history (throttled to ~2 Hz for efficiency).
     */
    @Synchronized
    fun updateFromAudio(audioHistory: List<FluxSample>, nowMs: Long): BeatSyncSnapshot {
        val elapsedSinceUpdate = nowMs - lastUpdateMs
        if (audioHistory.size < 180 || (elapsedSinceUpdate in 0L until 500L)) {
            return snapshot()
        }
        lastUpdateMs = nowMs

        val n = min(WINDOW_SAMPLES, audioHistory.size)
        val startOffset = audioHistory.size - n
        var bassSum = 0f
        for (i in 0 until n) {
            val b = audioHistory[startOffset + i].bass
            if (b.isFinite()) bassSum += b
        }
        val hasBassContent = (bassSum / n) > 1e-4f

        var sum = 0f
        for (i in 0 until n) {
            val s = audioHistory[startOffset + i]
            val bass = if (s.bass.isFinite()) s.bass else 0f
            val mid = if (s.mid.isFinite()) s.mid else 0f
            val wide = if (s.wideHigh.isFinite()) s.wideHigh else 0f
            val v = if (hasBassContent) {
                bass * 0.58f + mid * 0.32f + wide * 0.10f
            } else {
                mid * 0.70f + wide * 0.30f
            }
            centeredFlux[i] = v
            sum += v
        }
        val mean = sum / n
        var varianceSum = 0f
        for (i in 0 until n) {
            val d = centeredFlux[i] - mean
            centeredFlux[i] = d
            varianceSum += d * d
        }
        val variance = varianceSum / n
        if (!variance.isFinite() || variance < 1e-6f) {
            confidence *= 0.8f
            return snapshot()
        }

        var bestLag = -1
        var bestCorr = 0f
        for (lag in MIN_LAG..MAX_LAG) {
            var corr = 0f
            val limit = n - lag
            var i = 0
            while (i < limit) {
                corr += centeredFlux[i] * centeredFlux[i + lag]
                i++
            }
            // Unbiased autocorrelation normalized by overlap count `limit`
            val unbiasedNorm = (corr / limit.toFloat()) / variance
            if (unbiasedNorm.isFinite() && unbiasedNorm > bestCorr) {
                bestCorr = unbiasedNorm
                bestLag = lag
            }
        }

        if (bestLag > 0 && bestCorr >= 0.14f) {
            val periodMs = bestLag * 10f
            val rawBpm = 60_000f / periodMs
            smoothedBpm = if (smoothedBpm <= 1f) rawBpm else smoothedBpm * 0.72f + rawBpm * 0.28f
            beatPeriodMs = 60_000f / smoothedBpm
            confidence = (bestCorr * 2.0f).coerceIn(0f, 1f)

            // Anchor beat phase to strongest low/mid onset in the last 1.2s
            val anchorSearchStart = (audioHistory.size - 120).coerceAtLeast(0)
            var peakVal = -1f
            var peakTs = lastBeatAnchorMs
            for (i in anchorSearchStart until audioHistory.size) {
                val s = audioHistory[i]
                val bass = if (s.bass.isFinite()) s.bass else 0f
                val mid = if (s.mid.isFinite()) s.mid else 0f
                val v = if (hasBassContent) bass * 0.65f + mid * 0.35f else mid
                if (v > peakVal) {
                    peakVal = v
                    peakTs = s.timestampMs
                }
            }
            if (peakTs > 0L) lastBeatAnchorMs = peakTs
        } else {
            confidence *= 0.85f
        }

        return snapshot()
    }

    /**
     * Scores how closely a detected jump peak or Shuffle Dance step landed on the musical beat grid,
     * evaluating `{0.5x, 1.0x, 2.0x}` rhythmic subdivisions and locking to the athlete's active cadence.
     */
    @Synchronized
    fun recordMoveOnBeat(moveTimestampMs: Long) {
        if (!beatPeriodMs.isFinite() || beatPeriodMs < 300f || confidence < 0.25f || lastBeatAnchorMs <= 0L) return

        // Update inter-move interval EMA for cadence-consistent subdivision locking
        if (lastMoveTsMs >= 0L && moveTimestampMs > lastMoveTsMs) {
            val dtMove = (moveTimestampMs - lastMoveTsMs).toFloat()
            if (dtMove in 120f..2400f) {
                emaMoveIntervalMs = if (moveIntervalCount == 0) {
                    dtMove
                } else {
                    // Responsive EMA so transitions between 1x single-under and 0.5x double-under adapt quickly
                    emaMoveIntervalMs * 0.45f + dtMove * 0.55f
                }
                moveIntervalCount++
            }
        }
        lastMoveTsMs = moveTimestampMs

        val delta = abs(moveTimestampMs - lastBeatAnchorMs).toFloat()

        val selectedSub: Float
        val selectedScore: Float
        if (moveIntervalCount >= 1 && emaMoveIntervalMs > 100f) {
            // Lock to the subdivision in {0.5x, 1.0x, 2.0x} closest in log-ratio to observed cadence
            val observedRatio = (beatPeriodMs / emaMoveIntervalMs).coerceIn(0.25f, 4.0f)
            var bestSub = 1.0f
            var bestLogDist = Float.POSITIVE_INFINITY
            for (i in SUPPORTED_SUBDIVISIONS.indices) {
                val sub = SUPPORTED_SUBDIVISIONS[i]
                val logDist = abs(ln((observedRatio / sub).toDouble())).toFloat()
                if (logDist < bestLogDist) {
                    bestLogDist = logDist
                    bestSub = sub
                }
            }
            selectedSub = bestSub
            selectedScore = scorePhaseForSubdivision(delta, beatPeriodMs, bestSub)
        } else {
            // First move before inter-move cadence exists: evaluate all {0.5x, 1.0x, 2.0x}
            // with slight tie-break priority toward 1.0x
            var bestSub = 1.0f
            var bestWeighted = -1f
            var bestRaw = 0f
            for (i in SUPPORTED_SUBDIVISIONS.indices) {
                val sub = SUPPORTED_SUBDIVISIONS[i]
                val raw = scorePhaseForSubdivision(delta, beatPeriodMs, sub)
                val tieBonus = if (sub == 1.0f) 0.5f else 0f
                if (raw + tieBonus > bestWeighted) {
                    bestWeighted = raw + tieBonus
                    bestRaw = raw
                    bestSub = sub
                }
            }
            selectedSub = bestSub
            selectedScore = bestRaw
        }

        lockedSubdivision = selectedSub
        lastSubdivisionScore = selectedScore
        syncAccum += selectedScore
        syncCount++
    }

    /**
     * Evaluates phase alignment score in `[0, 100]` for a specific rhythmic subdivision
     * (`0.5f` = half-time, `1.0f` = 1:1 beat, `2.0f` = double-time).
     */
    fun scorePhaseForSubdivision(deltaMs: Float, periodMs: Float, subdivision: Float): Float {
        if (!deltaMs.isFinite() || !periodMs.isFinite() || !subdivision.isFinite() ||
            periodMs <= 1f || subdivision <= 0.05f
        ) return 0f
        val subPeriodMs = periodMs / subdivision
        val phaseMod = deltaMs % subPeriodMs
        val distToNearest = min(phaseMod, subPeriodMs - phaseMod)
        val halfSubPeriod = (subPeriodMs * 0.5f).coerceAtLeast(1e-3f)
        return ((1f - (distToNearest / halfSubPeriod)) * 100f).coerceIn(0f, 100f)
    }
}
