package com.jumpropeai.sensors

import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class RppgSignalStability {
    NO_SIGNAL,
    ADJUST_PRESSURE,
    OPTIMAL
}

data class HeartRateScanSnapshot(
    val currentBpm: Int = 0,
    val peakBpm: Int = 0,
    val hrr60DropBpm: Int = 0,
    val readinessScore: Int = 0,
    val signalQualityPct: Int = 0,
    val elapsedSec: Int = 0,
    val isFingerDetected: Boolean = false,
    val latestWaveSample: Float = 0f,
    val signalStability: RppgSignalStability = RppgSignalStability.NO_SIGNAL,
    val isTorchAutoOff: Boolean = false,
    val torchRemainingSec: Int = OpticalHeartRateScanner.TORCH_AUTO_OFF_SEC,
    val statusMessage: String = "Place fingertip gently over rear camera lens",
    val autocorrelationSqi: Float = 0f,
    val rmssdMs: Float = 0f,
    val isHrr60Active: Boolean = false,
    val hrr60ElapsedSec: Int = 0
)

/**
 * Jumpvex [SIG-12] - Zero-Watch Contact Optical Photoplethysmography (rPPG) Heart Rate,
 * Sub-Frame Parabolic IBI/RMSSD, Autocorrelation SQI & Pulsed HRR-60 Engine.
 *
 * Extracts capillary blood-volume pulse from rear-camera + LED flash red/green channel ratio
 * using a Zero-GC band-pass filter (0.75 Hz - 3.67 Hz, 45 - 220 BPM), sub-frame parabolic
 * peak interpolation to eliminate +-16.7 ms 30 FPS quantization jitter, normalized
 * autocorrelation SQI (40 - 200 BPM lag sweep) to reject noisy/loose-finger frames,
 * and a Pulsed 60-second Heart Rate Recovery (HRR-60) tracker.
 */
class OpticalHeartRateScanner {

    companion object {
        const val TORCH_AUTO_OFF_MS = 15_000L
        const val TORCH_AUTO_OFF_SEC = 15
        const val HRR60_WINDOW_MS = 60_000L
        const val HRR60_WINDOW_SEC = 60
        const val SQI_MIN_BPM = 40.0
        const val SQI_MAX_BPM = 200.0
        const val SQI_REJECT_THRESHOLD = 0.45f
        const val WAVE_BUF_SIZE = 90
        private const val MIN_SQI_SAMPLES = 45
        private const val MIN_IBI_MS = 272.0    // 220 BPM ceiling
        private const val MAX_IBI_MS = 1333.0   // 45 BPM floor
        private const val IBI_BUF_SIZE = 16
        private const val MIN_RED_THRESHOLD = 110f
        private const val DENORMAL_EPS = 1e-12f
        private const val DEFAULT_FRAME_DT_MS = 33.333333
        private const val PARABOLIC_DENOM_EPS = 1e-12
    }

    // DC-removal high-pass + smoothing low-pass (Zero-GC)
    private var dcBaseline = 0f
    private var smoothSignal = 0f
    private var prevSignal = 0f
    private var prevPrevSignal = 0f
    private var signalVarEma = 0.0001f
    private var needsFilterReset = true

    private var torchStartMs = -1L
    private var scanStartMs = -1L
    private var prevTimestampMs = -1L
    private var prevPrevTimestampMs = -1L
    private var lastPeakMs = Double.NaN
    private var frameDtMsEma = DEFAULT_FRAME_DT_MS
    private var initialStableBpm = 0
    private var peakBpm = 0
    private var latestBpm = 0

    // Sub-frame precision IBI ring (Zero-GC)
    private val ibiRing = DoubleArray(IBI_BUF_SIZE)
    private val medianScratch = DoubleArray(IBI_BUF_SIZE)
    private var ibiHead = 0
    private var ibiCount = 0

    // Normalized Autocorrelation SQI ring and scratch buffers (Zero-GC)
    private val waveRing = FloatArray(WAVE_BUF_SIZE)
    private val acScratch = FloatArray(WAVE_BUF_SIZE)
    private val sqPrefix = DoubleArray(WAVE_BUF_SIZE + 1)
    private var waveHead = 0
    private var waveCount = 0

    // Public read-only diagnostics
    var autocorrelationSqi: Float = 0f
        private set
    var lastIbiMs: Double = 0.0
        private set
    var latestRmssdMs: Float = 0f
        private set

    // Pulsed HRR-60 tracker state
    var isHrr60Active: Boolean = false
        private set
    var isHrr60Complete: Boolean = false
        private set
    var hrr60PeakBpm: Int = 0
        private set
    var hrr60DropBpm: Int = 0
        private set
    var hrr60ElapsedSec: Int = 0
        private set
    private var hrr60StartMs: Long = -1L

    private fun flushDenormal(v: Float): Float = if (abs(v) < DENORMAL_EPS) 0f else v

    @Synchronized
    fun reset() {
        dcBaseline = 0f
        smoothSignal = 0f
        prevSignal = 0f
        prevPrevSignal = 0f
        signalVarEma = 0.0001f
        needsFilterReset = true
        torchStartMs = -1L
        scanStartMs = -1L
        prevTimestampMs = -1L
        prevPrevTimestampMs = -1L
        lastPeakMs = Double.NaN
        frameDtMsEma = DEFAULT_FRAME_DT_MS
        initialStableBpm = 0
        peakBpm = 0
        latestBpm = 0
        ibiHead = 0
        ibiCount = 0
        waveHead = 0
        waveCount = 0
        autocorrelationSqi = 0f
        lastIbiMs = 0.0
        latestRmssdMs = 0f
        for (i in 0 until IBI_BUF_SIZE) {
            ibiRing[i] = 0.0
            medianScratch[i] = 0.0
        }
        for (i in 0 until WAVE_BUF_SIZE) {
            waveRing[i] = 0f
            acScratch[i] = 0f
        }
        resetHrr60()
    }

    /**
     * Resets only the Pulsed HRR-60 recovery tracker state.
     */
    @Synchronized
    fun resetHrr60() {
        isHrr60Active = false
        isHrr60Complete = false
        hrr60PeakBpm = 0
        hrr60DropBpm = 0
        hrr60ElapsedSec = 0
        hrr60StartMs = -1L
    }

    /**
     * Starts a Pulsed 60-second Heart Rate Recovery (HRR-60) session anchored to `peakBpm`.
     * If `startTimestampMs < 0L`, the 60s timer anchors on the first `updateHrr60` call.
     */
    fun startHrr60Recovery(peakBpm: Int, startTimestampMs: Long = -1L) {
        resetHrr60()
        if (peakBpm <= 0) return
        hrr60PeakBpm = peakBpm.coerceIn(30, 250)
        hrr60StartMs = startTimestampMs
        isHrr60Active = true
    }

    /**
     * Updates the Pulsed HRR-60 tracker with a heart-rate measurement at `timestampMs`.
     * Rejects invalid or low-SQI readings. Once 60 seconds have elapsed, locks and returns
     * the recovery drop in BPM (`peakBpm - recoveryBpm`, floored at 0). Returns 0 prior to 60s.
     */
    fun updateHrr60(
        currentBpm: Int,
        timestampMs: Long,
        sqi: Float = 1.0f
    ): Int {
        if (!isHrr60Active) return 0
        if (hrr60StartMs < 0L) {
            hrr60StartMs = timestampMs
        }
        val elapsedMs = (timestampMs - hrr60StartMs).coerceAtLeast(0L)
        hrr60ElapsedSec = (elapsedMs / 1000L).toInt()

        if (isHrr60Complete) {
            return hrr60DropBpm
        }

        val validReading = currentBpm in 30..250 && sqi.isFinite() && sqi >= SQI_REJECT_THRESHOLD
        if (!validReading) {
            return 0
        }

        if (elapsedMs >= HRR60_WINDOW_MS) {
            hrr60DropBpm = (hrr60PeakBpm - currentBpm).coerceAtLeast(0)
            isHrr60Complete = true
            return hrr60DropBpm
        }
        return 0
    }

    /**
     * Computes sub-frame parabolic vertex offset `delta` in `[-0.5, 0.5]` frames from a
     * 3-point local peak stencil `(yPrev, yCurr, yNext)`.
     */
    fun parabolicPeakOffset(yPrev: Float, yCurr: Float, yNext: Float): Float {
        if (!yPrev.isFinite() || !yCurr.isFinite() || !yNext.isFinite()) return 0f
        val denom = yPrev.toDouble() - 2.0 * yCurr.toDouble() + yNext.toDouble()
        if (abs(denom) < PARABOLIC_DENOM_EPS) return 0f
        val delta = 0.5 * (yPrev.toDouble() - yNext.toDouble()) / denom
        if (!delta.isFinite()) return 0f
        return delta.toFloat().coerceIn(-0.5f, 0.5f)
    }

    /**
     * Computes the normalized Autocorrelation Signal Quality Index (`sqi` in `[0.0, 1.0]`)
     * over the physiological heart-rate lag range (40 - 200 BPM) using Zero-GC scratch buffers.
     */
    fun computeAutocorrelationSqi(): Float {
        val n = waveCount
        if (n < MIN_SQI_SAMPLES) return 0f

        val dtMs = frameDtMsEma.coerceIn(15.0, 66.7)
        val minLag = ((60_000.0 / SQI_MAX_BPM) / dtMs).roundToInt().coerceIn(4, n / 2)
        val maxLag = ((60_000.0 / SQI_MIN_BPM) / dtMs).roundToInt().coerceIn(minLag, n - 16)
        if (maxLag < minLag) return 0f

        // Unwrap circular buffer chronologically into acScratch and compute window mean
        val startIdx = (waveHead - n + WAVE_BUF_SIZE) % WAVE_BUF_SIZE
        var sum = 0.0
        for (i in 0 until n) {
            val v = waveRing[(startIdx + i) % WAVE_BUF_SIZE]
            val clean = if (v.isFinite()) v else 0f
            acScratch[i] = clean
            sum += clean.toDouble()
        }
        val mean = (sum / n.toDouble()).toFloat()

        // Zero-mean center and build squared prefix sums for O(1) variance denominators per lag
        sqPrefix[0] = 0.0
        for (i in 0 until n) {
            val centered = acScratch[i] - mean
            acScratch[i] = centered
            sqPrefix[i + 1] = sqPrefix[i] + centered.toDouble() * centered.toDouble()
        }
        if (sqPrefix[n] < 1e-10) return 0f

        var maxCorr = 0.0
        for (lag in minLag..maxLag) {
            val len = n - lag
            val energyA = sqPrefix[len]
            val energyB = sqPrefix[n] - sqPrefix[lag]
            val denomSq = energyA * energyB
            if (denomSq <= 1e-16) continue

            var dot = 0.0
            for (i in 0 until len) {
                dot += acScratch[i].toDouble() * acScratch[i + lag].toDouble()
            }
            val r = dot / sqrt(denomSq)
            if (r.isFinite() && r > maxCorr) {
                maxCorr = r
            }
        }
        return maxCorr.toFloat().coerceIn(0f, 1f)
    }

    /**
     * Feeds mean red & green channel intensities (0..255) from a 176x144 rear-camera frame.
     */
    @Synchronized
    fun processOpticalSample(
        meanRed: Float,
        meanGreen: Float,
        timestampMs: Long
    ): HeartRateScanSnapshot {
        if (torchStartMs < 0L) {
            torchStartMs = timestampMs
        }
        val torchElapsedMs = (timestampMs - torchStartMs).coerceAtLeast(0L)
        val isTorchAutoOff = torchElapsedMs >= TORCH_AUTO_OFF_MS
        val torchRemainingSec = if (isTorchAutoOff) {
            0
        } else {
            (((TORCH_AUTO_OFF_MS - torchElapsedMs) + 999L) / 1000L).toInt().coerceIn(0, TORCH_AUTO_OFF_SEC)
        }

        val inputsFinite = meanRed.isFinite() && meanGreen.isFinite()
        val fingerPresent = inputsFinite && meanGreen >= 0f && meanRed >= MIN_RED_THRESHOLD && meanRed > meanGreen * 1.15f
        if (!fingerPresent) {
            needsFilterReset = true
            lastPeakMs = Double.NaN
            prevTimestampMs = -1L
            prevPrevTimestampMs = -1L
            waveHead = 0
            waveCount = 0
            ibiHead = 0
            ibiCount = 0
            autocorrelationSqi = 0f
            val noFingerMsg = if (isTorchAutoOff) {
                "Torch auto-off after 15s for LED safety"
            } else {
                "Cover rear camera lens + flash with your fingertip"
            }
            return HeartRateScanSnapshot(
                currentBpm = latestBpm,
                peakBpm = peakBpm,
                hrr60DropBpm = computeHrr60(),
                readinessScore = computeReadinessScore(),
                signalQualityPct = 0,
                elapsedSec = if (scanStartMs >= 0L) ((timestampMs - scanStartMs).coerceAtLeast(0L) / 1000L).toInt() else 0,
                isFingerDetected = false,
                latestWaveSample = 0f,
                signalStability = RppgSignalStability.NO_SIGNAL,
                isTorchAutoOff = isTorchAutoOff,
                torchRemainingSec = torchRemainingSec,
                statusMessage = noFingerMsg,
                autocorrelationSqi = 0f,
                rmssdMs = latestRmssdMs,
                isHrr60Active = isHrr60Active,
                hrr60ElapsedSec = hrr60ElapsedSec
            )
        }

        val ratio = meanRed / (meanGreen + 1f)
        if (scanStartMs < 0L) {
            scanStartMs = timestampMs
        }
        if (needsFilterReset) {
            dcBaseline = flushDenormal(ratio)
            smoothSignal = 0f
            prevSignal = 0f
            prevPrevSignal = 0f
            signalVarEma = 0.0001f
            prevTimestampMs = timestampMs
            prevPrevTimestampMs = -1L
            waveHead = 0
            waveCount = 0
            autocorrelationSqi = 0f
            needsFilterReset = false
        } else if (prevTimestampMs >= 0L) {
            val dt = (timestampMs - prevTimestampMs).toDouble()
            if (dt in 10.0..120.0) {
                frameDtMsEma += 0.1 * (dt - frameDtMsEma)
            }
        }

        // High-pass DC removal (~0.75 Hz cutoff at 30 FPS)
        dcBaseline = flushDenormal(dcBaseline + 0.14f * (ratio - dcBaseline))
        val ac = ratio - dcBaseline
        // Low-pass smoothing (~3.7 Hz cutoff at 30 FPS)
        smoothSignal = flushDenormal(smoothSignal + 0.42f * (ac - smoothSignal))
        signalVarEma += 0.08f * (smoothSignal * smoothSignal - signalVarEma)
        val std = sqrt(signalVarEma.coerceAtLeast(1e-8f))

        // Push filtered AC sample into Zero-GC autocorrelation ring
        waveRing[waveHead] = smoothSignal
        waveHead = (waveHead + 1) % WAVE_BUF_SIZE
        if (waveCount < WAVE_BUF_SIZE) waveCount++

        val hasSqiWindow = waveCount >= MIN_SQI_SAMPLES
        autocorrelationSqi = if (hasSqiWindow) computeAutocorrelationSqi() else 0f
        val sqiAcceptable = !hasSqiWindow || autocorrelationSqi >= SQI_REJECT_THRESHOLD

        // Local peak detection on 3-point stencil with sub-frame parabolic interpolation
        if (prevSignal > prevPrevSignal && prevSignal >= smoothSignal && prevSignal > std * 0.45f) {
            val basePeakMs = if (prevTimestampMs >= 0L) prevTimestampMs.toDouble() else timestampMs.toDouble()
            val deltaFrames = parabolicPeakOffset(prevPrevSignal, prevSignal, smoothSignal).toDouble()
            val dtSpanMs = if (deltaFrames >= 0.0) {
                if (prevTimestampMs >= 0L && timestampMs > prevTimestampMs) {
                    (timestampMs - prevTimestampMs).toDouble().coerceIn(1.0, 200.0)
                } else {
                    frameDtMsEma
                }
            } else {
                if (prevPrevTimestampMs >= 0L && prevTimestampMs > prevPrevTimestampMs) {
                    (prevTimestampMs - prevPrevTimestampMs).toDouble().coerceIn(1.0, 200.0)
                } else {
                    frameDtMsEma
                }
            }
            val subFramePeakMs = basePeakMs + deltaFrames * dtSpanMs

            val filterSettled = waveCount >= 30
            if (filterSettled && sqiAcceptable && lastPeakMs.isFinite()) {
                val ibi = subFramePeakMs - lastPeakMs
                if (ibi.isFinite() && ibi in MIN_IBI_MS..MAX_IBI_MS) {
                    val medianIbi = computeMedianIbi()
                    // Reject motion-artifact outliers (>35% sudden jump from rolling median)
                    val isPlausible = medianIbi <= 0.0 || abs(ibi - medianIbi) <= medianIbi * 0.35
                    if (isPlausible) {
                        ibiRing[ibiHead] = ibi
                        ibiHead = (ibiHead + 1) % IBI_BUF_SIZE
                        if (ibiCount < IBI_BUF_SIZE) ibiCount++
                        lastIbiMs = ibi

                        val cleanMedian = computeMedianIbi()
                        if (cleanMedian > 0.0) {
                            latestBpm = (60_000.0 / cleanMedian).roundToInt().coerceIn(45, 220)
                            if (latestBpm > peakBpm) peakBpm = latestBpm
                            if (initialStableBpm == 0 && ibiCount >= 4) {
                                initialStableBpm = latestBpm
                            }
                            if (isHrr60Active && hasSqiWindow) {
                                updateHrr60(latestBpm, timestampMs, autocorrelationSqi)
                            }
                        }
                    }
                }
            }
            if (filterSettled && sqiAcceptable && subFramePeakMs.isFinite()) {
                lastPeakMs = subFramePeakMs
            }
        }

        prevPrevSignal = prevSignal
        prevSignal = smoothSignal
        prevPrevTimestampMs = prevTimestampMs
        prevTimestampMs = timestampMs

        val elapsedSec = ((timestampMs - scanStartMs).coerceAtLeast(0L) / 1000L).toInt()
        val ibiQuality = (ibiCount.toFloat() / 6f).coerceIn(0f, 1f)
        val combinedQuality = if (hasSqiWindow) {
            (ibiQuality * autocorrelationSqi).coerceIn(0f, 1f)
        } else {
            ibiQuality
        }
        val quality = (combinedQuality * 100f).roundToInt()
        val isOverSaturated = meanRed > 248f && std < 0.0005f
        val stability = when {
            isOverSaturated -> RppgSignalStability.ADJUST_PRESSURE
            hasSqiWindow && autocorrelationSqi < SQI_REJECT_THRESHOLD -> RppgSignalStability.ADJUST_PRESSURE
            ibiCount >= 4 -> RppgSignalStability.OPTIMAL
            else -> RppgSignalStability.ADJUST_PRESSURE
        }
        val msg = when {
            isTorchAutoOff && latestBpm > 0 -> "Scan complete: $latestBpm BPM - Torch auto-off (15s safety)"
            isTorchAutoOff -> "Torch auto-off after 15s for LED safety"
            isOverSaturated -> "Pressing too hard - Lighten fingertip pressure"
            hasSqiWindow && autocorrelationSqi < SQI_REJECT_THRESHOLD -> "Noisy pulse - Hold fingertip steady"
            ibiCount < 4 -> "Hold still... locking optical pulse ($elapsedSec s)"
            else -> "Signal optimal: $latestBpm BPM - Steady pulse"
        }

        val readiness = computeReadinessScore()
        val normWave = (smoothSignal / (std * 2.4f)).coerceIn(-1f, 1f)
        return HeartRateScanSnapshot(
            currentBpm = latestBpm,
            peakBpm = peakBpm,
            hrr60DropBpm = computeHrr60(),
            readinessScore = readiness,
            signalQualityPct = quality,
            elapsedSec = elapsedSec,
            isFingerDetected = true,
            latestWaveSample = if (normWave.isFinite()) normWave else 0f,
            signalStability = stability,
            isTorchAutoOff = isTorchAutoOff,
            torchRemainingSec = torchRemainingSec,
            statusMessage = msg,
            autocorrelationSqi = autocorrelationSqi,
            rmssdMs = latestRmssdMs,
            isHrr60Active = isHrr60Active,
            hrr60ElapsedSec = hrr60ElapsedSec
        )
    }

    private fun computeHrr60(): Int {
        if (isHrr60Active) {
            return if (isHrr60Complete) hrr60DropBpm else 0
        }
        if (initialStableBpm <= 0 || latestBpm <= 0) return 0
        return (peakBpm.coerceAtLeast(initialStableBpm) - latestBpm).coerceAtLeast(0)
    }

    /**
     * Computes sub-frame HRV RMSSD in milliseconds from the rolling IBI buffer.
     */
    fun computeRmssdMs(): Float {
        if (ibiCount < 5) {
            latestRmssdMs = 0f
            return 0f
        }
        var sumSqDiff = 0.0
        var pairs = 0
        for (i in 1 until ibiCount) {
            val prevIdx = (ibiHead - i - 1 + IBI_BUF_SIZE) % IBI_BUF_SIZE
            val currIdx = (ibiHead - i + IBI_BUF_SIZE) % IBI_BUF_SIZE
            val diff = ibiRing[currIdx] - ibiRing[prevIdx]
            if (diff.isFinite()) {
                sumSqDiff += diff * diff
                pairs++
            }
        }
        if (pairs == 0) {
            latestRmssdMs = 0f
            return 0f
        }
        val rmssd = sqrt(sumSqDiff / pairs)
        val clean = if (rmssd.isFinite()) rmssd.toFloat() else 0f
        latestRmssdMs = clean
        return clean
    }

    private fun computeReadinessScore(): Int {
        if (ibiCount < 5) {
            latestRmssdMs = 0f
            return 0
        }
        val rmssdMs = computeRmssdMs().toDouble()
        // Map typical athletic RMSSD (15..95 ms) into 0..100 readiness score
        return ((rmssdMs - 10.0) / 80.0 * 100.0).roundToInt().coerceIn(20, 100)
    }

    private fun computeMedianIbi(): Double {
        if (ibiCount == 0) return 0.0
        for (i in 0 until ibiCount) medianScratch[i] = ibiRing[i]
        medianScratch.sort(0, ibiCount)
        return medianScratch[ibiCount / 2]
    }
}
