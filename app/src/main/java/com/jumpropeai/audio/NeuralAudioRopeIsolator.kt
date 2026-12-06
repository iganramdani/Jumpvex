package com.jumpropeai.audio

import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Jumpvex v7.0 — Harmonic-Percussive Spectral Rope-Whip Isolator (`HPSS` @ 200 Hz).
 *
 * Strips sustained horizontal harmonic music ridges (EDM bass, vocals, synth pads, gym PA)
 * while isolating `< 18 ms` broadband percussive rope-whip & shoe-strike spikes (`cleanWhipZ`).
 *
 * Designed for Zero-GC execution on offline 200 Hz (5 ms hop) `FluxSample` streams as well
 * as causal 17-frame sliding median windows.
 */
object NeuralAudioRopeIsolator {

    private const val HPSS_WINDOW = JumpvexNativeBridge.HPSS_MAX_WINDOW // 11 frames
    private const val HPSS_HALF = HPSS_WINDOW / 2 // 5 frames

    /**
     * Computes a normalized percussive-isolated rope-whip curve (`[0.0 .. 2.0]`) aligned 1:1
     * with the input `fluxSamples` (100 Hz or 200 Hz).
     *
     * High-frequency broadband whip energy (`wideHigh` + `high2`) is contrasted against
     * sustained 55 ms horizontal harmonic energy (`bass` + sustained `mid` floor) using an
     * 11-frame HPSS median window so loud EDM kick/basslines do not masquerade as rope turns.
     */
    fun isolateCleanWhipSeries(fluxSamples: List<FluxSample>): FloatArray {
        val n = fluxSamples.size
        if (n == 0) return FloatArray(0)
        val rawPerc = FloatArray(n)
        val scratchWin = FloatArray(HPSS_WINDOW)

        // Step 1: Broadband high-whip vs low-bass harmonic suppression per frame
        for (i in 0 until n) {
            val s = fluxSamples[i]
            val highWhip = s.wideHigh * 0.60f + s.high2 * 0.25f + s.high1 * 0.15f
            val bassBleed = s.bass * 0.32f
            rawPerc[i] = max(0f, highWhip - bassBleed)
        }

        // Step 2: Subtract 11-frame (55 ms @ 200 Hz) horizontal harmonic median floor
        val isolated = FloatArray(n)
        for (i in 0 until n) {
            val w0 = max(0, i - HPSS_HALF)
            val w1 = min(n - 1, i + HPSS_HALF)
            var cnt = 0
            for (k in w0..w1) {
                scratchWin[cnt++] = rawPerc[k]
            }
            val localFloor = quickMedian(scratchWin, cnt)
            isolated[i] = max(0f, rawPerc[i] - localFloor)
        }

        // Step 3: Robust MAD normalization into [0.0 .. 2.0] matching Python trainer bit-for-bit
        val sampleStep = max(1, n / 512)
        val sub = FloatArray((n + sampleStep - 1) / sampleStep)
        var sc = 0
        var idx = 0
        while (idx < n && sc < sub.size) {
            sub[sc++] = isolated[idx]
            idx += sampleStep
        }
        val med = quickMedian(sub, sc) + 1e-5f
        for (k in 0 until sc) {
            sub[k] = abs(sub[k] - med)
        }
        val mad = quickMedian(sub, sc) + 1e-4f

        for (i in 0 until n) {
            val z = ((isolated[i] - med) / mad).coerceIn(0f, 12f) / 6f
            isolated[i] = z
        }
        return isolated
    }

    /**
     * [AI-06] 9–11 frame HPSS Sub-Band Split (`60–250 Hz` impact vs `2.5–8 kHz` whoosh) with
     * temporal coincidence guard backed by `JumpvexNativeBridge.hpssSubBandIsolateDirect`.
     */
    fun isolateSubBandCoincidentSeries(
        fluxSamples: List<FluxSample>,
        hpssWindow: Int = HPSS_WINDOW,
        coincidenceWindow: Int = JumpvexNativeBridge.COINCIDENCE_MAX_WINDOW,
        minImpactPerc: Float = 0.015f,
        minWhooshPerc: Float = 0.003f
    ): FloatArray {
        val n = fluxSamples.size
        if (n == 0) return FloatArray(0)

        val impBuf = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
        val whoBuf = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
        val outImp = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
        val outWho = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
        val outGated = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)

        for (i in 0 until n) {
            val s = fluxSamples[i]
            impBuf.putFloat(i * 4, s.bass)
            whoBuf.putFloat(i * 4, if (s.whooshHigh > 0f) s.whooshHigh else s.wideHigh)
        }

        val ok = JumpvexNativeBridge.hpssSubBandIsolateDirect(
            impactDirect = impBuf,
            whooshDirect = whoBuf,
            count = n,
            hpssWindow = hpssWindow,
            coincidenceWindow = coincidenceWindow,
            minImpactPerc = minImpactPerc,
            minWhooshPerc = minWhooshPerc,
            outImpactPercDirect = outImp,
            outWhooshPercDirect = outWho,
            outGatedDirect = outGated
        )
        if (!ok) return FloatArray(n)

        val isolated = FloatArray(n) { i -> outGated.getFloat(i * 4) }
        val sampleStep = max(1, n / 512)
        val sub = FloatArray((n + sampleStep - 1) / sampleStep)
        var sc = 0
        var idx = 0
        while (idx < n && sc < sub.size) {
            sub[sc++] = isolated[idx]
            idx += sampleStep
        }
        val med = quickMedian(sub, sc) + 1e-5f
        for (k in 0 until sc) {
            sub[k] = abs(sub[k] - med)
        }
        val mad = quickMedian(sub, sc) + 1e-4f

        for (i in 0 until n) {
            isolated[i] = if (isolated[i] <= 0f) {
                0f
            } else {
                ((isolated[i] - med) / mad).coerceIn(0f, 12f) / 6f
            }
        }
        return isolated
    }

    /**
     * AI Engine v18 — 2.5-second sliding local adaptive MAD normalization (500 frames @ 200 Hz).
     * Prevents mid-sprint crowd cheering or background music volume shifts from saturating or
     * desensitizing global MAD thresholds.
     */
    fun isolateLocalAdaptiveMadZ(fluxSamples: List<FluxSample>, windowFrames: Int = 500): FloatArray {
        val n = fluxSamples.size
        if (n == 0) return FloatArray(0)
        val rawPerc = FloatArray(n)
        val scratchWin = FloatArray(HPSS_WINDOW)
        for (i in 0 until n) {
            val s = fluxSamples[i]
            val highWhip = s.wideHigh * 0.60f + s.high2 * 0.25f + s.high1 * 0.15f
            rawPerc[i] = max(0f, highWhip - s.bass * 0.32f)
        }
        val isolated = FloatArray(n)
        for (i in 0 until n) {
            val w0 = max(0, i - HPSS_HALF)
            val w1 = min(n - 1, i + HPSS_HALF)
            var cnt = 0
            for (k in w0..w1) scratchWin[cnt++] = rawPerc[k]
            isolated[i] = max(0f, rawPerc[i] - quickMedian(scratchWin, cnt))
        }

        val zOut = FloatArray(n)
        val halfWin = max(16, windowFrames / 2)
        val sub = FloatArray(64)
        for (i in 0 until n) {
            val a = max(0, i - halfWin)
            val b = min(n - 1, i + halfWin)
            val span = b - a + 1
            val step = max(1, span / 64)
            var sc = 0
            var idx = a
            while (idx <= b && sc < 64) {
                sub[sc++] = isolated[idx]
                idx += step
            }
            val med = quickMedian(sub, sc) + 1e-5f
            for (k in 0 until sc) sub[k] = abs(sub[k] - med)
            val mad = quickMedian(sub, sc) + 1e-4f
            zOut[i] = ((isolated[i] - med) / mad).coerceIn(-2f, 6f)
        }
        return zOut
    }

    /**
     * Estimates ambient audio SNR (dB) over recent 200 Hz flux samples for pre-sprint IJRC
     * `AUDIO_DEGRADED_NYQUIST_RISK` detection (`< 6 dB` triggers HUD warning).
     */
    fun estimateAmbientSnrDb(fluxSamples: List<FluxSample>): Float {
        val n = fluxSamples.size
        if (n < 16) return 0f
        var sumSq = 0.0
        var peak = 0f
        for (i in 0 until n) {
            val s = fluxSamples[i]
            val v = max(0f, s.wideHigh * 0.60f + s.high2 * 0.25f + s.high1 * 0.15f)
            sumSq += (v * v).toDouble()
            if (v > peak) peak = v
        }
        val rms = kotlin.math.sqrt(sumSq / n).toFloat()
        if (peak < 1e-5f || rms < 1e-6f) return 0f
        return (20.0 * kotlin.math.log10((peak / rms).toDouble().coerceAtLeast(1.0))).toFloat()
    }

    private fun quickMedian(buf: FloatArray, len: Int): Float {
        if (len <= 0) return 0f
        // Insertion sort on tiny stack-like reusable array (len <= 512) — zero allocations!
        for (i in 1 until len) {
            val v = buf[i]
            var j = i - 1
            while (j >= 0 && buf[j] > v) {
                buf[j + 1] = buf[j]
                j--
            }
            buf[j + 1] = v
        }
        val mid = len ushr 1
        return if ((len and 1) == 1) buf[mid] else 0.5f * (buf[mid - 1] + buf[mid])
    }
}
