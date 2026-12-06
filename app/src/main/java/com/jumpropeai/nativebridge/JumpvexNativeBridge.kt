package com.jumpropeai.nativebridge

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs

object JumpvexNativeBridge {
    const val HPSS_MIN_WINDOW = 9
    const val HPSS_MAX_WINDOW = 11
    const val COINCIDENCE_MAX_WINDOW = 9
    const val SUBBAND_STATE_FLOATS = 48
    const val SUBBAND_STATE_BYTES = SUBBAND_STATE_FLOATS * 4
    const val SUBBAND_STATE_OUT_IMPACT_OFFSET = 44 * 4
    const val SUBBAND_STATE_OUT_WHOOSH_OFFSET = 45 * 4
    const val SUBBAND_STATE_OUT_GATED_OFFSET = 46 * 4
    const val SUBBAND_STATE_OUT_COINCIDENT_OFFSET = 47 * 4

    private val isNativeLoaded = AtomicBoolean(false)
    private val hpssMedianScratch: ThreadLocal<FloatArray> = ThreadLocal.withInitial {
        FloatArray(HPSS_MAX_WINDOW)
    }

    init {
        try {
            System.loadLibrary("jumpvex_core")
            isNativeLoaded.set(true)
        } catch (_: LinkageError) {
            isNativeLoaded.set(false)
        } catch (_: SecurityException) {
            isNativeLoaded.set(false)
        }
    }

    fun isAvailable(): Boolean = isNativeLoaded.get()

    private fun flushDenormal(x: Float): Float = if (abs(x) < 1e-12f) 0.0f else x

    private fun sanitizeFlux(x: Float): Float =
        if (x.isFinite() && x > 0.0f) flushDenormal(x) else 0.0f

    private fun normalizeHpssWindow(w: Int): Int =
        if (w <= HPSS_MIN_WINDOW) HPSS_MIN_WINDOW else HPSS_MAX_WINDOW

    private fun medianInPlace(buf: FloatArray, len: Int): Float {
        val n = len.coerceAtMost(HPSS_MAX_WINDOW)
        if (n <= 0) return 0.0f
        for (i in 1 until n) {
            val key = buf[i]
            var j = i
            while (j > 0 && buf[j - 1] > key) {
                buf[j] = buf[j - 1]
                j--
            }
            buf[j] = key
        }
        val mid = n ushr 1
        return if ((n and 1) == 1) buf[mid] else 0.5f * (buf[mid - 1] + buf[mid])
    }

    /**
     * Sub-frame parabolic peak interpolation (millisecond precision, [CAM-05]).
     * Automatically falls back to pure JVM math if native .so is unavailable (e.g., Robolectric tests).
     */
    fun interpolatePeakMs(
        yPrev: Float,
        yCurr: Float,
        yNext: Float,
        frameTimestampMs: Double,
        frameStepMs: Double
    ): Double {
        if (!frameTimestampMs.isFinite()) return 0.0
        if (!frameStepMs.isFinite() || !yPrev.isFinite() || !yCurr.isFinite() || !yNext.isFinite()) {
            return frameTimestampMs
        }
        if (isNativeLoaded.get()) {
            return nativeInterpolatePeakMs(yPrev, yCurr, yNext, frameTimestampMs, frameStepMs)
        }
        val denom = yPrev - 2.0f * yCurr + yNext
        if (!denom.isFinite() || abs(denom) < 1e-6f) return frameTimestampMs
        val delta = 0.5f * (yPrev - yNext) / denom
        if (!delta.isFinite()) return frameTimestampMs
        return frameTimestampMs + (delta.coerceIn(-0.5f, 0.5f).toDouble() * frameStepMs)
    }

    /**
     * Zero-GC batch One-Euro Filter operating on pre-allocated DirectByteBuffers ([SIG-01]).
     * Native JNI fast-path requires ByteOrder.LITTLE_ENDIAN on both direct buffers.
     */
    fun filterSeriesDirect(
        inputDirect: ByteBuffer,
        outputDirect: ByteBuffer,
        count: Int,
        dtSec: Float,
        minCutoff: Float = 1.2f,
        beta: Float = 0.05f,
        dCutoff: Float = 1.0f
    ): Boolean {
        if (count <= 0 || !inputDirect.isDirect || !outputDirect.isDirect) return false
        val requiredBytes = count.toLong() * 4L
        if (inputDirect.capacity().toLong() < requiredBytes || outputDirect.capacity().toLong() < requiredBytes) {
            return false
        }
        val isLittleEndian = inputDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            outputDirect.order() == ByteOrder.LITTLE_ENDIAN
        if (isNativeLoaded.get() && isLittleEndian) {
            val status = nativeFilterSeriesDirect(
                inputDirect, outputDirect, count, dtSec, minCutoff, beta, dCutoff
            )
            if (status == count) return true
        }
        // Pure Kotlin fallback for local JVM unit testing or non-little-endian buffers
        val safeMinCutoff = if (minCutoff.isFinite() && minCutoff > 1e-6f) minCutoff else 1.0f
        val safeBeta = if (beta.isFinite() && beta >= 0.0f) beta else 0.0f
        val safeDCutoff = if (dCutoff.isFinite() && dCutoff > 1e-6f) dCutoff else 1.0f
        val tau = (2.0 * PI).toFloat()

        var initialized = false
        var xPrev = 0.0f
        var dxPrev = 0.0f
        for (i in 0 until count) {
            val byteOffset = i * 4
            val x = inputDirect.getFloat(byteOffset)
            if (!x.isFinite()) {
                outputDirect.putFloat(byteOffset, if (initialized) xPrev else 0.0f)
                continue
            }
            if (!initialized || !dtSec.isFinite() || dtSec <= 1e-6f) {
                xPrev = flushDenormal(x)
                dxPrev = 0.0f
                initialized = true
                outputDirect.putFloat(byteOffset, xPrev)
                continue
            }
            val rD = tau * safeDCutoff * dtSec
            val aD = if (rD.isFinite() && rD > 0.0f) (rD / (rD + 1.0f)).coerceIn(0.0f, 1.0f) else 0.0f
            val dx = (x - xPrev) / dtSec
            val dxHat = flushDenormal(aD * dx + (1.0f - aD) * dxPrev)

            val cutoff = safeMinCutoff + safeBeta * abs(dxHat)
            val r = tau * cutoff * dtSec
            val a = if (r.isFinite() && r > 0.0f) (r / (r + 1.0f)).coerceIn(0.0f, 1.0f) else 0.0f
            val xHat = flushDenormal(a * x + (1.0f - a) * xPrev)

            outputDirect.putFloat(byteOffset, xHat)
            xPrev = xHat
            dxPrev = dxHat
        }
        return true
    }

    /**
     * Zero-GC batch 9–11 frame HPSS sub-band audio split & coincidence guard ([AI-06]).
     */
    fun hpssSubBandIsolateDirect(
        impactDirect: ByteBuffer,
        whooshDirect: ByteBuffer,
        count: Int,
        hpssWindow: Int = HPSS_MAX_WINDOW,
        coincidenceWindow: Int = COINCIDENCE_MAX_WINDOW,
        minImpactPerc: Float = 0.02f,
        minWhooshPerc: Float = 0.02f,
        outImpactPercDirect: ByteBuffer,
        outWhooshPercDirect: ByteBuffer,
        outGatedDirect: ByteBuffer
    ): Boolean {
        if (count <= 0) return false
        if (!impactDirect.isDirect || !whooshDirect.isDirect ||
            !outImpactPercDirect.isDirect || !outWhooshPercDirect.isDirect || !outGatedDirect.isDirect
        ) {
            return false
        }
        if (outImpactPercDirect === impactDirect || outImpactPercDirect === whooshDirect ||
            outWhooshPercDirect === impactDirect || outWhooshPercDirect === whooshDirect ||
            outGatedDirect === impactDirect || outGatedDirect === whooshDirect ||
            outImpactPercDirect === outWhooshPercDirect || outImpactPercDirect === outGatedDirect ||
            outWhooshPercDirect === outGatedDirect
        ) {
            return false
        }
        val reqBytes = count.toLong() * 4L
        if (impactDirect.capacity().toLong() < reqBytes ||
            whooshDirect.capacity().toLong() < reqBytes ||
            outImpactPercDirect.capacity().toLong() < reqBytes ||
            outWhooshPercDirect.capacity().toLong() < reqBytes ||
            outGatedDirect.capacity().toLong() < reqBytes
        ) {
            return false
        }
        val isLittleEndian = impactDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            whooshDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            outImpactPercDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            outWhooshPercDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            outGatedDirect.order() == ByteOrder.LITTLE_ENDIAN
        if (isNativeLoaded.get() && isLittleEndian) {
            val status = nativeHpssSubBandIsolateDirect(
                impactDirect,
                whooshDirect,
                count,
                hpssWindow,
                coincidenceWindow,
                minImpactPerc,
                minWhooshPerc,
                outImpactPercDirect,
                outWhooshPercDirect,
                outGatedDirect
            )
            if (status == count) return true
            if (status == -5) return false
        }

        val effHpss = normalizeHpssWindow(hpssWindow)
        val halfHpss = effHpss ushr 1
        val effCoinc = coincidenceWindow.coerceIn(1, COINCIDENCE_MAX_WINDOW)
        val safeMinImp = if (minImpactPerc.isFinite() && minImpactPerc >= 0.0f) minImpactPerc else 0.02f
        val safeMinWho = if (minWhooshPerc.isFinite() && minWhooshPerc >= 0.0f) minWhooshPerc else 0.02f
        val scratch = hpssMedianScratch.get() ?: return false

        for (i in 0 until count) {
            val w0 = (i - halfHpss).coerceAtLeast(0)
            val w1 = (i + halfHpss).coerceAtMost(count - 1)
            var cnt = 0
            for (k in w0..w1) {
                if (cnt < HPSS_MAX_WINDOW) {
                    scratch[cnt++] = sanitizeFlux(impactDirect.getFloat(k * 4))
                }
            }
            val impFloor = medianInPlace(scratch, cnt)
            cnt = 0
            for (k in w0..w1) {
                if (cnt < HPSS_MAX_WINDOW) {
                    scratch[cnt++] = sanitizeFlux(whooshDirect.getFloat(k * 4))
                }
            }
            val whoFloor = medianInPlace(scratch, cnt)
            val impCur = sanitizeFlux(impactDirect.getFloat(i * 4))
            val whoCur = sanitizeFlux(whooshDirect.getFloat(i * 4))
            outImpactPercDirect.putFloat(i * 4, flushDenormal((impCur - impFloor).coerceAtLeast(0.0f)))
            outWhooshPercDirect.putFloat(i * 4, flushDenormal((whoCur - whoFloor).coerceAtLeast(0.0f)))
        }

        for (i in 0 until count) {
            val whoP = outWhooshPercDirect.getFloat(i * 4)
            if (whoP < safeMinWho) {
                outGatedDirect.putFloat(i * 4, 0.0f)
                continue
            }
            val w0 = (i - effCoinc).coerceAtLeast(0)
            val w1 = (i + effCoinc).coerceAtMost(count - 1)
            var nearbyImpact = 0.0f
            for (k in w0..w1) {
                val v = outImpactPercDirect.getFloat(k * 4)
                if (v > nearbyImpact) nearbyImpact = v
            }
            val gated = if (nearbyImpact >= safeMinImp) {
                flushDenormal(kotlin.math.sqrt((whoP * nearbyImpact).toDouble()).toFloat())
            } else {
                0.0f
            }
            outGatedDirect.putFloat(i * 4, gated)
        }
        return true
    }

    /**
     * Zero-GC causal 9–11 frame HPSS sub-band step backed by a 192-byte DirectByteBuffer ([AI-06]).
     */
    fun hpssSubBandStepDirect(
        stateDirect: ByteBuffer,
        impactFlux: Float,
        whooshFlux: Float,
        hpssWindow: Int = HPSS_MAX_WINDOW,
        coincidenceWindow: Int = COINCIDENCE_MAX_WINDOW,
        minImpactPerc: Float = 0.02f,
        minWhooshPerc: Float = 0.02f
    ): Boolean {
        if (!stateDirect.isDirect || stateDirect.capacity() < SUBBAND_STATE_BYTES) return false
        if (isNativeLoaded.get() && stateDirect.order() == ByteOrder.LITTLE_ENDIAN) {
            val status = nativeHpssSubBandStepDirect(
                stateDirect,
                impactFlux,
                whooshFlux,
                hpssWindow,
                coincidenceWindow,
                minImpactPerc,
                minWhooshPerc
            )
            if (status == 1) return true
        }

        val effHpss = normalizeHpssWindow(hpssWindow)
        val effCoinc = coincidenceWindow.coerceIn(1, COINCIDENCE_MAX_WINDOW)
        val safeMinImp = if (minImpactPerc.isFinite() && minImpactPerc >= 0.0f) minImpactPerc else 0.02f
        val safeMinWho = if (minWhooshPerc.isFinite() && minWhooshPerc >= 0.0f) minWhooshPerc else 0.02f
        val imp = sanitizeFlux(impactFlux)
        val who = sanitizeFlux(whooshFlux)

        var hpssHead = (stateDirect.getInt(40 * 4) and 0x7FFF_FFFF) % effHpss
        var hpssCount = stateDirect.getInt(41 * 4).coerceIn(0, HPSS_MAX_WINDOW)
        stateDirect.putFloat(hpssHead * 4, imp)
        stateDirect.putFloat((HPSS_MAX_WINDOW + hpssHead) * 4, who)
        hpssHead = (hpssHead + 1) % effHpss
        if (hpssCount < effHpss) hpssCount++
        val activeHpss = hpssCount.coerceAtMost(effHpss)

        val scratch = hpssMedianScratch.get() ?: return false
        for (k in 0 until activeHpss) {
            scratch[k] = stateDirect.getFloat(k * 4)
        }
        val impFloor = medianInPlace(scratch, activeHpss)
        for (k in 0 until activeHpss) {
            scratch[k] = stateDirect.getFloat((HPSS_MAX_WINDOW + k) * 4)
        }
        val whoFloor = medianInPlace(scratch, activeHpss)

        val impactPerc = flushDenormal((imp - impFloor).coerceAtLeast(0.0f))
        val whooshPerc = flushDenormal((who - whoFloor).coerceAtLeast(0.0f))

        val coincBase = HPSS_MAX_WINDOW * 2
        var coincHead = (stateDirect.getInt(42 * 4) and 0x7FFF_FFFF) % effCoinc
        var coincCount = stateDirect.getInt(43 * 4).coerceIn(0, COINCIDENCE_MAX_WINDOW)
        stateDirect.putFloat((coincBase + coincHead) * 4, impactPerc)
        stateDirect.putFloat((coincBase + COINCIDENCE_MAX_WINDOW + coincHead) * 4, whooshPerc)
        coincHead = (coincHead + 1) % effCoinc
        if (coincCount < effCoinc) coincCount++
        val activeCoinc = coincCount.coerceAtMost(effCoinc)

        var recentImpactMax = 0.0f
        var recentWhooshMax = 0.0f
        for (k in 0 until activeCoinc) {
            val iv = stateDirect.getFloat((coincBase + k) * 4)
            if (iv > recentImpactMax) recentImpactMax = iv
            val wv = stateDirect.getFloat((coincBase + COINCIDENCE_MAX_WINDOW + k) * 4)
            if (wv > recentWhooshMax) recentWhooshMax = wv
        }

        val activeNow = impactPerc >= safeMinImp || whooshPerc >= safeMinWho
        val coincident = activeNow && recentImpactMax >= safeMinImp && recentWhooshMax >= safeMinWho
        val gatedEnergy = if (coincident) {
            flushDenormal(kotlin.math.sqrt((recentImpactMax * recentWhooshMax).toDouble()).toFloat())
        } else {
            0.0f
        }

        stateDirect.putInt(40 * 4, hpssHead)
        stateDirect.putInt(41 * 4, hpssCount)
        stateDirect.putInt(42 * 4, coincHead)
        stateDirect.putInt(43 * 4, coincCount)
        stateDirect.putFloat(SUBBAND_STATE_OUT_IMPACT_OFFSET, impactPerc)
        stateDirect.putFloat(SUBBAND_STATE_OUT_WHOOSH_OFFSET, whooshPerc)
        stateDirect.putFloat(SUBBAND_STATE_OUT_GATED_OFFSET, gatedEnergy)
        stateDirect.putFloat(SUBBAND_STATE_OUT_COINCIDENT_OFFSET, if (coincident) 1.0f else 0.0f)
        return true
    }

    @JvmStatic
    private external fun nativeInterpolatePeakMs(
        yPrev: Float,
        yCurr: Float,
        yNext: Float,
        frameTimestampMs: Double,
        frameStepMs: Double
    ): Double

    @JvmStatic
    private external fun nativeFilterSeriesDirect(
        inputBuf: ByteBuffer,
        outputBuf: ByteBuffer,
        count: Int,
        dtSec: Float,
        minCutoff: Float,
        beta: Float,
        dCutoff: Float
    ): Int

    @JvmStatic
    private external fun nativeHpssSubBandIsolateDirect(
        impactBuf: ByteBuffer,
        whooshBuf: ByteBuffer,
        count: Int,
        hpssWindow: Int,
        coincidenceWindow: Int,
        minImpactPerc: Float,
        minWhooshPerc: Float,
        outImpactBuf: ByteBuffer,
        outWhooshBuf: ByteBuffer,
        outGatedBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeHpssSubBandStepDirect(
        stateBuf: ByteBuffer,
        impactFlux: Float,
        whooshFlux: Float,
        hpssWindow: Int,
        coincidenceWindow: Int,
        minImpactPerc: Float,
        minWhooshPerc: Float
    ): Int
}
