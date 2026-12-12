package com.jumpropeai.nativebridge

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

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

    const val OPTICAL_ROI_MAX_W = 120
    const val OPTICAL_ROI_MAX_H = 60
    const val OPTICAL_ROI_MAX_BYTES = OPTICAL_ROI_MAX_W * OPTICAL_ROI_MAX_H
    const val OPTICAL_FLICKER_HISTORY = 8
    const val OPTICAL_STATE_FLOATS = 32
    const val OPTICAL_STATE_BYTES = OPTICAL_STATE_FLOATS * 4
    const val OPTICAL_OUT_STREAK_OFFSET = 16 * 4
    const val OPTICAL_OUT_RAW_DIFF_OFFSET = 17 * 4
    const val OPTICAL_OUT_MEAN_LUMA_OFFSET = 18 * 4
    const val OPTICAL_OUT_EDGE_CONTRAST_OFFSET = 19 * 4
    const val OPTICAL_OUT_FLICKER_RATIO_OFFSET = 20 * 4
    const val OPTICAL_OUT_FLICKER_SUPPRESSED_OFFSET = 21 * 4

    const val WIND_HPF_DEFAULT_CUTOFF_HZ = 80.0f
    const val WIND_HPF_STATE_BYTES = 8

    private val isNativeLoaded = AtomicBoolean(false)
    private val hpssMedianScratch: ThreadLocal<FloatArray> = ThreadLocal.withInitial {
        FloatArray(HPSS_MAX_WINDOW)
    }
    private val opticalRowScratch: ThreadLocal<FloatArray> = ThreadLocal.withInitial {
        FloatArray(OPTICAL_ROI_MAX_H)
    }
    private val opticalSortScratch: ThreadLocal<FloatArray> = ThreadLocal.withInitial {
        FloatArray(OPTICAL_ROI_MAX_H)
    }
    private val opticalRowAvgScratch: ThreadLocal<FloatArray> = ThreadLocal.withInitial {
        FloatArray(OPTICAL_ROI_MAX_H)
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
            val dxDouble = (x.toDouble() - xPrev.toDouble()) / dtSec.toDouble()
            val dx = dxDouble.coerceIn(-Float.MAX_VALUE.toDouble(), Float.MAX_VALUE.toDouble()).toFloat()
            val dxHat = flushDenormal(aD * dx + (1.0f - aD) * dxPrev)

            val cutoff = safeMinCutoff + safeBeta * abs(dxHat)
            val r = tau * cutoff * dtSec
            val a = if (r.isFinite() && r > 0.0f) (r / (r + 1.0f)).coerceIn(0.0f, 1.0f) else 0.0f
            val xHat = flushDenormal((a.toDouble() * x.toDouble() + (1.0f - a).toDouble() * xPrev.toDouble()).toFloat())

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

    /**
     * Zero-GC, Zero-Copy NV21 Y-plane ROI temporal differencing & 50/60 Hz AC flicker guard ([CAM-01]).
     */
    fun evalOpticalRoiDirect(
        currDirect: ByteBuffer,
        prevDirect: ByteBuffer,
        bgMaskDirect: ByteBuffer,
        stateDirect: ByteBuffer,
        width: Int,
        height: Int,
        learnStaticMask: Boolean,
        dtMs: Float = 33.333f
    ): Boolean {
        if (width <= 0 || height <= 0 || width > OPTICAL_ROI_MAX_W || height > OPTICAL_ROI_MAX_H) {
            return false
        }
        val len = width * height
        if (!currDirect.isDirect || !prevDirect.isDirect || !bgMaskDirect.isDirect || !stateDirect.isDirect) {
            return false
        }
        if (bgMaskDirect === currDirect || bgMaskDirect === prevDirect || bgMaskDirect === stateDirect ||
            stateDirect === currDirect || stateDirect === prevDirect
        ) {
            return false
        }
        if (currDirect.capacity() < len ||
            prevDirect.capacity() < len ||
            bgMaskDirect.capacity() < len ||
            stateDirect.capacity() < OPTICAL_STATE_BYTES
        ) {
            return false
        }
        if (isNativeLoaded.get() && stateDirect.order() == ByteOrder.LITTLE_ENDIAN) {
            val status = nativeEvalOpticalRoiDirect(
                currDirect,
                prevDirect,
                bgMaskDirect,
                stateDirect,
                width,
                height,
                learnStaticMask,
                dtMs
            )
            if (status == 1) return true
            if (status == -5) return false
        }

        val rowSigned = opticalRowScratch.get() ?: return false
        val rowSort = opticalSortScratch.get() ?: return false
        val rowAvgs = opticalRowAvgScratch.get() ?: return false

        var currSum = 0.0f
        var prevSum = 0.0f
        var edgeSum = 0.0f
        for (r in 0 until height) {
            val rowOff = r * width
            for (c in 0 until width) {
                val p = rowOff + c
                val cur = currDirect.get(p).toInt() and 0xFF
                val prv = prevDirect.get(p).toInt() and 0xFF
                currSum += cur.toFloat()
                prevSum += prv.toFloat()
                val dx = if (c > 0) abs(cur - (currDirect.get(p - 1).toInt() and 0xFF)) else 0
                val dy = if (r > 0) abs(cur - (currDirect.get(p - width).toInt() and 0xFF)) else 0
                val edge = dx + dy
                if (r > 0 && c > 0) {
                    edgeSum += edge.toFloat()
                }
                if (learnStaticMask && edge >= 28) {
                    val v = if (edge > 255) 255 else edge
                    val curMask = bgMaskDirect.get(p).toInt() and 0xFF
                    if (v > curMask) bgMaskDirect.put(p, v.toByte())
                    if (c > 0 && v > (bgMaskDirect.get(p - 1).toInt() and 0xFF)) bgMaskDirect.put(p - 1, v.toByte())
                    if (c + 1 < width && v > (bgMaskDirect.get(p + 1).toInt() and 0xFF)) bgMaskDirect.put(p + 1, v.toByte())
                    if (r > 0 && v > (bgMaskDirect.get(p - width).toInt() and 0xFF)) bgMaskDirect.put(p - width, v.toByte())
                    if (r + 1 < height && v > (bgMaskDirect.get(p + width).toInt() and 0xFF)) bgMaskDirect.put(p + width, v.toByte())
                }
            }
        }

        val currMean = currSum / len.toFloat()
        val prevMean = prevSum / len.toFloat()
        val edgeDenom = if (width > 1 && height > 1) ((width - 1) * (height - 1)).toFloat() else len.toFloat()
        val edgeContrast = flushDenormal(edgeSum / edgeDenom)

        for (r in 0 until height) {
            val rowOff = r * width
            var sSum = 0
            for (c in 0 until width) {
                val p = rowOff + c
                sSum += (currDirect.get(p).toInt() and 0xFF) - (prevDirect.get(p).toInt() and 0xFF)
            }
            val rs = sSum.toFloat() / width.toFloat()
            rowSigned[r] = rs
            rowSort[r] = rs
        }
        for (i in 1 until height) {
            val key = rowSort[i]
            var j = i
            while (j > 0 && rowSort[j - 1] > key) {
                rowSort[j] = rowSort[j - 1]
                j--
            }
            rowSort[j] = key
        }
        val mid = height ushr 1
        val medianSignedDelta = if ((height and 1) == 1) rowSort[mid] else 0.5f * (rowSort[mid - 1] + rowSort[mid])
        val medianDeltaRound = if (medianSignedDelta.isFinite()) kotlin.math.round(medianSignedDelta).toInt() else 0

        val globalDelta = currMean - prevMean
        var head = (stateDirect.getInt(8 * 4) and 0x7FFF_FFFF) % OPTICAL_FLICKER_HISTORY
        var count = stateDirect.getInt(9 * 4).coerceIn(0, OPTICAL_FLICKER_HISTORY)
        stateDirect.putFloat(head * 4, if (globalDelta.isFinite()) globalDelta else 0.0f)
        head = (head + 1) % OPTICAL_FLICKER_HISTORY
        if (count < OPTICAL_FLICKER_HISTORY) count++
        val active = count.coerceAtMost(OPTICAL_FLICKER_HISTORY)

        var signFlips = 0
        if (active >= 2) {
            val firstPos = (head + OPTICAL_FLICKER_HISTORY - active) % OPTICAL_FLICKER_HISTORY
            var prevD = stateDirect.getFloat(firstPos * 4)
            for (idx in 1 until active) {
                val pos = (head + OPTICAL_FLICKER_HISTORY - active + idx) % OPTICAL_FLICKER_HISTORY
                val curD = stateDirect.getFloat(pos * 4)
                if (prevD * curD < -16.0f) {
                    signFlips++
                }
                prevD = curD
            }
        }

        var peakRow = 0.0f
        var secondRow = 0.0f
        var meanRow = 0.0f
        var totalCentered = 0.0f
        for (r in 0 until height) {
            val rowOff = r * width
            var rowAcc = 0.0f
            for (c in 0 until width) {
                val p = rowOff + c
                val d = ((currDirect.get(p).toInt() and 0xFF) - (prevDirect.get(p).toInt() and 0xFF)) - medianDeltaRound
                var mag = abs(d).toFloat()
                if ((bgMaskDirect.get(p).toInt() and 0xFF) >= 28) {
                    mag *= 0.25f
                }
                rowAcc += mag
            }
            totalCentered += rowAcc
            val rAvg = rowAcc / width.toFloat()
            rowAvgs[r] = rAvg
            meanRow += rAvg
            if (rAvg > peakRow) {
                secondRow = peakRow
                peakRow = rAvg
            } else if (rAvg > secondRow) {
                secondRow = rAvg
            }
        }
        meanRow /= height.toFloat()
        val rawDiffEnergy = flushDenormal(totalCentered / len.toFloat())

        var broadRows = 0
        if (peakRow > 1.0f) {
            val thresh = 0.45f * peakRow
            for (r in 0 until height) {
                if (rowAvgs[r] >= thresh) broadRows++
            }
        }
        val top2 = 0.65f * peakRow + 0.35f * secondRow
        val rawStreak = flushDenormal((top2 - meanRow * 0.38f).coerceAtLeast(0.0f))
        val safeDt = if (dtMs.isFinite() && dtMs > 0.0f) dtMs else 33.333f
        if (safeDt < 0.0f) return false
        val flickerRatio = flushDenormal((abs(globalDelta) / (abs(globalDelta) + rawStreak + 1e-4f)).coerceIn(0.0f, 1.0f))

        val broadBand = peakRow > 1.0f && broadRows * 3 > height
        val isAcOscillation = signFlips >= 3
        val isFlickerSuppressed = (isAcOscillation && (broadBand || rawStreak < 12.0f)) ||
            (abs(globalDelta) >= 10.0f && rawStreak < 6.0f)
        val streakEnergy = if (isFlickerSuppressed) 0.0f else rawStreak

        stateDirect.putInt(8 * 4, head)
        stateDirect.putInt(9 * 4, count)
        stateDirect.putFloat(OPTICAL_OUT_STREAK_OFFSET, streakEnergy)
        stateDirect.putFloat(OPTICAL_OUT_RAW_DIFF_OFFSET, rawDiffEnergy)
        stateDirect.putFloat(OPTICAL_OUT_MEAN_LUMA_OFFSET, flushDenormal(currMean))
        stateDirect.putFloat(OPTICAL_OUT_EDGE_CONTRAST_OFFSET, edgeContrast)
        stateDirect.putFloat(OPTICAL_OUT_FLICKER_RATIO_OFFSET, flickerRatio)
        stateDirect.putFloat(OPTICAL_OUT_FLICKER_SUPPRESSED_OFFSET, if (isFlickerSuppressed) 1.0f else 0.0f)
        return true
    }

    /**
     * Zero-GC in-place 80 Hz Butterworth 2nd-order high-pass wind filter ([SIG-03]).
     */
    fun highPassWindFilterDirect(
        pcmDirect: ByteBuffer,
        stateDirect: ByteBuffer,
        count: Int,
        sampleRate: Float = 16_000.0f,
        cutoffHz: Float = WIND_HPF_DEFAULT_CUTOFF_HZ
    ): Boolean {
        if (count <= 0) return count == 0
        if (!pcmDirect.isDirect || !stateDirect.isDirect || pcmDirect === stateDirect) return false
        val reqBytes = count.toLong() * 4L
        if (pcmDirect.capacity().toLong() < reqBytes || stateDirect.capacity() < WIND_HPF_STATE_BYTES) {
            return false
        }
        val isLittleEndian = pcmDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            stateDirect.order() == ByteOrder.LITTLE_ENDIAN
        if (isNativeLoaded.get() && isLittleEndian) {
            val status = nativeHighPassWindFilterDirect(pcmDirect, stateDirect, count, sampleRate, cutoffHz)
            if (status == count) return true
            if (status == -5) return false
        }

        val sr = if (sampleRate.isFinite() && sampleRate >= 1000.0f) sampleRate else 16_000.0f
        val maxFc = 0.45f * sr
        val fc = if (cutoffHz.isFinite() && cutoffHz >= 1.0f) {
            if (cutoffHz < maxFc) cutoffHz else maxFc
        } else {
            if (WIND_HPF_DEFAULT_CUTOFF_HZ < maxFc) WIND_HPF_DEFAULT_CUTOFF_HZ else maxFc
        }
        val w0 = (2.0 * PI * fc.toDouble() / sr.toDouble()).toFloat()
        val cosW0 = cos(w0.toDouble()).toFloat()
        val sinW0 = sin(w0.toDouble()).toFloat()
        val alpha = sinW0 * (1.0 / sqrt(2.0)).toFloat()
        val a0 = 1.0f + alpha
        val b0 = ((1.0f + cosW0) * 0.5f) / a0
        val b1 = (-(1.0f + cosW0)) / a0
        val b2 = b0
        val a1 = (-2.0f * cosW0) / a0
        val a2 = (1.0f - alpha) / a0

        val z1Init = stateDirect.getFloat(0)
        val z2Init = stateDirect.getFloat(4)
        var z1 = if (z1Init.isFinite()) flushDenormal(z1Init) else 0.0f
        var z2 = if (z2Init.isFinite()) flushDenormal(z2Init) else 0.0f

        for (i in 0 until count) {
            val byteOff = i * 4
            if (!z1.isFinite() || !z2.isFinite()) {
                z1 = 0.0f
                z2 = 0.0f
            }
            val raw = pcmDirect.getFloat(byteOff)
            val x = if (raw.isFinite()) raw else 0.0f
            val y = b0 * x + z1
            z1 = flushDenormal(b1 * x - a1 * y + z2)
            z2 = flushDenormal(b2 * x - a2 * y)
            val out = if (y.isFinite()) {
                flushDenormal(y)
            } else {
                z1 = 0.0f
                z2 = 0.0f
                0.0f
            }
            pcmDirect.putFloat(byteOff, out)
        }
        stateDirect.putFloat(0, z1)
        stateDirect.putFloat(4, z2)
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

    @JvmStatic
    private external fun nativeEvalOpticalRoiDirect(
        currBuf: ByteBuffer,
        prevBuf: ByteBuffer,
        bgMaskBuf: ByteBuffer,
        stateBuf: ByteBuffer,
        width: Int,
        height: Int,
        learnStaticMask: Boolean,
        dtMs: Float
    ): Int

    @JvmStatic
    private external fun nativeHighPassWindFilterDirect(
        pcmBuf: ByteBuffer,
        stateBuf: ByteBuffer,
        count: Int,
        sampleRate: Float,
        cutoffHz: Float
    ): Int
}
