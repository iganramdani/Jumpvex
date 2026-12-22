package com.jumpropeai.nativebridge

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Arrays
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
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
    const val OPTICAL_OUT_BEST_SLOPE_OFFSET = 22 * 4
    const val RADON_SLOPE_DIVISOR = 8

    const val KALMAN_STATE_FLOATS = 8
    const val KALMAN_STATE_BYTES = KALMAN_STATE_FLOATS * 4
    const val KALMAN_OUT_THETA_OFFSET = 0
    const val KALMAN_OUT_OMEGA_OFFSET = 4
    const val KALMAN_OUT_RPM_OFFSET = 6 * 4

    const val SUPERFLUX_OUT_FLOATS = 4
    const val SUPERFLUX_OUT_BYTES = SUPERFLUX_OUT_FLOATS * 4
    const val SUPERFLUX_OUT_IMPACT_OFFSET = 0
    const val SUPERFLUX_OUT_WHOOSH_OFFSET = 4
    const val SUPERFLUX_OUT_SFM_OFFSET = 8
    const val SUPERFLUX_OUT_GATED_WHOOSH_OFFSET = 12

    const val SPARSE_LK_DEFAULT_WIN_RADIUS = 4
    const val SPARSE_LK_DEFAULT_MAX_ITERS = 5
    const val SPARSE_LK_MAX_WIN_RADIUS = 12
    const val SPARSE_LK_MAX_ITERS = 5
    private const val MAX_THREAD_LOCAL_LK_BYTES = 512 * 1024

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
    private val opticalDiffMapScratch: ThreadLocal<FloatArray> = ThreadLocal.withInitial {
        FloatArray(OPTICAL_ROI_MAX_BYTES)
    }
    private val radonSlopes = intArrayOf(-2, -1, 0, 1, 2)
    private val lkPrevYDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val lkCurrYDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val lkPtsDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val lkOutXYDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val lkOutStatusDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    const val MINIVAR_STATUS_POSE_ONLY = 0
    const val MINIVAR_STATUS_VERIFIED = 1
    const val MINIVAR_STATUS_ROPELESS_VETO = 2
    const val MINIVAR_REASON_NONE = 0
    const val MINIVAR_REASON_DUAL_VETO = 1
    const val MINIVAR_REASON_GLOBAL_GATE_VETO = 2
    const val MINIVAR_REASON_EYES_STRONG_OVERRIDE = 3
    const val MINIVAR_REASON_EYES_EARS_VETO = 4
    const val MINIVAR_REASON_EYES_ONLY_VETO = 5
    private const val MINIVAR_POOL_STACK_CAP = 256
    private const val MINIVAR_GATE_PARAM_FLOATS = 16
    private const val MINIVAR_GATE_OUT_FLOATS = 16
    private val miniVarPoolDirect: ThreadLocal<ByteBuffer> = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(MINIVAR_POOL_STACK_CAP * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val miniVarParamsDirect: ThreadLocal<ByteBuffer> = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(MINIVAR_GATE_PARAM_FLOATS * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val miniVarOutDirect: ThreadLocal<ByteBuffer> = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(MINIVAR_GATE_OUT_FLOATS * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val simccXDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val simccYDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val simccOutDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val catmullInDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val catmullOutDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val oneEuroPoseInDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val oneEuroPoseFlagsDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val oneEuroPoseOutDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val rtsMeasDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val rtsConfDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val rtsHasMeasDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val rtsDtDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val rtsOutPosDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val percentileInDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val acSqiInDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val percentileJvmScratch: ThreadLocal<FloatArray?> = ThreadLocal()
    private val acSqiCleanScratch: ThreadLocal<FloatArray?> = ThreadLocal()
    private val acSqiPrefixScratch: ThreadLocal<DoubleArray?> = ThreadLocal()

    data class MiniVarGateResult(
        val statusCode: Int,
        val reasonCode: Int,
        val activeRefs: Int,
        val ropelessVeto: Boolean,
        val globalGateVeto: Boolean,
        val eyesVeto: Boolean,
        val eyesClearRopeless: Boolean,
        val earsAgreeOrUnavail: Boolean,
        val strongEyesOverride: Boolean,
        val strongEyesPositiveShield: Boolean,
        val fusedRaw: Float,
        val fusedFinal: Float,
        val wPose: Float,
        val wEyes: Float,
        val wEars: Float,
        val totalW: Float
    )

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
            if (status == -5) return false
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
                flushDenormal(kotlin.math.sqrt(whoP.toDouble() * nearbyImpact.toDouble()).toFloat())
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
            scratch[k] = sanitizeFlux(stateDirect.getFloat(k * 4))
        }
        val impFloor = medianInPlace(scratch, activeHpss)
        for (k in 0 until activeHpss) {
            scratch[k] = sanitizeFlux(stateDirect.getFloat((HPSS_MAX_WINDOW + k) * 4))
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
            val iv = sanitizeFlux(stateDirect.getFloat((coincBase + k) * 4))
            if (iv > recentImpactMax) recentImpactMax = iv
            val wv = sanitizeFlux(stateDirect.getFloat((coincBase + COINCIDENCE_MAX_WINDOW + k) * 4))
            if (wv > recentWhooshMax) recentWhooshMax = wv
        }

        val activeNow = impactPerc >= safeMinImp || whooshPerc >= safeMinWho
        val coincident = activeNow && recentImpactMax >= safeMinImp && recentWhooshMax >= safeMinWho
        val gatedEnergy = if (coincident) {
            flushDenormal(kotlin.math.sqrt(recentImpactMax.toDouble() * recentWhooshMax.toDouble()).toFloat())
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
        val medianDeltaRound = if (medianSignedDelta.isFinite()) roundHalfAwayFromZero(medianSignedDelta) else 0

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

    private fun medianRowSignedDelta(
        currDirect: ByteBuffer,
        refDirect: ByteBuffer,
        width: Int,
        height: Int,
        rowSort: FloatArray
    ): Int {
        for (r in 0 until height) {
            val rowOff = r * width
            var sSum = 0
            for (c in 0 until width) {
                val p = rowOff + c
                sSum += (currDirect.get(p).toInt() and 0xFF) - (refDirect.get(p).toInt() and 0xFF)
            }
            rowSort[r] = sSum.toFloat() / width.toFloat()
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
        val med = if ((height and 1) == 1) rowSort[mid] else 0.5f * (rowSort[mid - 1] + rowSort[mid])
        return if (med.isFinite()) roundHalfAwayFromZero(med) else 0
    }

    private fun roundHalfAwayFromZero(v: Float): Int =
        if (v >= 0.0f) {
            kotlin.math.floor(v.toDouble() + 0.5).toInt()
        } else {
            kotlin.math.ceil(v.toDouble() - 0.5).toInt()
        }

    /**
     * Zero-GC 5-Slope Radon Slant-Stack (`m in {-2,-1,0,1,2}`) + optional 3-frame min-diff ([SIG-11]).
     * Automatically falls back to pure-Kotlin Zero-GC math when native `.so` is unavailable on JVM CI.
     */
    fun evalOpticalRoiRadon3FrameDirect(
        currDirect: ByteBuffer,
        prevDirect: ByteBuffer,
        prev2Direct: ByteBuffer,
        bgMaskDirect: ByteBuffer,
        stateDirect: ByteBuffer,
        width: Int,
        height: Int,
        learnStaticMask: Boolean,
        use3Frame: Boolean,
        dtMs: Float = 33.333f
    ): Boolean {
        if (width <= 0 || height <= 0 || width > OPTICAL_ROI_MAX_W || height > OPTICAL_ROI_MAX_H) {
            return false
        }
        val len = width * height
        if (!currDirect.isDirect || !prevDirect.isDirect || !prev2Direct.isDirect ||
            !bgMaskDirect.isDirect || !stateDirect.isDirect
        ) {
            return false
        }
        if (bgMaskDirect === currDirect || bgMaskDirect === prevDirect || bgMaskDirect === prev2Direct ||
            bgMaskDirect === stateDirect || stateDirect === currDirect || stateDirect === prevDirect ||
            stateDirect === prev2Direct
        ) {
            return false
        }
        if (currDirect.capacity() < len ||
            prevDirect.capacity() < len ||
            prev2Direct.capacity() < len ||
            bgMaskDirect.capacity() < len ||
            stateDirect.capacity() < OPTICAL_STATE_BYTES
        ) {
            return false
        }
        if (isNativeLoaded.get() && stateDirect.order() == ByteOrder.LITTLE_ENDIAN) {
            val status = nativeEvalOpticalRoiRadon3FrameDirect(
                currDirect,
                prevDirect,
                prev2Direct,
                bgMaskDirect,
                stateDirect,
                width,
                height,
                learnStaticMask,
                use3Frame,
                dtMs
            )
            if (status == 1) return true
            if (status == -5) return false
        }

        val rowSort = opticalSortScratch.get() ?: return false
        val lineAvgs = opticalRowAvgScratch.get() ?: return false
        val diffMap = opticalDiffMapScratch.get() ?: return false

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

        val medianDelta1Round = medianRowSignedDelta(currDirect, prevDirect, width, height, rowSort)
        val medianDelta2Round = if (use3Frame) {
            medianRowSignedDelta(currDirect, prev2Direct, width, height, rowSort)
        } else {
            0
        }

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

        var totalCentered = 0.0f
        for (p in 0 until len) {
            val curI = currDirect.get(p).toInt() and 0xFF
            val d1 = abs((curI - (prevDirect.get(p).toInt() and 0xFF)) - medianDelta1Round)
            var mag = if (use3Frame) {
                val d2 = abs((curI - (prev2Direct.get(p).toInt() and 0xFF)) - medianDelta2Round)
                (if (d1 < d2) d1 else d2).toFloat()
            } else {
                d1.toFloat()
            }
            if ((bgMaskDirect.get(p).toInt() and 0xFF) >= 28) {
                mag *= 0.25f
            }
            diffMap[p] = mag
            totalCentered += mag
        }
        val rawDiffEnergy = flushDenormal(totalCentered / len.toFloat())

        val halfW = width ushr 1
        val minValidCols = (width ushr 1).coerceAtLeast(1)
        var bestRawStreak = 0.0f
        var bestSlope = 0
        var bestPeakLine = 0.0f
        var bestBroadRows = 0
        var bestValidRows = 0

        for (sIdx in 0 until radonSlopes.size) {
            val slope = radonSlopes[sIdx]
            var peakLine = 0.0f
            var secondLine = 0.0f
            var meanLine = 0.0f
            var validRows = 0

            for (r0 in 0 until height) {
                var lineSum = 0.0f
                var validCols = 0
                for (c in 0 until width) {
                    val rr = r0 + (slope * (c - halfW)) / RADON_SLOPE_DIVISOR
                    if (rr in 0 until height) {
                        lineSum += diffMap[rr * width + c]
                        validCols++
                    }
                }
                if (validCols >= minValidCols) {
                    val avg = lineSum / validCols.toFloat()
                    lineAvgs[validRows++] = avg
                    meanLine += avg
                    if (avg > peakLine) {
                        secondLine = peakLine
                        peakLine = avg
                    } else if (avg > secondLine) {
                        secondLine = avg
                    }
                }
            }

            if (validRows == 0) continue
            meanLine /= validRows.toFloat()
            val top2 = 0.65f * peakLine + 0.35f * secondLine
            val slopeStreak = flushDenormal((top2 - meanLine * 0.38f).coerceAtLeast(0.0f))

            var broadRows = 0
            if (peakLine > 1.0f) {
                val thresh = 0.45f * peakLine
                for (k in 0 until validRows) {
                    if (lineAvgs[k] >= thresh) broadRows++
                }
            }

            if (slopeStreak > bestRawStreak || (bestValidRows == 0 && slope == 0)) {
                bestRawStreak = slopeStreak
                bestSlope = if (slopeStreak > 0.0f) slope else 0
                bestPeakLine = peakLine
                bestBroadRows = broadRows
                bestValidRows = validRows
            }
        }

        val flickerRatio = flushDenormal((abs(globalDelta) / (abs(globalDelta) + bestRawStreak + 1e-4f)).coerceIn(0.0f, 1.0f))
        val broadBand = bestPeakLine > 1.0f && bestValidRows > 0 && bestBroadRows * 100 > bestValidRows * 45
        val isAcOscillation = signFlips >= 3
        val isFlickerSuppressed = (isAcOscillation && (broadBand || bestRawStreak < 12.0f)) ||
            (abs(globalDelta) >= 10.0f && bestRawStreak < 6.0f)
        val streakEnergy = when {
            isFlickerSuppressed -> 0.0f
            broadBand -> flushDenormal(bestRawStreak * 0.15f)
            else -> bestRawStreak
        }
        val finalSlope = if (isFlickerSuppressed) 0 else bestSlope

        stateDirect.putInt(8 * 4, head)
        stateDirect.putInt(9 * 4, count)
        stateDirect.putFloat(OPTICAL_OUT_STREAK_OFFSET, streakEnergy)
        stateDirect.putFloat(OPTICAL_OUT_RAW_DIFF_OFFSET, rawDiffEnergy)
        stateDirect.putFloat(OPTICAL_OUT_MEAN_LUMA_OFFSET, flushDenormal(currMean))
        stateDirect.putFloat(OPTICAL_OUT_EDGE_CONTRAST_OFFSET, edgeContrast)
        stateDirect.putFloat(OPTICAL_OUT_FLICKER_RATIO_OFFSET, flickerRatio)
        stateDirect.putFloat(OPTICAL_OUT_FLICKER_SUPPRESSED_OFFSET, if (isFlickerSuppressed) 1.0f else 0.0f)
        stateDirect.putFloat(OPTICAL_OUT_BEST_SLOPE_OFFSET, finalSlope.toFloat())
        return true
    }

    private fun remEuclidTau(angle: Float, tau: Float): Float {
        if (!angle.isFinite()) return 0.0f
        var a = angle % tau
        if (a < 0.0f) a += tau
        return a
    }

    private fun wrapPi(angle: Float, pi: Float, tau: Float): Float {
        if (!angle.isFinite()) return 0.0f
        var a = (angle + pi) % tau
        if (a < 0.0f) a += tau
        return a - pi
    }

    /**
     * Zero-GC 2-state [phase_rad, angular_vel_rad_s] Kalman solver step backed by a 32-byte DirectByteBuffer.
     */
    fun ropePhaseKalmanStepDirect(
        stateDirect: ByteBuffer,
        dtSec: Float,
        hasBottomHit: Boolean,
        measurementNoiseVar: Float = 0.05f,
        initialRpm: Float = 120.0f
    ): Boolean {
        if (!stateDirect.isDirect || stateDirect.capacity() < KALMAN_STATE_BYTES) return false
        if (isNativeLoaded.get() && stateDirect.order() == ByteOrder.LITTLE_ENDIAN) {
            val status = nativeRopePhaseKalmanStepDirect(
                stateDirect, dtSec, hasBottomHit, measurementNoiseVar, initialRpm
            )
            if (status == 1) return true
        }

        val pi = PI.toFloat()
        val tau = (2.0 * PI).toFloat()
        val initialized = stateDirect.getFloat(7 * 4)
        var theta: Float
        var omega: Float
        var p00: Float
        var p01: Float
        var p10: Float
        var p11: Float

        if (initialized.isFinite() && initialized >= 0.5f) {
            val rawTheta = stateDirect.getFloat(0)
            val rawOmega = stateDirect.getFloat(4)
            val rawP00 = stateDirect.getFloat(8)
            val rawP01 = stateDirect.getFloat(12)
            val rawP10 = stateDirect.getFloat(16)
            val rawP11 = stateDirect.getFloat(20)
            theta = if (rawTheta.isFinite()) remEuclidTau(rawTheta, tau) else 0.0f
            omega = if (rawOmega.isFinite()) rawOmega.coerceIn(tau * 0.5f, tau * 12.0f) else tau * 2.0f
            p00 = if (rawP00.isFinite() && rawP00 >= 1e-6f) rawP00.coerceIn(1e-6f, 1e6f) else 0.25f
            p01 = if (rawP01.isFinite()) rawP01.coerceIn(-1e6f, 1e6f) else 0.0f
            p10 = if (rawP10.isFinite()) rawP10.coerceIn(-1e6f, 1e6f) else 0.0f
            p11 = if (rawP11.isFinite() && rawP11 >= 1e-6f) rawP11.coerceIn(1e-6f, 1e6f) else 1.0f
        } else {
            val rpm = if (initialRpm.isFinite() && initialRpm > 0.0f) initialRpm else 120.0f
            val omegaRaw = tau * (rpm / 60.0f)
            theta = 0.0f
            omega = if (omegaRaw.isFinite()) omegaRaw.coerceIn(tau * 0.5f, tau * 12.0f) else tau * 12.0f
            p00 = 0.25f
            p01 = 0.0f
            p10 = 0.0f
            p11 = 1.0f
        }

        if (dtSec.isFinite() && dtSec > 0.0f) {
            val dt = dtSec.coerceAtMost(60.0f)
            val thetaRaw = theta + omega * dt
            theta = if (thetaRaw.isFinite()) remEuclidTau(thetaRaw, tau) else 0.0f
            val qTheta = 0.02f * dt
            val qOmega = 0.50f * dt
            val p00New = p00 + dt * (p10 + p01) + dt * dt * p11 + qTheta
            val p01New = p01 + dt * p11
            val p10New = p10 + dt * p11
            val p11New = p11 + qOmega
            p00 = if (p00New.isFinite()) p00New.coerceIn(1e-6f, 1e6f) else 0.25f
            p01 = if (p01New.isFinite()) p01New.coerceIn(-1e6f, 1e6f) else 0.0f
            p10 = if (p10New.isFinite()) p10New.coerceIn(-1e6f, 1e6f) else 0.0f
            p11 = if (p11New.isFinite()) p11New.coerceIn(1e-6f, 1e6f) else 1.0f
        }

        if (hasBottomHit) {
            val rVar = if (measurementNoiseVar.isFinite() && measurementNoiseVar >= 0.0f) {
                measurementNoiseVar.coerceAtMost(1e6f)
            } else {
                0.05f
            }
            val innovation = wrapPi(0.0f - theta, pi, tau)
            val sRaw = p00 + rVar
            val s = if (sRaw.isFinite()) sRaw.coerceAtLeast(1e-5f) else 1.0f
            val k0Raw = p00 / s
            val k1Raw = p10 / s
            val k0 = if (k0Raw.isFinite()) k0Raw.coerceIn(0.0f, 1.0f) else 0.0f
            val k1 = if (k1Raw.isFinite()) k1Raw.coerceIn(-1e3f, 1e3f) else 0.0f
            val thetaNext = theta + k0 * innovation
            theta = if (thetaNext.isFinite()) remEuclidTau(thetaNext, tau) else 0.0f
            val omegaNext = omega + k1 * innovation
            omega = if (omegaNext.isFinite()) omegaNext.coerceIn(tau * 0.5f, tau * 12.0f) else tau * 2.0f
            val p00Old = p00
            val p01Old = p01
            val p00Upd = p00Old - k0 * p00Old
            val p01Upd = p01Old - k0 * p01Old
            val p10Upd = p10 - k1 * p00Old
            val p11Upd = p11 - k1 * p01Old
            p00 = if (p00Upd.isFinite()) p00Upd.coerceIn(1e-6f, 1e6f) else 0.25f
            p01 = if (p01Upd.isFinite()) p01Upd.coerceIn(-1e6f, 1e6f) else 0.0f
            p10 = if (p10Upd.isFinite()) p10Upd.coerceIn(-1e6f, 1e6f) else 0.0f
            p11 = if (p11Upd.isFinite()) p11Upd.coerceIn(1e-6f, 1e6f) else 1.0f
        }

        val currentRpm = (omega / tau) * 60.0f
        stateDirect.putFloat(0, theta)
        stateDirect.putFloat(4, omega)
        stateDirect.putFloat(8, p00)
        stateDirect.putFloat(12, p01)
        stateDirect.putFloat(16, p10)
        stateDirect.putFloat(20, p11)
        stateDirect.putFloat(KALMAN_OUT_RPM_OFFSET, currentRpm)
        stateDirect.putFloat(7 * 4, 1.0f)
        return true
    }

    /**
     * Zero-GC single-pass fused YUV420 -> (Packed Y + ARGB8888) converter ([CAM-06]).
     */
    fun yuv420ToYAndArgbDirect(
        yDirect: ByteBuffer,
        uDirect: ByteBuffer,
        vDirect: ByteBuffer,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        width: Int,
        height: Int,
        outYDirect: ByteBuffer,
        outArgbDirect: ByteBuffer
    ): Boolean {
        if (width <= 0 || height <= 0 || yRowStride < width || uvRowStride <= 0 || uvPixelStride <= 0) {
            return false
        }
        if (!yDirect.isDirect || !uDirect.isDirect || !vDirect.isDirect ||
            !outYDirect.isDirect || !outArgbDirect.isDirect
        ) {
            return false
        }
        if (outYDirect === yDirect || outYDirect === uDirect || outYDirect === vDirect ||
            outArgbDirect === yDirect || outArgbDirect === uDirect || outArgbDirect === vDirect ||
            outYDirect === outArgbDirect
        ) {
            return false
        }
        val pixels = width.toLong() * height.toLong()
        val argbBytes = pixels * 4L
        if (outYDirect.capacity().toLong() < pixels || outArgbDirect.capacity().toLong() < argbBytes) {
            return false
        }
        val maxYIdx = (height - 1).toLong() * yRowStride.toLong() + (width - 1).toLong()
        val uvRows = (height + 1) ushr 1
        val uvCols = (width + 1) ushr 1
        val maxUvIdx = (uvRows - 1).toLong() * uvRowStride.toLong() + (uvCols - 1).toLong() * uvPixelStride.toLong()
        if (maxYIdx >= yDirect.capacity().toLong() ||
            maxUvIdx >= uDirect.capacity().toLong() ||
            maxUvIdx >= vDirect.capacity().toLong()
        ) {
            return false
        }

        if (isNativeLoaded.get() && outArgbDirect.order() == ByteOrder.LITTLE_ENDIAN) {
            val status = nativeYuv420ToYAndArgbDirect(
                yDirect, uDirect, vDirect, yRowStride, uvRowStride, uvPixelStride,
                width, height, outYDirect, outArgbDirect
            )
            if (status == pixels.toInt()) return true
            if (status == -5) return false
        }

        for (row in 0 until height) {
            val yRowOff = row * yRowStride
            val uvRowOff = (row ushr 1) * uvRowStride
            val dstRowOff = row * width
            var col = 0
            while (col + 1 < width) {
                val uvIdx = uvRowOff + (col ushr 1) * uvPixelStride
                val d = (uDirect.get(uvIdx).toInt() and 0xFF) - 128
                val e = (vDirect.get(uvIdx).toInt() and 0xFF) - 128
                val rChr = 409 * e
                val gChr = -100 * d - 208 * e
                val bChr = 516 * d

                val y0Byte = yDirect.get(yRowOff + col)
                val y1Byte = yDirect.get(yRowOff + col + 1)
                val idx0 = dstRowOff + col
                val idx1 = idx0 + 1
                outYDirect.put(idx0, y0Byte)
                outYDirect.put(idx1, y1Byte)

                val c0 = ((y0Byte.toInt() and 0xFF) - 16).coerceAtLeast(0) * 298
                val r0 = ((c0 + rChr + 128) shr 8).coerceIn(0, 255)
                val g0 = ((c0 + gChr + 128) shr 8).coerceIn(0, 255)
                val b0 = ((c0 + bChr + 128) shr 8).coerceIn(0, 255)
                outArgbDirect.putInt(idx0 * 4, (0xFF shl 24) or (r0 shl 16) or (g0 shl 8) or b0)

                val c1 = ((y1Byte.toInt() and 0xFF) - 16).coerceAtLeast(0) * 298
                val r1 = ((c1 + rChr + 128) shr 8).coerceIn(0, 255)
                val g1 = ((c1 + gChr + 128) shr 8).coerceIn(0, 255)
                val b1 = ((c1 + bChr + 128) shr 8).coerceIn(0, 255)
                outArgbDirect.putInt(idx1 * 4, (0xFF shl 24) or (r1 shl 16) or (g1 shl 8) or b1)
                col += 2
            }
            if (col < width) {
                val uvIdx = uvRowOff + (col ushr 1) * uvPixelStride
                val d = (uDirect.get(uvIdx).toInt() and 0xFF) - 128
                val e = (vDirect.get(uvIdx).toInt() and 0xFF) - 128
                val rChr = 409 * e
                val gChr = -100 * d - 208 * e
                val bChr = 516 * d

                val y0Byte = yDirect.get(yRowOff + col)
                val idx0 = dstRowOff + col
                outYDirect.put(idx0, y0Byte)
                val c0 = ((y0Byte.toInt() and 0xFF) - 16).coerceAtLeast(0) * 298
                val r0 = ((c0 + rChr + 128) shr 8).coerceIn(0, 255)
                val g0 = ((c0 + gChr + 128) shr 8).coerceIn(0, 255)
                val b0 = ((c0 + bChr + 128) shr 8).coerceIn(0, 255)
                outArgbDirect.putInt(idx0 * 4, (0xFF shl 24) or (r0 shl 16) or (g0 shl 8) or b0)
            }
        }
        return true
    }

    /**
     * Zero-GC Dual-Path SuperFlux + Spectral Flatness (SFM) audio helper ([SIG-12]).
     */
    fun dualPathSuperFluxSfmDirect(
        currMagDirect: ByteBuffer,
        prevMagDirect: ByteBuffer,
        numBins: Int,
        impactStart: Int,
        impactEnd: Int,
        whooshStart: Int,
        whooshEnd: Int,
        maxFilterRadius: Int = 1,
        outDirect: ByteBuffer
    ): Boolean {
        if (numBins <= 0) return false
        if (!currMagDirect.isDirect || !prevMagDirect.isDirect || !outDirect.isDirect) return false
        if (outDirect === currMagDirect || outDirect === prevMagDirect) return false
        val magBytes = numBins.toLong() * 4L
        if (currMagDirect.capacity().toLong() < magBytes ||
            prevMagDirect.capacity().toLong() < magBytes ||
            outDirect.capacity() < SUPERFLUX_OUT_BYTES
        ) {
            return false
        }
        val isLittleEndian = currMagDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            prevMagDirect.order() == ByteOrder.LITTLE_ENDIAN &&
            outDirect.order() == ByteOrder.LITTLE_ENDIAN
        if (isNativeLoaded.get() && isLittleEndian) {
            val status = nativeDualPathSuperFluxSfmDirect(
                currMagDirect, prevMagDirect, numBins,
                impactStart, impactEnd, whooshStart, whooshEnd, maxFilterRadius, outDirect
            )
            if (status == 1) return true
            if (status == -5) return false
        }

        val radius = maxFilterRadius.coerceIn(0, 8)
        val imp0 = impactStart.coerceIn(0, numBins)
        val imp1 = impactEnd.coerceIn(0, numBins)
        var impactSf = 0.0f
        if (imp0 < imp1) {
            for (k in imp0 until imp1) {
                val lo = (k - radius).coerceAtLeast(0)
                val hi = (k + radius).coerceAtMost(numBins - 1)
                var refMax = 0.0f
                for (j in lo..hi) {
                    val s = sanitizeFlux(prevMagDirect.getFloat(j * 4))
                    if (s > refMax) refMax = s
                }
                val cur = sanitizeFlux(currMagDirect.getFloat(k * 4))
                val diff = cur - refMax
                if (diff > 0.0f) impactSf += diff
            }
        }

        val who0 = whooshStart.coerceIn(0, numBins)
        val who1 = whooshEnd.coerceIn(0, numBins)
        var whooshSf = 0.0f
        var whooshSfm = 0.0f
        if (who0 < who1) {
            val eps = 1e-10
            var logSum = 0.0
            var powSum = 0.0
            val count = (who1 - who0).toDouble()
            for (k in who0 until who1) {
                val lo = (k - radius).coerceAtLeast(0)
                val hi = (k + radius).coerceAtMost(numBins - 1)
                var refMax = 0.0f
                for (j in lo..hi) {
                    val s = sanitizeFlux(prevMagDirect.getFloat(j * 4))
                    if (s > refMax) refMax = s
                }
                val cur = sanitizeFlux(currMagDirect.getFloat(k * 4))
                val diff = cur - refMax
                if (diff > 0.0f) whooshSf += diff
                val pwr = cur.toDouble() * cur.toDouble()
                powSum += pwr
                logSum += ln(pwr + eps)
            }
            val arithMean = powSum / count
            if (arithMean > 1e-12) {
                val geomMean = exp(logSum / count)
                whooshSfm = (geomMean / (arithMean + eps)).toFloat().coerceIn(0.0f, 1.0f)
            }
        }

        val impOut = if (impactSf.isFinite()) {
            flushDenormal(impactSf)
        } else if (impactSf == Float.POSITIVE_INFINITY) {
            Float.MAX_VALUE
        } else {
            0.0f
        }
        val whoOut = if (whooshSf.isFinite()) {
            flushDenormal(whooshSf)
        } else if (whooshSf == Float.POSITIVE_INFINITY) {
            Float.MAX_VALUE
        } else {
            0.0f
        }
        val sfmWeight = ((whooshSfm - 0.08f) / 0.22f).coerceIn(0.0f, 1.0f)
        val gatedRaw = whoOut * sfmWeight
        val gatedWho = if (gatedRaw.isFinite()) flushDenormal(gatedRaw) else 0.0f

        outDirect.putFloat(SUPERFLUX_OUT_IMPACT_OFFSET, impOut)
        outDirect.putFloat(SUPERFLUX_OUT_WHOOSH_OFFSET, whoOut)
        outDirect.putFloat(SUPERFLUX_OUT_SFM_OFFSET, flushDenormal(whooshSfm))
        outDirect.putFloat(SUPERFLUX_OUT_GATED_WHOOSH_OFFSET, gatedWho)
        return true
    }

    private fun acquireFloatScratch(holder: ThreadLocal<FloatArray?>, minLen: Int): FloatArray {
        val existing = holder.get()
        if (existing != null && existing.size >= minLen) return existing
        val created = FloatArray(minLen)
        holder.set(created)
        return created
    }

    private fun acquireDoubleScratch(holder: ThreadLocal<DoubleArray?>, minLen: Int): DoubleArray {
        val existing = holder.get()
        if (existing != null && existing.size >= minLen) return existing
        val created = DoubleArray(minLen)
        holder.set(created)
        return created
    }

    private fun acquireDirectScratch(holder: ThreadLocal<ByteBuffer?>, minBytes: Int): ByteBuffer {
        var buf = holder.get()
        if (buf == null || buf.capacity() < minBytes) {
            buf = ByteBuffer.allocateDirect(minBytes).order(ByteOrder.LITTLE_ENDIAN)
            if (minBytes <= MAX_THREAD_LOCAL_LK_BYTES) {
                holder.set(buf)
            } else {
                holder.remove()
            }
        } else if (buf.capacity() > MAX_THREAD_LOCAL_LK_BYTES) {
            holder.remove()
        }
        return buf
    }

    private fun sampleBilinearU8(img: ByteArray, width: Int, height: Int, x: Float, y: Float): Float {
        val maxX = (width - 1).toFloat()
        val maxY = (height - 1).toFloat()
        val cx = x.coerceIn(0.0f, maxX)
        val cy = y.coerceIn(0.0f, maxY)
        val x0 = kotlin.math.floor(cx.toDouble()).toInt().coerceIn(0, width - 1)
        val y0 = kotlin.math.floor(cy.toDouble()).toInt().coerceIn(0, height - 1)
        val x1 = (x0 + 1).coerceAtMost(width - 1)
        val y1 = (y0 + 1).coerceAtMost(height - 1)
        val fx = (cx - x0.toFloat()).coerceIn(0.0f, 1.0f)
        val fy = (cy - y0.toFloat()).coerceIn(0.0f, 1.0f)

        val r0 = y0 * width
        val r1 = y1 * width
        val i00 = (img[r0 + x0].toInt() and 0xFF).toFloat()
        val i10 = (img[r0 + x1].toInt() and 0xFF).toFloat()
        val i01 = (img[r1 + x0].toInt() and 0xFF).toFloat()
        val i11 = (img[r1 + x1].toInt() and 0xFF).toFloat()

        val top = i00 + fx * (i10 - i00)
        val bot = i01 + fx * (i11 - i01)
        return top + fy * (bot - top)
    }

    /**
     * Zero-GC Sparse Lucas-Kanade 2D optical flow point tracker ([UI-15]).
     * Uses Rust JNI when `libjumpvex_core.so` is loaded, with an identical pure-JVM fallback.
     *
     * @return Number of successfully tracked points (`outStatus[i] == 1.0f`).
     */
    fun sparseLkTrack(
        prevY: ByteArray,
        currY: ByteArray,
        width: Int,
        height: Int,
        ptsXY: FloatArray,
        outXY: FloatArray,
        outStatus: FloatArray,
        winRadius: Int = SPARSE_LK_DEFAULT_WIN_RADIUS,
        maxIters: Int = SPARSE_LK_DEFAULT_MAX_ITERS
    ): Int {
        if (width < 3 || height < 3) return 0
        val frameLenLong = width.toLong() * height.toLong()
        if (frameLenLong <= 0L || frameLenLong > Int.MAX_VALUE.toLong()) return 0
        val frameLen = frameLenLong.toInt()
        if (prevY.size < frameLen || currY.size < frameLen) return 0
        val numPts = minOf(ptsXY.size / 2, outXY.size / 2, outStatus.size)
        if (numPts <= 0) return 0

        val effR = if (winRadius <= 0) SPARSE_LK_DEFAULT_WIN_RADIUS else winRadius.coerceAtMost(SPARSE_LK_MAX_WIN_RADIUS)
        val effIters = if (maxIters <= 0) SPARSE_LK_DEFAULT_MAX_ITERS else maxIters.coerceAtMost(SPARSE_LK_MAX_ITERS)

        if (isNativeLoaded.get()) {
            val prevBuf = acquireDirectScratch(lkPrevYDirect, frameLen)
            val currBuf = acquireDirectScratch(lkCurrYDirect, frameLen)
            val xyBytes = numPts * 8
            val statusBytes = numPts * 4
            val ptsBuf = acquireDirectScratch(lkPtsDirect, xyBytes)
            val outXYBuf = acquireDirectScratch(lkOutXYDirect, xyBytes)
            val outStatusBuf = acquireDirectScratch(lkOutStatusDirect, statusBytes)

            prevBuf.clear()
            prevBuf.put(prevY, 0, frameLen)
            currBuf.clear()
            currBuf.put(currY, 0, frameLen)
            for (i in 0 until numPts) {
                ptsBuf.putFloat(i * 8, ptsXY[2 * i])
                ptsBuf.putFloat(i * 8 + 4, ptsXY[2 * i + 1])
            }
            val nativeRes = nativeSparseLkTrack(
                prevBuf, currBuf, width, height,
                ptsBuf, outXYBuf, outStatusBuf,
                numPts, effR, effIters
            )
            if (nativeRes >= 0) {
                for (i in 0 until numPts) {
                    outXY[2 * i] = outXYBuf.getFloat(i * 8)
                    outXY[2 * i + 1] = outXYBuf.getFloat(i * 8 + 4)
                    outStatus[i] = outStatusBuf.getFloat(i * 4)
                }
                return nativeRes
            }
        }

        // Pure-JVM reference implementation matching Rust `sparse_lk_track_points`
        val margin = (effR + 1).toFloat()
        val maxX = (width - 1).toFloat()
        val maxY = (height - 1).toFloat()
        if (maxX <= 2.0f * margin || maxY <= 2.0f * margin) {
            for (p in 0 until numPts) {
                val px = ptsXY[2 * p]
                val py = ptsXY[2 * p + 1]
                outXY[2 * p] = if (px.isFinite()) px else 0.0f
                outXY[2 * p + 1] = if (py.isFinite()) py else 0.0f
                outStatus[p] = 0.0f
            }
            return 0
        }

        val winSide = 2 * effR + 1
        val winArea = (winSide * winSide).toFloat()
        val maxDisp = effR.toFloat() * 3.0f + 4.0f
        val rF = effR.toFloat()
        var tracked = 0

        for (p in 0 until numPts) {
            val px = ptsXY[2 * p]
            val py = ptsXY[2 * p + 1]
            outXY[2 * p] = if (px.isFinite()) px else 0.0f
            outXY[2 * p + 1] = if (py.isFinite()) py else 0.0f
            outStatus[p] = 0.0f

            if (!px.isFinite() || !py.isFinite() ||
                px < margin || py < margin || px > maxX - margin || py > maxY - margin
            ) {
                continue
            }

            var gxx = 0.0f
            var gxy = 0.0f
            var gyy = 0.0f
            for (dy in -effR..effR) {
                val sy = py + dy.toFloat()
                for (dx in -effR..effR) {
                    val sx = px + dx.toFloat()
                    val ix = 0.5f * (
                        sampleBilinearU8(prevY, width, height, sx + 1.0f, sy) -
                            sampleBilinearU8(prevY, width, height, sx - 1.0f, sy)
                        )
                    val iy = 0.5f * (
                        sampleBilinearU8(prevY, width, height, sx, sy + 1.0f) -
                            sampleBilinearU8(prevY, width, height, sx, sy - 1.0f)
                        )
                    gxx += ix * ix
                    gxy += ix * iy
                    gyy += iy * iy
                }
            }

            val trace = gxx + gyy
            val det = gxx * gyy - gxy * gxy
            val diffDiag = gxx - gyy
            val disc = sqrt((diffDiag * diffDiag + 4.0f * gxy * gxy).coerceAtLeast(0.0f).toDouble()).toFloat()
            val minEig = 0.5f * (trace - disc)
            if (!det.isFinite() || det < 1e-3f || !minEig.isFinite() || (minEig / winArea) < 1.0f) {
                continue
            }

            var vx = 0.0f
            var vy = 0.0f
            var valid = true

            for (iter in 0 until effIters) {
                val cx = px + vx
                val cy = py + vy
                if (cx < rF || cy < rF || cx > maxX - rF || cy > maxY - rF) {
                    valid = false
                    break
                }
                var bx = 0.0f
                var by = 0.0f
                for (dy in -effR..effR) {
                    val sy = py + dy.toFloat()
                    val cyS = sy + vy
                    for (dx in -effR..effR) {
                        val sx = px + dx.toFloat()
                        val iPrev = sampleBilinearU8(prevY, width, height, sx, sy)
                        val ix = 0.5f * (
                            sampleBilinearU8(prevY, width, height, sx + 1.0f, sy) -
                                sampleBilinearU8(prevY, width, height, sx - 1.0f, sy)
                            )
                        val iy = 0.5f * (
                            sampleBilinearU8(prevY, width, height, sx, sy + 1.0f) -
                                sampleBilinearU8(prevY, width, height, sx, sy - 1.0f)
                            )
                        val iCurr = sampleBilinearU8(currY, width, height, sx + vx, cyS)
                        val it = iCurr - iPrev
                        bx += ix * it
                        by += iy * it
                    }
                }
                val dvx = -(gyy * bx - gxy * by) / det
                val dvy = -(-gxy * bx + gxx * by) / det
                if (!dvx.isFinite() || !dvy.isFinite()) {
                    valid = false
                    break
                }
                vx += dvx
                vy += dvy
                if (abs(vx) > maxDisp || abs(vy) > maxDisp) {
                    valid = false
                    break
                }
                if (dvx * dvx + dvy * dvy < 1e-4f) {
                    break
                }
            }

            val nx = px + vx
            val ny = py + vy
            if (valid && nx.isFinite() && ny.isFinite() &&
                nx >= rF && nx <= maxX - rF && ny >= rF && ny <= maxY - rF
            ) {
                var sad = 0.0f
                for (dy in -effR..effR) {
                    val sy = py + dy.toFloat()
                    val cyS = ny + dy.toFloat()
                    for (dx in -effR..effR) {
                        val sx = px + dx.toFloat()
                        val cxS = nx + dx.toFloat()
                        val iPrev = sampleBilinearU8(prevY, width, height, sx, sy)
                        val iCurr = sampleBilinearU8(currY, width, height, cxS, cyS)
                        sad += abs(iCurr - iPrev)
                    }
                }
                if ((sad / winArea) <= 45.0f) {
                    outXY[2 * p] = flushDenormal(nx)
                    outXY[2 * p + 1] = flushDenormal(ny)
                    outStatus[p] = 1.0f
                    tracked++
                }
            }
        }
        return tracked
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

    @JvmStatic
    private external fun nativeEvalOpticalRoiRadon3FrameDirect(
        currBuf: ByteBuffer,
        prevBuf: ByteBuffer,
        prev2Buf: ByteBuffer,
        bgMaskBuf: ByteBuffer,
        stateBuf: ByteBuffer,
        width: Int,
        height: Int,
        learnStaticMask: Boolean,
        use3Frame: Boolean,
        dtMs: Float
    ): Int

    @JvmStatic
    private external fun nativeRopePhaseKalmanStepDirect(
        stateBuf: ByteBuffer,
        dtSec: Float,
        hasBottomHit: Boolean,
        measurementNoiseVar: Float,
        initialRpm: Float
    ): Int

    @JvmStatic
    private external fun nativeYuv420ToYAndArgbDirect(
        yBuf: ByteBuffer,
        uBuf: ByteBuffer,
        vBuf: ByteBuffer,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        width: Int,
        height: Int,
        outYBuf: ByteBuffer,
        outArgbBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeDualPathSuperFluxSfmDirect(
        currMagBuf: ByteBuffer,
        prevMagBuf: ByteBuffer,
        numBins: Int,
        impactStart: Int,
        impactEnd: Int,
        whooshStart: Int,
        whooshEnd: Int,
        maxFilterRadius: Int,
        outBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeSparseLkTrack(
        prevYBuf: ByteBuffer,
        currYBuf: ByteBuffer,
        width: Int,
        height: Int,
        ptsXYBuf: ByteBuffer,
        outXYBuf: ByteBuffer,
        outStatusBuf: ByteBuffer,
        numPoints: Int,
        winRadius: Int,
        maxIters: Int
    ): Int

    /**
     * Single-source frame-length weighted Studio `clip_gate_prob` aggregator (`lib.rs::aggregate_chunk_gate_prob`).
     */
    fun aggregateChunkGateProb(weightedSum: Double, weightTotal: Long): Float? {
        if (weightTotal <= 0L || !weightedSum.isFinite()) return null
        if (isNativeLoaded.get()) {
            val res = nativeAggregateChunkGateProb(weightedSum, weightTotal)
            return if (res.isFinite()) res.coerceIn(0f, 1f) else null
        }
        val avg = (weightedSum / weightTotal.toDouble()).toFloat()
        return if (avg.isFinite()) avg.coerceIn(0f, 1f) else null
    }

    /**
     * Single-source Top-K fractional mean pooling for Referee 2 Eyes (`lib.rs::top_k_mean_prob`).
     */
    fun topKMeanProb(
        values: FloatArray,
        topKFrac: Float = 0.35f,
        minK: Int = 2
    ): Float? {
        if (values.isEmpty()) return null
        if (isNativeLoaded.get() && values.size <= MINIVAR_POOL_STACK_CAP) {
            val buf = miniVarPoolDirect.get()!!
            for (i in values.indices) {
                buf.putFloat(i * 4, values[i])
            }
            val res = nativeTopKMeanProbDirect(buf, values.size, topKFrac, minK.coerceAtLeast(1))
            return if (res.isFinite()) res.coerceIn(0f, 1f) else null
        }
        val valid = values.filter { it.isFinite() }.map { it.coerceIn(0f, 1f) }.sortedDescending()
        if (valid.isEmpty()) return null
        val frac = if (topKFrac.isFinite()) topKFrac.coerceIn(0.01f, 1f) else 0.35f
        val ceilK = kotlin.math.ceil(valid.size * frac.toDouble()).toInt()
        val k = kotlin.math.max(1, kotlin.math.min(valid.size, kotlin.math.max(minK.coerceAtLeast(1), ceilK)))
        var sum = 0.0
        for (i in 0 until k) {
            sum += valid[i]
        }
        return (sum / k.toDouble()).toFloat().coerceIn(0f, 1f)
    }

    /**
     * Single-source 1/6-trimmed mean pooling for Referee 3 Ears (`lib.rs::trimmed_mean_prob`).
     */
    fun trimmedMeanProb(values: FloatArray): Float? {
        if (values.isEmpty()) return null
        if (isNativeLoaded.get() && values.size <= MINIVAR_POOL_STACK_CAP) {
            val buf = miniVarPoolDirect.get()!!
            for (i in values.indices) {
                buf.putFloat(i * 4, values[i])
            }
            val res = nativeTrimmedMeanProbDirect(buf, values.size)
            return if (res.isFinite()) res.coerceIn(0f, 1f) else null
        }
        val valid = values.filter { it.isFinite() }.map { it.coerceIn(0f, 1f) }.sorted()
        if (valid.isEmpty()) return null
        if (valid.size <= 3) return valid.average().toFloat().coerceIn(0f, 1f)
        val trim = kotlin.math.max(1, valid.size / 6)
        val sub = valid.subList(trim, (valid.size - trim).coerceAtLeast(trim + 1))
        return sub.average().toFloat().coerceIn(0f, 1f)
    }

    /**
     * Single-source Mini-VAR Dual-Veto Decision Gate (`lib.rs::evaluate_mini_var_gate`).
     */
    fun evaluateMiniVarGate(
        poseProb: Float,
        handleProb: Float?,
        eyeScaleConfidence: Float,
        whipProb: Float?,
        audioConfidence: Float,
        globalGateProb: Float?,
        miniVarEnabled: Boolean,
        ropelessVetoThreshold: Float,
        minEyeScaleConfidence: Float,
        maxEarsForVeto: Float,
        strongEyesOverrideThreshold: Float,
        strongEyesOverrideMinScale: Float,
        studioGlobalGateThreshold: Float,
        strongEyesPositiveShield: Float,
        strongEyesPositiveShieldMinScale: Float,
        strongEyesPositiveShieldMinGate: Float
    ): MiniVarGateResult {
        if (isNativeLoaded.get()) {
            val pBuf = miniVarParamsDirect.get()!!
            val oBuf = miniVarOutDirect.get()!!
            pBuf.putFloat(0 * 4, poseProb)
            pBuf.putFloat(1 * 4, handleProb ?: Float.NaN)
            pBuf.putFloat(2 * 4, eyeScaleConfidence)
            pBuf.putFloat(3 * 4, whipProb ?: Float.NaN)
            pBuf.putFloat(4 * 4, audioConfidence)
            pBuf.putFloat(5 * 4, globalGateProb ?: Float.NaN)
            pBuf.putFloat(6 * 4, ropelessVetoThreshold)
            pBuf.putFloat(7 * 4, minEyeScaleConfidence)
            pBuf.putFloat(8 * 4, maxEarsForVeto)
            pBuf.putFloat(9 * 4, strongEyesOverrideThreshold)
            pBuf.putFloat(10 * 4, strongEyesOverrideMinScale)
            pBuf.putFloat(11 * 4, studioGlobalGateThreshold)
            pBuf.putFloat(12 * 4, strongEyesPositiveShield)
            pBuf.putFloat(13 * 4, strongEyesPositiveShieldMinScale)
            pBuf.putFloat(14 * 4, strongEyesPositiveShieldMinGate)
            pBuf.putFloat(15 * 4, 0f)
            val rc = nativeEvaluateMiniVarGateDirect(pBuf, miniVarEnabled, oBuf)
            if (rc >= 0) {
                return MiniVarGateResult(
                    statusCode = oBuf.getFloat(0 * 4).toInt(),
                    reasonCode = oBuf.getFloat(1 * 4).toInt(),
                    activeRefs = oBuf.getFloat(2 * 4).toInt(),
                    ropelessVeto = oBuf.getFloat(3 * 4) > 0.5f,
                    globalGateVeto = oBuf.getFloat(4 * 4) > 0.5f,
                    eyesVeto = oBuf.getFloat(5 * 4) > 0.5f,
                    eyesClearRopeless = oBuf.getFloat(6 * 4) > 0.5f,
                    earsAgreeOrUnavail = oBuf.getFloat(7 * 4) > 0.5f,
                    strongEyesOverride = oBuf.getFloat(8 * 4) > 0.5f,
                    strongEyesPositiveShield = oBuf.getFloat(9 * 4) > 0.5f,
                    fusedRaw = oBuf.getFloat(10 * 4),
                    fusedFinal = oBuf.getFloat(11 * 4),
                    wPose = oBuf.getFloat(12 * 4),
                    wEyes = oBuf.getFloat(13 * 4),
                    wEars = oBuf.getFloat(14 * 4),
                    totalW = oBuf.getFloat(15 * 4)
                )
            }
        }
        // Pure-Kotlin JVM fallback mirroring lib.rs::evaluate_mini_var_gate bit-for-bit
        val pPose = if (poseProb.isFinite()) poseProb.coerceIn(0f, 1f) else 0.5f
        val validGate = globalGateProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f)
        val globalGateVeto = validGate != null && validGate < studioGlobalGateThreshold
        val hasEyes = handleProb != null && handleProb.isFinite()
        val cEyes = if (eyeScaleConfidence.isFinite()) eyeScaleConfidence.coerceIn(0f, 1f) else 0f
        val cEars = if (audioConfidence.isFinite()) audioConfidence.coerceIn(0f, 1f) else 0f
        val hasAudibleEars = whipProb != null && whipProb.isFinite() && cEars > 0.05f
        val activeRefs = 1 + (if (hasEyes) 1 else 0) + (if (hasAudibleEars) 1 else 0)

        if (!miniVarEnabled || (!hasEyes && !hasAudibleEars)) {
            val earlyStatus = if (globalGateVeto) MINIVAR_STATUS_ROPELESS_VETO else MINIVAR_STATUS_POSE_ONLY
            val earlyFused = if (globalGateVeto) kotlin.math.min(pPose, validGate!!) else pPose
            val earlyReason = if (globalGateVeto) MINIVAR_REASON_GLOBAL_GATE_VETO else MINIVAR_REASON_NONE
            return MiniVarGateResult(
                statusCode = earlyStatus,
                reasonCode = earlyReason,
                activeRefs = 1,
                ropelessVeto = globalGateVeto,
                globalGateVeto = globalGateVeto,
                eyesVeto = false,
                eyesClearRopeless = false,
                earsAgreeOrUnavail = true,
                strongEyesOverride = false,
                strongEyesPositiveShield = false,
                fusedRaw = pPose,
                fusedFinal = earlyFused,
                wPose = 0.45f,
                wEyes = 0f,
                wEars = 0f,
                totalW = 0.45f
            )
        }

        val pEyes = if (hasEyes) handleProb!!.coerceIn(0f, 1f) else 0.5f
        val pEars = if (hasAudibleEars) whipProb!!.coerceIn(0f, 1f) else 0.5f
        val wPose = 0.45f
        val wEyes = if (hasEyes) 0.35f * kotlin.math.max(0.20f, cEyes) else 0f
        val wEars = if (hasAudibleEars) 0.20f * cEars else 0f
        val totalW = kotlin.math.max(1e-5f, wPose + wEyes + wEars)
        val fused = ((wPose * pPose + wEyes * pEyes + wEars * pEars) / totalW).coerceIn(0f, 1f)

        val eyesClearRopeless = hasEyes &&
            pEyes <= ropelessVetoThreshold &&
            cEyes >= minEyeScaleConfidence
        val earsAgreeOrUnavail = !hasAudibleEars || pEars <= maxEarsForVeto
        val strongEyesOverride = hasEyes &&
            pEyes <= strongEyesOverrideThreshold &&
            cEyes >= strongEyesOverrideMinScale
        val eyesVeto = eyesClearRopeless && (earsAgreeOrUnavail || strongEyesOverride)
        val strongEyesPositiveShield = hasEyes &&
            pEyes >= strongEyesPositiveShield &&
            cEyes >= strongEyesPositiveShieldMinScale &&
            validGate != null &&
            validGate >= strongEyesPositiveShieldMinGate
        val effectiveGlobalGateVeto = globalGateVeto && !strongEyesPositiveShield
        val triggerVeto = effectiveGlobalGateVeto || eyesVeto

        val statusCode = if (triggerVeto) MINIVAR_STATUS_ROPELESS_VETO else MINIVAR_STATUS_VERIFIED
        val reasonCode = if (triggerVeto) {
            when {
                effectiveGlobalGateVeto && eyesVeto -> MINIVAR_REASON_DUAL_VETO
                effectiveGlobalGateVeto -> MINIVAR_REASON_GLOBAL_GATE_VETO
                hasAudibleEars && !earsAgreeOrUnavail && strongEyesOverride -> MINIVAR_REASON_EYES_STRONG_OVERRIDE
                hasAudibleEars -> MINIVAR_REASON_EYES_EARS_VETO
                else -> MINIVAR_REASON_EYES_ONLY_VETO
            }
        } else {
            MINIVAR_REASON_NONE
        }
        val finalFused = if (effectiveGlobalGateVeto) kotlin.math.min(fused, validGate!!) else fused
        return MiniVarGateResult(
            statusCode = statusCode,
            reasonCode = reasonCode,
            activeRefs = activeRefs,
            ropelessVeto = triggerVeto,
            globalGateVeto = effectiveGlobalGateVeto,
            eyesVeto = eyesVeto,
            eyesClearRopeless = eyesClearRopeless,
            earsAgreeOrUnavail = earsAgreeOrUnavail,
            strongEyesOverride = strongEyesOverride,
            strongEyesPositiveShield = strongEyesPositiveShield,
            fusedRaw = fused,
            fusedFinal = finalFused,
            wPose = wPose,
            wEyes = wEyes,
            wEars = wEars,
            totalW = totalW
        )
    }

    @JvmStatic
    private external fun nativeAggregateChunkGateProb(
        weightedSum: Double,
        weightTotal: Long
    ): Float

    @JvmStatic
    private external fun nativeTopKMeanProbDirect(
        valuesBuf: ByteBuffer,
        count: Int,
        topKFrac: Float,
        minK: Int
    ): Float

    @JvmStatic
    private external fun nativeTrimmedMeanProbDirect(
        valuesBuf: ByteBuffer,
        count: Int
    ): Float

    // =========================================================================
    // Wave 2: Unified Radix-2 FFT, Ref3 Ears 64-Mel STFT & Ref2 Eyes Geometry
    // =========================================================================

    private const val REF3_AUDIO_SR = 16000
    private const val REF3_N_FFT = 512
    private const val REF3_HOP = 256
    private const val REF3_N_MELS = 64
    private const val REF3_SPEC_TIME_BINS = 64
    private const val REF3_SPEC_LEN = 2 * REF3_N_MELS * REF3_SPEC_TIME_BINS

    private const val REF3_HPF_B0 = 0.9834772f
    private const val REF3_HPF_B1 = -1.9669544f
    private const val REF3_HPF_B2 = 0.9834772f
    private const val REF3_HPF_A1 = -1.9666814f
    private const val REF3_HPF_A2 = 0.9672274f

    private val REF3_HANN_512 = FloatArray(REF3_N_FFT) { i ->
        (0.5 * (1.0 - cos(2.0 * PI * i / (REF3_N_FFT - 1)))).toFloat()
    }

    private val REF3_MEL_FILTERBANK: Array<FloatArray> by lazy {
        val nBins = REF3_N_FFT / 2 + 1
        val nyq = REF3_AUDIO_SR * 0.5
        val melLow = 2595.0 * ln(1.0 + 60.0 / 700.0) / ln(10.0)
        val melHigh = 2595.0 * ln(1.0 + nyq / 700.0) / ln(10.0)
        val hzPts = DoubleArray(REF3_N_MELS + 2) { m ->
            val mel = melLow + (melHigh - melLow) * m / (REF3_N_MELS + 1)
            700.0 * (10.0.pow(mel / 2595.0) - 1.0)
        }
        Array(REF3_N_MELS) { m ->
            val fL = hzPts[m]
            val fC = hzPts[m + 1]
            val fR = hzPts[m + 2]
            val denomL = max(1e-6, fC - fL)
            val denomR = max(1e-6, fR - fC)
            FloatArray(nBins) { k ->
                val freq = nyq * k / (nBins - 1)
                val up = (freq - fL) / denomL
                val down = (fR - freq) / denomR
                max(0.0, min(up, down)).toFloat()
            }
        }
    }

    private val fftReScratch = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val fftImScratch = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val ref3PcmScratch = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(32768 * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val ref3SpecScratch = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(REF3_SPEC_LEN * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val ref2RoiScratch = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(65536 * 4).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val ref2OutRgbScratch = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(96 * 96 * 3).order(ByteOrder.LITTLE_ENDIAN)
    }

    private class Ref3FallbackScratch {
        val hpf = FloatArray(32768)
        val rawMel = FloatArray(REF3_N_MELS * 256)
        val rawFlux = FloatArray(REF3_N_MELS * 256)
        val reBuf = FloatArray(REF3_N_FFT)
        val imBuf = FloatArray(REF3_N_FFT)
        val powerSpec = FloatArray(REF3_N_FFT / 2 + 1)
        val ch0 = FloatArray(REF3_N_MELS * REF3_SPEC_TIME_BINS)
        val ch1 = FloatArray(REF3_N_MELS * REF3_SPEC_TIME_BINS)
    }

    private val ref3FallbackScratch = ThreadLocal.withInitial { Ref3FallbackScratch() }

    /**
     * Unified in-place Radix-2 FFT backed by Rust `fft_radix2_in_place` (JNI fast-path)
     * with exact pure-Kotlin fallback for JVM unit tests.
     */
    fun fftRadix2InPlace(re: FloatArray, im: FloatArray) {
        val n = re.size
        if (n < 2 || n != im.size || (n and (n - 1)) != 0) return
        if (isNativeLoaded.get() && n <= 4096) {
            val reBuf = fftReScratch.get()
            val imBuf = fftImScratch.get()
            if (reBuf != null && imBuf != null && reBuf.capacity() >= n * 4 && imBuf.capacity() >= n * 4) {
                for (i in 0 until n) {
                    reBuf.putFloat(i * 4, re[i])
                    imBuf.putFloat(i * 4, im[i])
                }
                if (nativeFftRadix2InPlaceDirect(reBuf, imBuf, n) == n) {
                    for (i in 0 until n) {
                        re[i] = reBuf.getFloat(i * 4)
                        im[i] = imBuf.getFloat(i * 4)
                    }
                    return
                }
            }
        }
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wLenRe = cos(ang).toFloat()
            val wLenIm = sin(ang).toFloat()
            val half = len shr 1
            var i = 0
            while (i < n) {
                var wRe = 1f
                var wIm = 0f
                for (k in 0 until half) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + half] * wRe - im[i + k + half] * wIm
                    val vIm = re[i + k + half] * wIm + im[i + k + half] * wRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + half] = uRe - vRe
                    im[i + k + half] = uIm - vIm
                    val nextWRe = wRe * wLenRe - wIm * wLenIm
                    wIm = wRe * wLenIm + wIm * wLenRe
                    wRe = nextWRe
                }
                i += len
            }
            len = len shl 1
        }
    }

    /**
     * Computes Ref3 Ears `[2, 64, 64]` (Log-Mel + Temporal Flux) spectrogram backed by Rust
     * `compute_ref3_log_mel_2ch` with exact pure-Kotlin fallback for JVM unit tests.
     */
    fun computeRef3LogMel2ChInto(
        pcm: FloatArray,
        offset: Int,
        length: Int,
        out: FloatArray
    ) {
        if (out.size < REF3_SPEC_LEN) return
        java.util.Arrays.fill(out, 0, REF3_SPEC_LEN, 0f)
        if (offset < 0 || offset >= pcm.size || length <= 0) return
        val safeLen = min(length, pcm.size - offset).coerceAtMost(32768)
        if (safeLen <= 0) return

        if (isNativeLoaded.get()) {
            val pcmBuf = ref3PcmScratch.get()
            val outBuf = ref3SpecScratch.get()
            if (pcmBuf != null && outBuf != null && pcmBuf.capacity() >= safeLen * 4) {
                for (i in 0 until safeLen) {
                    pcmBuf.putFloat(i * 4, pcm[offset + i])
                }
                val rc = nativeComputeRef3LogMel2ChDirect(pcmBuf, safeLen, true, outBuf)
                if (rc >= 0f) {
                    for (i in 0 until REF3_SPEC_LEN) {
                        out[i] = outBuf.getFloat(i * 4)
                    }
                    return
                }
            }
        }

        // Pure-Kotlin Zero-GC JVM fallback (identical math to Rust `compute_ref3_log_mel_2ch`)
        val sc = ref3FallbackScratch.get() ?: return
        val hpf = sc.hpf
        var z1 = 0f
        var z2 = 0f
        for (i in 0 until safeLen) {
            val raw = pcm[offset + i]
            val x = if (raw.isFinite()) raw.coerceIn(-1f, 1f) else 0f
            val y = REF3_HPF_B0 * x + z1
            z1 = REF3_HPF_B1 * x - REF3_HPF_A1 * y + z2
            z2 = REF3_HPF_B2 * x - REF3_HPF_A2 * y
            hpf[i] = y
        }

        val rawFrames = max(1, (safeLen - REF3_N_FFT) / REF3_HOP + 1).coerceAtMost(256)
        val nBins = REF3_N_FFT / 2 + 1
        val rawMel = sc.rawMel
        val reBuf = sc.reBuf
        val imBuf = sc.imBuf
        val powerSpec = sc.powerSpec
        val invNfft = 1f / REF3_N_FFT.toFloat()

        for (t in 0 until rawFrames) {
            val base = t * REF3_HOP
            for (i in 0 until REF3_N_FFT) {
                val sample = if (base + i < safeLen) hpf[base + i] else 0f
                reBuf[i] = sample * REF3_HANN_512[i]
                imBuf[i] = 0f
            }
            fftRadix2InPlace(reBuf, imBuf)
            for (k in 0 until nBins) {
                val r = reBuf[k] * invNfft
                val im = imBuf[k] * invNfft
                powerSpec[k] = r * r + im * im
            }
            for (m in 0 until REF3_N_MELS) {
                val fbRow = REF3_MEL_FILTERBANK[m]
                var melPower = 0f
                for (k in 0 until nBins) {
                    val w = fbRow[k]
                    if (w > 0f) melPower += w * powerSpec[k]
                }
                rawMel[m * rawFrames + t] = ln(1f + 1000f * max(0f, melPower))
            }
        }

        val rawFlux = sc.rawFlux
        for (m in 0 until REF3_N_MELS) {
            val mOff = m * rawFrames
            rawFlux[mOff] = 0f
            for (t in 1 until rawFrames) {
                rawFlux[mOff + t] = max(0f, rawMel[mOff + t] - rawMel[mOff + t - 1])
            }
        }

        val activeTime = min(REF3_SPEC_TIME_BINS, rawFrames)
        val activeCount = REF3_N_MELS * activeTime
        val ch0 = sc.ch0
        val ch1 = sc.ch1
        if (rawFrames > REF3_SPEC_TIME_BINS) {
            val scale = (rawFrames - 1).toFloat() / (REF3_SPEC_TIME_BINS - 1).toFloat()
            for (m in 0 until REF3_N_MELS) {
                val srcOff = m * rawFrames
                val dstOff = m * REF3_SPEC_TIME_BINS
                for (t in 0 until REF3_SPEC_TIME_BINS) {
                    val pos = t * scale
                    val lo = pos.toInt().coerceIn(0, rawFrames - 1)
                    val hi = (lo + 1).coerceAtMost(rawFrames - 1)
                    val frac = pos - lo
                    val invFrac = 1f - frac
                    ch0[dstOff + t] = rawMel[srcOff + lo] * invFrac + rawMel[srcOff + hi] * frac
                    ch1[dstOff + t] = rawFlux[srcOff + lo] * invFrac + rawFlux[srcOff + hi] * frac
                }
            }
        } else {
            for (m in 0 until REF3_N_MELS) {
                val off = m * activeTime
                System.arraycopy(rawMel, off, ch0, off, activeTime)
                System.arraycopy(rawFlux, off, ch1, off, activeTime)
            }
        }

        var sum0 = 0.0
        var sum1 = 0.0
        for (i in 0 until activeCount) {
            sum0 += ch0[i]
            sum1 += ch1[i]
        }
        val mean0 = (sum0 / activeCount.coerceAtLeast(1)).toFloat()
        val mean1 = (sum1 / activeCount.coerceAtLeast(1)).toFloat()
        var var0 = 0.0
        var var1 = 0.0
        for (i in 0 until activeCount) {
            val d0 = ch0[i] - mean0
            val d1 = ch1[i] - mean1
            var0 += d0 * d0
            var1 += d1 * d1
        }
        val denom0 = sqrt(var0 / activeCount.coerceAtLeast(1)).toFloat() + 1e-5f
        val denom1 = sqrt(var1 / activeCount.coerceAtLeast(1)).toFloat() + 1e-5f

        val plane = REF3_N_MELS * REF3_SPEC_TIME_BINS
        for (m in 0 until REF3_N_MELS) {
            val srcOff = m * activeTime
            val dstOff = m * REF3_SPEC_TIME_BINS
            for (t in 0 until activeTime) {
                val v0 = (ch0[srcOff + t] - mean0) / denom0
                val v1 = (ch1[srcOff + t] - mean1) / denom1
                out[dstOff + t] = if (v0.isFinite()) v0 else 0f
                out[plane + dstOff + t] = if (v1.isFinite()) v1 else 0f
            }
        }
    }

    fun computeEyeScaleConfidence(torsoPx: Float, frameHeightPx: Float): Float {
        if (isNativeLoaded.get()) {
            return nativeComputeEyeScaleConfidence(torsoPx, frameHeightPx, -1, 0f)
        }
        if (!torsoPx.isFinite() || !frameHeightPx.isFinite() || frameHeightPx <= 0f || torsoPx <= 0f) {
            return 0f
        }
        val refScale = (frameHeightPx / 720f).coerceIn(0.25f, 3.0f)
        val normTorsoPx = torsoPx / refScale
        return ((normTorsoPx - 48f) / 140f).coerceIn(0f, 1f)
    }

    fun computeResolutionAwareEyeScaleConfidence(
        torsoPx: Float,
        frameHeightPx: Float,
        rawBitmapMinDimPx: Int,
        rawCropSidePx: Float
    ): Float {
        if (isNativeLoaded.get()) {
            return nativeComputeEyeScaleConfidence(
                torsoPx,
                frameHeightPx,
                rawBitmapMinDimPx.coerceAtLeast(0),
                rawCropSidePx
            )
        }
        val geomConf = computeEyeScaleConfidence(torsoPx, frameHeightPx)
        if (geomConf <= 0f || !rawCropSidePx.isFinite() || rawBitmapMinDimPx <= 0) return 0f
        val cropClarity = (rawCropSidePx / 64f).coerceIn(0.35f, 1.0f)
        val scaled = (geomConf * cropClarity).coerceIn(0f, 1f)
        return if (rawBitmapMinDimPx < 360) min(scaled, 0.36f) else scaled
    }

    /**
     * Bilinear rotation-aware ARGB ROI -> CHW `[3, outSize, outSize]` uint8 RGB patch extractor
     * backed by Rust `crop_square_rgb_u8_from_argb` with exact pure-Kotlin fallback.
     */
    fun cropSquareRgbU8FromArgb(
        roiPixels: IntArray,
        roiW: Int,
        roiH: Int,
        minX: Int,
        minY: Int,
        cx: Float,
        cy: Float,
        sidePx: Float,
        outSize: Int,
        rotationDegrees: Int
    ): ByteArray? {
        if (!cx.isFinite() || !cy.isFinite() || !sidePx.isFinite() || sidePx <= 0f) return null
        if (roiW <= 0 || roiH <= 0 || outSize <= 0 || outSize > 512) return null
        val roiCountLong = roiW.toLong() * roiH.toLong()
        if (roiCountLong <= 0L || roiCountLong > 4_194_304L || roiPixels.size.toLong() < roiCountLong) return null
        val roiCount = roiCountLong.toInt()
        val plane = outSize * outSize
        val outBytes = 3 * plane

        if (isNativeLoaded.get() && outSize <= 96 && roiCount <= 65536) {
            val roiBuf = ref2RoiScratch.get()
            val outBuf = ref2OutRgbScratch.get()
            if (roiBuf != null && outBuf != null && roiBuf.capacity() >= roiCount * 4 && outBuf.capacity() >= outBytes) {
                for (i in 0 until roiCount) {
                    roiBuf.putInt(i * 4, roiPixels[i])
                }
                val written = nativeCropSquareRgbU8Direct(
                    roiBuf,
                    roiW,
                    roiH,
                    minX,
                    minY,
                    cx,
                    cy,
                    sidePx,
                    outSize,
                    rotationDegrees,
                    outBuf
                )
                if (written == outBytes) {
                    val out = ByteArray(outBytes)
                    outBuf.position(0)
                    outBuf.get(out, 0, outBytes)
                    return out
                }
            }
        }

        val rot = ((rotationDegrees % 360) + 360) % 360
        val maxRoiX = (roiW - 1).toFloat()
        val maxRoiY = (roiH - 1).toFloat()
        val invOut = 1f / outSize.toFloat()
        val out = ByteArray(outBytes)
        for (oy in 0 until outSize) {
            val v = ((oy + 0.5f) * invOut - 0.5f) * sidePx
            val dstRow = oy * outSize
            for (ox in 0 until outSize) {
                val u = ((ox + 0.5f) * invOut - 0.5f) * sidePx
                val rawSampleX: Float
                val rawSampleY: Float
                when (rot) {
                    90 -> {
                        rawSampleX = cx + v
                        rawSampleY = cy - u
                    }
                    180 -> {
                        rawSampleX = cx - u
                        rawSampleY = cy - v
                    }
                    270 -> {
                        rawSampleX = cx - v
                        rawSampleY = cy + u
                    }
                    else -> {
                        rawSampleX = cx + u
                        rawSampleY = cy + v
                    }
                }
                val fx = (rawSampleX - minX).coerceIn(0f, maxRoiX)
                val fy = (rawSampleY - minY).coerceIn(0f, maxRoiY)
                val ix0 = fx.toInt()
                val iy0 = fy.toInt()
                val ix1 = min(ix0 + 1, roiW - 1)
                val iy1 = min(iy0 + 1, roiH - 1)
                val wx = fx - ix0
                val wy = fy - iy0
                val w00 = (1f - wx) * (1f - wy)
                val w10 = wx * (1f - wy)
                val w01 = (1f - wx) * wy
                val w11 = wx * wy

                val row0 = iy0 * roiW
                val row1 = iy1 * roiW
                val p00 = roiPixels[row0 + ix0]
                val p10 = roiPixels[row0 + ix1]
                val p01 = roiPixels[row1 + ix0]
                val p11 = roiPixels[row1 + ix1]

                val r = (((p00 ushr 16) and 0xFF) * w00 + ((p10 ushr 16) and 0xFF) * w10 +
                    ((p01 ushr 16) and 0xFF) * w01 + ((p11 ushr 16) and 0xFF) * w11).roundToInt().coerceIn(0, 255)
                val g = (((p00 ushr 8) and 0xFF) * w00 + ((p10 ushr 8) and 0xFF) * w10 +
                    ((p01 ushr 8) and 0xFF) * w01 + ((p11 ushr 8) and 0xFF) * w11).roundToInt().coerceIn(0, 255)
                val b = ((p00 and 0xFF) * w00 + (p10 and 0xFF) * w10 +
                    (p01 and 0xFF) * w01 + (p11 and 0xFF) * w11).roundToInt().coerceIn(0, 255)

                val idx = dstRow + ox
                out[idx] = r.toByte()
                out[plane + idx] = g.toByte()
                out[2 * plane + idx] = b.toByte()
            }
        }
        return out
    }

    @JvmStatic
    private external fun nativeEvaluateMiniVarGateDirect(
        paramsBuf: ByteBuffer,
        miniVarEnabled: Boolean,
        outBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeFftRadix2InPlaceDirect(
        reBuf: ByteBuffer,
        imBuf: ByteBuffer,
        n: Int
    ): Int

    @JvmStatic
    private external fun nativeComputeRef3LogMel2ChDirect(
        pcmBuf: ByteBuffer,
        length: Int,
        applyHpf: Boolean,
        outSpecBuf: ByteBuffer
    ): Float

    @JvmStatic
    private external fun nativeComputeEyeScaleConfidence(
        torsoPx: Float,
        frameHeightPx: Float,
        rawBitmapMinDimPx: Int,
        rawCropSidePx: Float
    ): Float

    // =========================================================================
    // Wave 3A: Android 30-60 FPS Hot-Loop Bridges (SimCC, Catmull-Rom 6ch, One-Euro Pose)
    // =========================================================================

    private const val SIMCC_DEFAULT_TEMP = 1.0f
    private const val CATMULL_CENTRIPETAL_DIST_EPS = 1e-4f
    private const val ONE_EURO_DENORMAL_FLOOR = 1e-12f

    private fun simccSigmoidJvm(x: Float): Float {
        if (!x.isFinite()) return 0f
        val clamped = x.coerceIn(-20f, 20f).toDouble()
        return (1.0 / (1.0 + exp(-clamped))).toFloat()
    }

    /**
     * Decodes 1D SimCC X and Y logit vectors into flat `[x0, y0, conf0, ...]` in `outXyc`.
     * Routes through Rust JNI when loaded, with exact Zero-GC JVM fallback for unit tests.
     */
    fun decodeSimCcInto(
        simccX: FloatArray,
        simccY: FloatArray,
        numKeypoints: Int,
        numBinsX: Int,
        numBinsY: Int,
        splitRatio: Float,
        windowRadius: Int,
        temperature: Float,
        outXyc: FloatArray
    ): Boolean {
        val kCount = numKeypoints.coerceAtLeast(0)
        val outReq = kCount * 3
        if (outXyc.size < outReq) return false
        if (kCount == 0 || numBinsX <= 0 || numBinsY <= 0 ||
            !splitRatio.isFinite() || splitRatio <= 0f ||
            simccX.size < kCount * numBinsX || simccY.size < kCount * numBinsY
        ) {
            for (i in 0 until outReq) outXyc[i] = 0f
            return false
        }

        if (isNativeLoaded.get() && kCount <= 256 && kCount * numBinsX <= 1_048_576 && kCount * numBinsY <= 1_048_576) {
            val countX = kCount * numBinsX
            val countY = kCount * numBinsY
            val xBuf = acquireDirectScratch(simccXDirect, countX * 4)
            val yBuf = acquireDirectScratch(simccYDirect, countY * 4)
            val outBuf = acquireDirectScratch(simccOutDirect, outReq * 4)
            for (i in 0 until countX) xBuf.putFloat(i * 4, simccX[i])
            for (i in 0 until countY) yBuf.putFloat(i * 4, simccY[i])
            val rc = nativeDecodeSimCcDirect(
                xBuf, yBuf, kCount, numBinsX, numBinsY, splitRatio, windowRadius, temperature, outBuf
            )
            if (rc == outReq) {
                for (i in 0 until outReq) outXyc[i] = outBuf.getFloat(i * 4)
                return true
            }
        }

        val safeTemp = if (temperature.isFinite() && temperature > 1e-4f) temperature else SIMCC_DEFAULT_TEMP
        val safeRadius = windowRadius.coerceIn(1, 16)
        val invSplit = 1f / splitRatio
        val invTemp = 1.0 / safeTemp.toDouble()

        for (k in 0 until kCount) {
            val xOff = k * numBinsX
            val yOff = k * numBinsY

            var bestX = -1
            var maxX = Float.NEGATIVE_INFINITY
            var minX = Float.POSITIVE_INFINITY
            for (i in 0 until numBinsX) {
                val v = simccX[xOff + i]
                if (!v.isFinite()) continue
                if (v > maxX) { maxX = v; bestX = i }
                if (v < minX) minX = v
            }
            val spanX = if (bestX >= 0 && minX.isFinite()) maxX - minX else 0f

            var bestY = -1
            var maxY = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            for (i in 0 until numBinsY) {
                val v = simccY[yOff + i]
                if (!v.isFinite()) continue
                if (v > maxY) { maxY = v; bestY = i }
                if (v < minY) minY = v
            }
            val spanY = if (bestY >= 0 && minY.isFinite()) maxY - minY else 0f

            val o = k * 3
            if (bestX < 0 || bestY < 0) {
                outXyc[o] = 0f
                outXyc[o + 1] = 0f
                outXyc[o + 2] = 0f
            } else {
                val loX = (bestX - safeRadius).coerceAtLeast(0)
                val hiX = (bestX + safeRadius).coerceAtMost(numBinsX - 1)
                var sumWX = 0.0
                var sumPosX = 0.0
                for (i in loX..hiX) {
                    val v = simccX[xOff + i]
                    if (!v.isFinite()) continue
                    val w = exp(((v - maxX).toDouble() * invTemp).coerceIn(-40.0, 0.0))
                    sumWX += w
                    sumPosX += w * i.toDouble()
                }
                val subX = if (sumWX > 1e-12) (sumPosX / sumWX).toFloat() else bestX.toFloat()

                val loY = (bestY - safeRadius).coerceAtLeast(0)
                val hiY = (bestY + safeRadius).coerceAtMost(numBinsY - 1)
                var sumWY = 0.0
                var sumPosY = 0.0
                for (i in loY..hiY) {
                    val v = simccY[yOff + i]
                    if (!v.isFinite()) continue
                    val w = exp(((v - maxY).toDouble() * invTemp).coerceIn(-40.0, 0.0))
                    sumWY += w
                    sumPosY += w * i.toDouble()
                }
                val subY = if (sumWY > 1e-12) (sumPosY / sumWY).toFloat() else bestY.toFloat()

                val xPx = subX * invSplit
                val yPx = subY * invSplit
                val conf = if (spanX < 1e-5f || spanY < 1e-5f) {
                    0f
                } else {
                    (0.5f * (simccSigmoidJvm(maxX) + simccSigmoidJvm(maxY))).coerceIn(0f, 1f)
                }
                outXyc[o] = if (xPx.isFinite()) xPx else 0f
                outXyc[o + 1] = if (yPx.isFinite()) yPx else 0f
                outXyc[o + 2] = if (conf.isFinite()) conf else 0f
            }
        }
        return true
    }

    /**
     * Batch 6-channel Centripetal/Uniform Catmull-Rom interpolation (`alpha = 0.5`).
     * `inPacked`: 24 floats per landmark `[p0(6), p1(6), p2(6), p3(6)]` (`x,y,z,nx,ny,tz`).
     * `outPacked`: 6 floats per landmark `[x,y,z,nx,ny,tz]`.
     */
    fun evalCatmullRom6ChBatch(
        inPacked: FloatArray,
        count: Int,
        u: Float,
        outPacked: FloatArray
    ): Boolean {
        if (count <= 0 || !u.isFinite() || inPacked.size < count * 24 || outPacked.size < count * 6) {
            return false
        }
        if (isNativeLoaded.get() && count <= 256) {
            val inFloats = count * 24
            val outFloats = count * 6
            val inBuf = acquireDirectScratch(catmullInDirect, inFloats * 4)
            val outBuf = acquireDirectScratch(catmullOutDirect, outFloats * 4)
            for (i in 0 until inFloats) inBuf.putFloat(i * 4, inPacked[i])
            val rc = nativeEvalCatmullRom6ChDirect(inBuf, count, u, outBuf)
            if (rc == outFloats) {
                for (i in 0 until outFloats) outPacked[i] = outBuf.getFloat(i * 4)
                return true
            }
        }

        val uc = u.coerceIn(0f, 1f)
        val u2 = uc * uc
        val u3 = u2 * uc
        for (i in 0 until count) {
            val base = i * 24
            val outBase = i * 6
            val x0 = inPacked[base]
            val y0 = inPacked[base + 1]
            val x1 = inPacked[base + 6]
            val y1 = inPacked[base + 7]
            val x2 = inPacked[base + 12]
            val y2 = inPacked[base + 13]
            val x3 = inPacked[base + 18]
            val y3 = inPacked[base + 19]

            val d01 = hypot((x1 - x0).toDouble(), (y1 - y0).toDouble()).toFloat()
            val d12 = hypot((x2 - x1).toDouble(), (y2 - y1).toDouble()).toFloat()
            val d23 = hypot((x3 - x2).toDouble(), (y3 - y2).toDouble()).toFloat()

            if (d01 < CATMULL_CENTRIPETAL_DIST_EPS ||
                d12 < CATMULL_CENTRIPETAL_DIST_EPS ||
                d23 < CATMULL_CENTRIPETAL_DIST_EPS
            ) {
                for (c in 0 until 6) {
                    val v0 = inPacked[base + c]
                    val v1 = inPacked[base + 6 + c]
                    val v2 = inPacked[base + 12 + c]
                    val v3 = inPacked[base + 18 + c]
                    outPacked[outBase + c] = 0.5f * (
                        (2f * v1) +
                            (-v0 + v2) * uc +
                            (2f * v0 - 5f * v1 + 4f * v2 - v3) * u2 +
                            (-v0 + 3f * v1 - 3f * v2 + v3) * u3
                        )
                }
            } else {
                val k0 = 0f
                val k1 = k0 + sqrt(d01)
                val k2 = k1 + sqrt(d12)
                val k3 = k2 + sqrt(d23)
                val k = k1 + uc * (k2 - k1)
                val d10 = (k1 - k0).coerceAtLeast(1e-5f)
                val d21 = (k2 - k1).coerceAtLeast(1e-5f)
                val d32 = (k3 - k2).coerceAtLeast(1e-5f)
                val d20 = (k2 - k0).coerceAtLeast(1e-5f)
                val d31 = (k3 - k1).coerceAtLeast(1e-5f)
                for (c in 0 until 6) {
                    val v0 = inPacked[base + c]
                    val v1 = inPacked[base + 6 + c]
                    val v2 = inPacked[base + 12 + c]
                    val v3 = inPacked[base + 18 + c]
                    val a1 = ((k1 - k) * v0 + (k - k0) * v1) / d10
                    val a2 = ((k2 - k) * v1 + (k - k1) * v2) / d21
                    val a3 = ((k3 - k) * v2 + (k - k2) * v3) / d32
                    val b1 = ((k2 - k) * a1 + (k - k0) * a2) / d20
                    val b2 = ((k3 - k) * a2 + (k - k1) * a3) / d31
                    outPacked[outBase + c] = ((k2 - k) * b1 + (k - k1) * b2) / d21
                }
            }
        }
        return true
    }

    private fun poseFlushDenormalJvm(v: Float): Float =
        if (!v.isFinite() || abs(v) < ONE_EURO_DENORMAL_FLOOR) 0f else v

    private fun poseOneEuroAlphaJvm(dtSec: Float, cutoffHz: Float): Float {
        if (!dtSec.isFinite() || !cutoffHz.isFinite()) return 1.0f
        val safeCutoff = cutoffHz.coerceAtLeast(0.05f)
        val tau = (1.0 / (2.0 * PI * safeCutoff.toDouble())).toFloat()
        val denom = tau + dtSec
        return if (denom.isFinite() && denom > 1e-6f) (dtSec / denom).coerceIn(0.02f, 1.0f) else 1.0f
    }

    /**
     * Zero-GC One-Euro 60 FPS render-space pose smoother step matching `PoseRenderSmoother.kt`.
     */
    fun oneEuroPoseStepInPlace(
        rawX: FloatArray,
        rawY: FloatArray,
        rawZ: FloatArray,
        rawValid: BooleanArray,
        prevValid: BooleanArray,
        count: Int,
        dtSec: Float,
        minCutoff: Float,
        beta: Float,
        dCutoff: Float,
        hardReset: Boolean,
        normX: FloatArray,
        normY: FloatArray,
        normZ: FloatArray,
        dxEma: FloatArray,
        dyEma: FloatArray,
        outValid: BooleanArray
    ): Boolean {
        if (count <= 0 ||
            rawX.size < count || rawY.size < count || rawZ.size < count ||
            rawValid.size < count || prevValid.size < count ||
            normX.size < count || normY.size < count || normZ.size < count ||
            dxEma.size < count || dyEma.size < count || outValid.size < count
        ) {
            return false
        }

        if (isNativeLoaded.get() && count <= 256) {
            val inBuf = acquireDirectScratch(oneEuroPoseInDirect, count * 8 * 4)
            val flagsBuf = acquireDirectScratch(oneEuroPoseFlagsDirect, count * 3)
            val outBuf = acquireDirectScratch(oneEuroPoseOutDirect, count * 5 * 4)
            for (i in 0 until count) {
                inBuf.putFloat(i * 4, rawX[i])
                inBuf.putFloat((count + i) * 4, rawY[i])
                inBuf.putFloat((2 * count + i) * 4, rawZ[i])
                inBuf.putFloat((3 * count + i) * 4, normX[i])
                inBuf.putFloat((4 * count + i) * 4, normY[i])
                inBuf.putFloat((5 * count + i) * 4, normZ[i])
                inBuf.putFloat((6 * count + i) * 4, dxEma[i])
                inBuf.putFloat((7 * count + i) * 4, dyEma[i])
                flagsBuf.put(i, if (rawValid[i]) 1.toByte() else 0.toByte())
                flagsBuf.put(count + i, if (prevValid[i]) 1.toByte() else 0.toByte())
                flagsBuf.put(2 * count + i, if (outValid[i]) 1.toByte() else 0.toByte())
            }
            val rc = nativeOneEuroPoseStepDirect(
                inBuf, flagsBuf, count, dtSec, minCutoff, beta, dCutoff, hardReset, outBuf
            )
            if (rc == count) {
                for (i in 0 until count) {
                    normX[i] = outBuf.getFloat(i * 4)
                    normY[i] = outBuf.getFloat((count + i) * 4)
                    normZ[i] = outBuf.getFloat((2 * count + i) * 4)
                    dxEma[i] = outBuf.getFloat((3 * count + i) * 4)
                    dyEma[i] = outBuf.getFloat((4 * count + i) * 4)
                    outValid[i] = flagsBuf.get(2 * count + i).toInt() != 0
                }
                return true
            }
        }

        val safeDt = if (dtSec.isFinite() && dtSec > 0f) dtSec.coerceIn(0.008f, 0.25f) else (1f / 30f)
        val safeMinCutoff = if (minCutoff.isFinite()) minCutoff.coerceAtLeast(0.05f) else 1.8f
        val safeBeta = if (beta.isFinite()) beta.coerceAtLeast(0f) else 14.0f
        val safeDCutoff = if (dCutoff.isFinite()) dCutoff.coerceAtLeast(0.05f) else 1.0f
        val dAlpha = poseOneEuroAlphaJvm(safeDt, safeDCutoff)

        for (idx in 0 until count) {
            if (!rawValid[idx]) continue
            val nx = rawX[idx]
            val ny = rawY[idx]
            val nz = rawZ[idx]
            if (
                hardReset ||
                !prevValid[idx] ||
                !normX[idx].isFinite() ||
                !normY[idx].isFinite() ||
                !normZ[idx].isFinite()
            ) {
                normX[idx] = nx
                normY[idx] = ny
                normZ[idx] = nz
                dxEma[idx] = 0f
                dyEma[idx] = 0f
            } else {
                val rawVx = (nx - normX[idx]) / safeDt
                val rawVy = (ny - normY[idx]) / safeDt
                val edx = poseFlushDenormalJvm(dxEma[idx] + dAlpha * (rawVx - dxEma[idx]))
                val edy = poseFlushDenormalJvm(dyEma[idx] + dAlpha * (rawVy - dyEma[idx]))
                dxEma[idx] = edx
                dyEma[idx] = edy
                val cutoffX = safeMinCutoff + safeBeta * abs(edx)
                val cutoffY = safeMinCutoff + safeBeta * abs(edy)
                val aX = poseOneEuroAlphaJvm(safeDt, cutoffX)
                val aY = poseOneEuroAlphaJvm(safeDt, cutoffY)
                normX[idx] = poseFlushDenormalJvm(normX[idx] + aX * (nx - normX[idx]))
                normY[idx] = poseFlushDenormalJvm(normY[idx] + aY * (ny - normY[idx]))
                normZ[idx] = poseFlushDenormalJvm(normZ[idx] + 0.35f * (nz - normZ[idx]))
            }
            outValid[idx] = true
        }
        return true
    }

    /**
     * Confidence-weighted 1D 2-state [pos, vel] RTS forward-backward zero-phase Kalman smoother.
     * Delegates to Rust `rts_zero_phase_kalman_1d` when native library is loaded, with identical JVM fallback.
     */
    fun rtsZeroPhaseKalman1D(
        meas: FloatArray,
        conf: FloatArray,
        hasMeas: BooleanArray,
        dtArr: FloatArray,
        startIdx: Int,
        endIdx: Int,
        rBase: Float,
        qAccel: Float,
        outPos: FloatArray
    ): Boolean {
        if (startIdx < 0 || endIdx < startIdx) return false
        val need = endIdx + 1
        if (meas.size < need || conf.size < need || hasMeas.size < need || dtArr.size < need || outPos.size < need) {
            return false
        }
        val safeRBase = if (rBase.isFinite() && rBase > 1e-6f) rBase else 0.35f
        val safeQ = if (qAccel.isFinite() && qAccel > 1e-3f) qAccel else 18000f

        if (isNativeLoaded.get() && need <= 65_536) {
            val fBytes = need * 4
            val measBuf = acquireDirectScratch(rtsMeasDirect, fBytes)
            val confBuf = acquireDirectScratch(rtsConfDirect, fBytes)
            val hasBuf = acquireDirectScratch(rtsHasMeasDirect, need)
            val dtBuf = acquireDirectScratch(rtsDtDirect, fBytes)
            val outBuf = acquireDirectScratch(rtsOutPosDirect, fBytes)
            for (i in 0 until need) {
                measBuf.putFloat(i * 4, meas[i])
                confBuf.putFloat(i * 4, conf[i])
                hasBuf.put(i, if (hasMeas[i]) 1.toByte() else 0.toByte())
                dtBuf.putFloat(i * 4, dtArr[i])
            }
            val rc = nativeRtsZeroPhaseKalman1DDirect(
                measBuf, confBuf, hasBuf, dtBuf, need, startIdx, endIdx, safeRBase, safeQ, outBuf
            )
            if (rc == 1) {
                for (i in startIdx..endIdx) {
                    outPos[i] = outBuf.getFloat(i * 4)
                }
                return true
            }
        }

        val len = endIdx - startIdx + 1
        val xf0 = FloatArray(len)
        val xf1 = FloatArray(len)
        val pf00 = FloatArray(len)
        val pf01 = FloatArray(len)
        val pf11 = FloatArray(len)
        val xp0 = FloatArray(len)
        val xp1 = FloatArray(len)
        val pp00 = FloatArray(len)
        val pp01 = FloatArray(len)
        val pp11 = FloatArray(len)

        xf0[0] = meas[startIdx]
        xf1[0] = 0f
        pf00[0] = safeRBase
        pf01[0] = 0f
        pf11[0] = 500f

        xp0[0] = xf0[0]
        xp1[0] = 0f
        pp00[0] = pf00[0]
        pp01[0] = 0f
        pp11[0] = pf11[0]

        for (j in 1 until len) {
            val k = startIdx + j
            val dt = dtArr[k]
            val dt2 = dt * dt
            val dt3 = dt2 * dt

            val prevX0 = xf0[j - 1]
            val prevX1 = xf1[j - 1]
            val px0 = prevX0 + dt * prevX1
            val px1 = prevX1

            val prevP00 = pf00[j - 1]
            val prevP01 = pf01[j - 1]
            val prevP11 = pf11[j - 1]

            val q00 = safeQ * (dt3 / 3f)
            val q01 = safeQ * (dt2 * 0.5f)
            val q11 = safeQ * dt

            val pred00 = (prevP00 + 2f * dt * prevP01 + dt2 * prevP11 + q00).coerceAtLeast(1e-6f)
            val pred01 = prevP01 + dt * prevP11 + q01
            val pred11 = (prevP11 + q11).coerceAtLeast(1e-6f)

            xp0[j] = px0
            xp1[j] = px1
            pp00[j] = pred00
            pp01[j] = pred01
            pp11[j] = pred11

            if (hasMeas[k]) {
                val rawC = conf[k]
                val c = if (rawC.isFinite()) rawC.coerceIn(0.05f, 1.0f) else 0.05f
                val r = (safeRBase / (c * c)).coerceAtLeast(1e-5f)
                val innov = meas[k] - px0
                val s = (pred00 + r).coerceAtLeast(1e-6f)
                val k0 = pred00 / s
                val k1 = pred01 / s

                xf0[j] = px0 + k0 * innov
                xf1[j] = px1 + k1 * innov
                pf00[j] = ((1f - k0) * pred00).coerceAtLeast(1e-6f)
                pf01[j] = (1f - k0) * pred01
                pf11[j] = (pred11 - k1 * pred01).coerceAtLeast(1e-6f)
            } else {
                xf0[j] = px0
                xf1[j] = px1
                pf00[j] = pred00
                pf01[j] = pred01
                pf11[j] = pred11
            }
        }

        var xs0Next = xf0[len - 1]
        var xs1Next = xf1[len - 1]
        outPos[endIdx] = xs0Next

        for (j in (len - 2) downTo 0) {
            val k = startIdx + j
            val dt = dtArr[k + 1]
            val a00 = pf00[j] + dt * pf01[j]
            val a01 = pf01[j]
            val a10 = pf01[j] + dt * pf11[j]
            val a11 = pf11[j]

            val b00 = pp00[j + 1]
            val b01 = pp01[j + 1]
            val b11 = pp11[j + 1]
            val det = b00 * b11 - b01 * b01

            if (det.isFinite() && det > 1e-8f) {
                val invDet = 1f / det
                val inv00 = b11 * invDet
                val inv01 = -b01 * invDet
                val inv11 = b00 * invDet

                val c00 = a00 * inv00 + a01 * inv01
                val c01 = a00 * inv01 + a01 * inv11
                val c10 = a10 * inv00 + a11 * inv01
                val c11 = a10 * inv01 + a11 * inv11

                val dx0 = xs0Next - xp0[j + 1]
                val dx1 = xs1Next - xp1[j + 1]
                val s0 = xf0[j] + c00 * dx0 + c01 * dx1
                val s1 = xf1[j] + c10 * dx0 + c11 * dx1
                if (s0.isFinite() && s1.isFinite()) {
                    xs0Next = s0
                    xs1Next = s1
                } else {
                    xs0Next = xf0[j]
                    xs1Next = xf1[j]
                }
            } else {
                xs0Next = xf0[j]
                xs1Next = xf1[j]
            }
            outPos[k] = xs0Next
        }
        return true
    }

    /**
     * Computes linearly interpolated percentile over finite entries in `values[0 until count]`.
     * Delegates to Rust `compute_percentile_f32` when native library is loaded.
     */
    fun computePercentile(
        values: FloatArray,
        count: Int,
        percentile: Float
    ): Float {
        if (count <= 0 || values.size < count) return Float.NaN
        val p = if (percentile.isFinite()) percentile.coerceIn(0.0f, 1.0f) else 0.5f
        if (isNativeLoaded.get() && count <= 131_072) {
            val inBuf = acquireDirectScratch(percentileInDirect, count * 4)
            for (i in 0 until count) {
                inBuf.putFloat(i * 4, values[i])
            }
            val nativeRes = nativeComputePercentileDirect(inBuf, count, p)
            if (nativeRes.isFinite()) return nativeRes
        }
        val clean = acquireFloatScratch(percentileJvmScratch, count)
        var n = 0
        for (i in 0 until count) {
            val v = values[i]
            if (v.isFinite()) clean[n++] = v
        }
        if (n == 0) return Float.NaN
        Arrays.sort(clean, 0, n)
        val pos = p * (n - 1).toFloat()
        val lo = floor(pos.toDouble()).toInt().coerceIn(0, n - 1)
        val hi = ceil(pos.toDouble()).toInt().coerceIn(0, n - 1)
        val frac = pos - lo.toFloat()
        return clean[lo] + frac * (clean[hi] - clean[lo])
    }

    /**
     * Zero-GC normalized Autocorrelation Signal Quality Index (`sqi` in `[0.0, 1.0]`)
     * over `[minLag..maxLag]` matching `OpticalHeartRateScanner.computeAutocorrelationSqi`.
     */
    fun computeAutocorrelationSqi(
        samples: FloatArray,
        count: Int,
        minLag: Int,
        maxLag: Int
    ): Float {
        if (count < 2 || samples.size < count || minLag <= 0 || maxLag < minLag || maxLag >= count) {
            return 0f
        }
        if (isNativeLoaded.get() && count <= 4096) {
            val inBuf = acquireDirectScratch(acSqiInDirect, count * 4)
            for (i in 0 until count) {
                inBuf.putFloat(i * 4, samples[i])
            }
            val res = nativeComputeAutocorrelationSqiDirect(inBuf, count, minLag, maxLag)
            if (res.isFinite()) return res.coerceIn(0f, 1f)
        }
        var sum = 0.0
        val clean = acquireFloatScratch(acSqiCleanScratch, count)
        for (i in 0 until count) {
            val v = samples[i]
            val c = if (v.isFinite()) v else 0f
            clean[i] = c
            sum += c.toDouble()
        }
        val mean = (sum / count.toDouble()).toFloat()
        val sqPrefix = acquireDoubleScratch(acSqiPrefixScratch, count + 1)
        sqPrefix[0] = 0.0
        for (i in 0 until count) {
            val centered = clean[i] - mean
            clean[i] = centered
            sqPrefix[i + 1] = sqPrefix[i] + centered.toDouble() * centered.toDouble()
        }
        if (sqPrefix[count] < 1e-10) return 0f

        var maxCorr = 0.0
        for (lag in minLag..maxLag) {
            val len = count - lag
            val energyA = sqPrefix[len]
            val energyB = sqPrefix[count] - sqPrefix[lag]
            val denomSq = energyA * energyB
            if (denomSq <= 1e-16) continue
            var dot = 0.0
            for (i in 0 until len) {
                dot += clean[i].toDouble() * clean[i + lag].toDouble()
            }
            val r = dot / sqrt(denomSq)
            if (r.isFinite() && r > maxCorr) {
                maxCorr = r
            }
        }
        return maxCorr.toFloat().coerceIn(0f, 1f)
    }

    @JvmStatic
    private external fun nativeCropSquareRgbU8Direct(
        roiPixelsBuf: ByteBuffer,
        roiW: Int,
        roiH: Int,
        minX: Int,
        minY: Int,
        cx: Float,
        cy: Float,
        sidePx: Float,
        outSize: Int,
        rotationDegrees: Int,
        outRgbBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeDecodeSimCcDirect(
        simccXBuf: ByteBuffer,
        simccYBuf: ByteBuffer,
        numKeypoints: Int,
        numBinsX: Int,
        numBinsY: Int,
        splitRatio: Float,
        windowRadius: Int,
        temperature: Float,
        outXycBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeEvalCatmullRom6ChDirect(
        inBuf: ByteBuffer,
        count: Int,
        u: Float,
        outBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeOneEuroPoseStepDirect(
        inStateBuf: ByteBuffer,
        flagsBuf: ByteBuffer,
        count: Int,
        dtSec: Float,
        minCutoff: Float,
        beta: Float,
        dCutoff: Float,
        hardReset: Boolean,
        outStateBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeRtsZeroPhaseKalman1DDirect(
        measBuf: ByteBuffer,
        confBuf: ByteBuffer,
        hasMeasBuf: ByteBuffer,
        dtBuf: ByteBuffer,
        count: Int,
        startIdx: Int,
        endIdx: Int,
        rBase: Float,
        qAccel: Float,
        outPosBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeComputePercentileDirect(
        valuesBuf: ByteBuffer,
        count: Int,
        percentile: Float
    ): Float

    @JvmStatic
    private external fun nativeComputeAutocorrelationSqiDirect(
        samplesBuf: ByteBuffer,
        count: Int,
        minLag: Int,
        maxLag: Int
    ): Float

    const val OFFLINE_FLAG_TRIP_JERK: Byte = 1
    const val OFFLINE_FLAG_WALKING_STEP: Byte = 2
    const val OFFLINE_FLAG_WRIST_BLOCKED: Byte = 4

    private class OfflineViterbiScratch {
        var cap: Int = 0
        var tsMsBuf: ByteBuffer = ByteBuffer.allocateDirect(8).order(ByteOrder.LITTLE_ENDIAN)
        var pJumpBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
        var pActiveBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
        var pTripBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
        var liftMmBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
        var distalConfBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
        var flagsBuf: ByteBuffer = ByteBuffer.allocateDirect(1).order(ByteOrder.LITTLE_ENDIAN)
        var outFrameIdxBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
        var outTsMsBuf: ByteBuffer = ByteBuffer.allocateDirect(8).order(ByteOrder.LITTLE_ENDIAN)
        var outSubMsBuf: ByteBuffer = ByteBuffer.allocateDirect(8).order(ByteOrder.LITTLE_ENDIAN)
        var outScoresBuf: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)

        fun ensureCapacity(n: Int) {
            if (n <= cap) return
            val alloc = maxOf(n, 256)
            tsMsBuf = ByteBuffer.allocateDirect(alloc * 8).order(ByteOrder.LITTLE_ENDIAN)
            pJumpBuf = ByteBuffer.allocateDirect(alloc * 4).order(ByteOrder.LITTLE_ENDIAN)
            pActiveBuf = ByteBuffer.allocateDirect(alloc * 4).order(ByteOrder.LITTLE_ENDIAN)
            pTripBuf = ByteBuffer.allocateDirect(alloc * 4).order(ByteOrder.LITTLE_ENDIAN)
            liftMmBuf = ByteBuffer.allocateDirect(alloc * 4).order(ByteOrder.LITTLE_ENDIAN)
            distalConfBuf = ByteBuffer.allocateDirect(alloc * 4).order(ByteOrder.LITTLE_ENDIAN)
            flagsBuf = ByteBuffer.allocateDirect(alloc).order(ByteOrder.LITTLE_ENDIAN)
            outFrameIdxBuf = ByteBuffer.allocateDirect(alloc * 4).order(ByteOrder.LITTLE_ENDIAN)
            outTsMsBuf = ByteBuffer.allocateDirect(alloc * 8).order(ByteOrder.LITTLE_ENDIAN)
            outSubMsBuf = ByteBuffer.allocateDirect(alloc * 8).order(ByteOrder.LITTLE_ENDIAN)
            outScoresBuf = ByteBuffer.allocateDirect(alloc * 4).order(ByteOrder.LITTLE_ENDIAN)
            cap = alloc
        }
    }

    private val offlineViterbiScratch = ThreadLocal.withInitial { OfflineViterbiScratch() }

    /**
     * Rust Single-Source-of-Truth Offline 2-State Viterbi HMM + Cadence-Aware Semi-Markov DP decoder.
     * Returns selected peak count `>= 0` when executed natively, or `-1` when native library is
     * unavailable (JVM host tests) so `StandardSkipDecoder` runs its parity Kotlin fallback.
     */
    fun decodeOfflineViterbiDp(
        timestampsMs: LongArray,
        pJump: FloatArray,
        pActive: FloatArray,
        pTrip: FloatArray,
        liftMm: FloatArray,
        distalConf: FloatArray,
        flags: ByteArray,
        count: Int,
        scoreThreshold: Float,
        activeWeight: Float,
        minRefractoryMs: Long,
        minKinematicLift: Float,
        minHipLift: Float,
        minDistalConf: Float,
        defaultLegHeightMm: Float,
        offlineSplitGapMs: Long,
        outFrameIdx: IntArray,
        outTsMs: LongArray,
        outSubMs: DoubleArray,
        outScores: FloatArray
    ): Int {
        if (!isNativeLoaded.get()) return -1
        if (count < 3) return 0
        val scratch = offlineViterbiScratch.get() ?: return -1
        scratch.ensureCapacity(count)
        for (i in 0 until count) {
            scratch.tsMsBuf.putLong(i * 8, timestampsMs[i])
            scratch.pJumpBuf.putFloat(i * 4, pJump[i])
            scratch.pActiveBuf.putFloat(i * 4, pActive[i])
            scratch.pTripBuf.putFloat(i * 4, pTrip[i])
            scratch.liftMmBuf.putFloat(i * 4, liftMm[i])
            scratch.distalConfBuf.putFloat(i * 4, distalConf[i])
            scratch.flagsBuf.put(i, flags[i])
        }
        val kept = nativeDecodeOfflineViterbiDpDirect(
            scratch.tsMsBuf,
            scratch.pJumpBuf,
            scratch.pActiveBuf,
            scratch.pTripBuf,
            scratch.liftMmBuf,
            scratch.distalConfBuf,
            scratch.flagsBuf,
            count,
            scoreThreshold,
            activeWeight,
            minRefractoryMs,
            minKinematicLift,
            minHipLift,
            minDistalConf,
            defaultLegHeightMm,
            offlineSplitGapMs,
            scratch.outFrameIdxBuf,
            scratch.outTsMsBuf,
            scratch.outSubMsBuf,
            scratch.outScoresBuf
        )
        if (kept < 0) return -1
        val limit = minOf(kept, outFrameIdx.size, outTsMs.size, outSubMs.size, outScores.size)
        for (k in 0 until limit) {
            outFrameIdx[k] = scratch.outFrameIdxBuf.getInt(k * 4)
            outTsMs[k] = scratch.outTsMsBuf.getLong(k * 8)
            outSubMs[k] = scratch.outSubMsBuf.getDouble(k * 8)
            outScores[k] = scratch.outScoresBuf.getFloat(k * 4)
        }
        return limit
    }

    @JvmStatic
    private external fun nativeDecodeOfflineViterbiDpDirect(
        tsMsBuf: ByteBuffer,
        pJumpBuf: ByteBuffer,
        pActiveBuf: ByteBuffer,
        pTripBuf: ByteBuffer,
        liftMmBuf: ByteBuffer,
        distalConfBuf: ByteBuffer,
        flagsBuf: ByteBuffer,
        count: Int,
        scoreThreshold: Float,
        activeWeight: Float,
        minRefractoryMs: Long,
        minKinematicLift: Float,
        minHipLift: Float,
        minDistalConf: Float,
        defaultLegHeightMm: Float,
        offlineSplitGapMs: Long,
        outFrameIdxBuf: ByteBuffer,
        outTsMsBuf: ByteBuffer,
        outSubMsBuf: ByteBuffer,
        outScoresBuf: ByteBuffer
    ): Int
}
