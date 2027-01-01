package com.jumpropeai.nativebridge

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Arrays
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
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
        val safeShieldThr = if (strongEyesPositiveShield.isFinite()) {
            strongEyesPositiveShield.coerceIn(0f, 1.01f)
        } else {
            0.85f
        }
        val strongEyesPositiveShieldActive = hasEyes &&
            pEyes >= safeShieldThr &&
            cEyes >= strongEyesPositiveShieldMinScale &&
            validGate != null &&
            validGate >= strongEyesPositiveShieldMinGate
        val effectiveGlobalGateVeto = globalGateVeto && !strongEyesPositiveShieldActive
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
            strongEyesPositiveShield = strongEyesPositiveShieldActive,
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
        if (!torsoPx.isFinite() || torsoPx <= 0f ||
            !frameHeightPx.isFinite() || frameHeightPx <= 0f ||
            !rawCropSidePx.isFinite() || rawCropSidePx <= 0f ||
            rawBitmapMinDimPx <= 0
        ) return 0f
        val rawConf = ((rawCropSidePx - 16f) / 24f).coerceIn(0f, 1f)
        return if (rawBitmapMinDimPx < 360) min(rawConf, 0.36f) else rawConf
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

    // =========================================================================
    // v10-M3 Priority 1: Full 24-ch JVF8 Kinematic Signal Extractor SSoT
    // =========================================================================
    const val JVF8_NUM_LANDMARKS = 17
    const val JVF8_NUM_CHANNELS = 24
    const val JVF8_STATE_BYTES = 512
    const val JVF8_IN_BYTES = 312
    const val JVF8_OUT_BYTES = 160
    private const val JVF8_STATE_MAGIC = 0x4A564638

    const val JVF8_IN_TIMESTAMP_NS_OFFSET = 0
    const val JVF8_IN_IMAGE_WIDTH_OFFSET = 8
    const val JVF8_IN_IMAGE_HEIGHT_OFFSET = 12
    const val JVF8_IN_FLAGS_OFFSET = 16
    const val JVF8_IN_AUDIO_WHIP_OFFSET = 20
    const val JVF8_IN_AUDIO_MAD_Z_OFFSET = 24
    const val JVF8_IN_OPTICAL_ENERGY_OFFSET = 28
    const val JVF8_IN_PRESENT_MASK_OFFSET = 32
    const val JVF8_IN_LANDMARKS_OFFSET = 40

    const val JVF8_IN_FLAG_HAS_WORLD_3D = 1
    const val JVF8_IN_FLAG_Z_IS_TORSO_NORMALIZED = 2

    const val JVF8_OUT_CHANNELS_OFFSET = 0
    const val JVF8_OUT_TORSO_SCALE_OFFSET = 96
    const val JVF8_OUT_LEG_SCALE_OFFSET = 100
    const val JVF8_OUT_MEAN_DISTAL_CONF_OFFSET = 104
    const val JVF8_OUT_LAST_DT_SEC_OFFSET = 108
    const val JVF8_OUT_HIP_VEL_OFFSET = 112
    const val JVF8_OUT_HIP_ACCEL_OFFSET = 116
    const val JVF8_OUT_ANKLE_VEL_OFFSET = 120
    const val JVF8_OUT_ANKLE_ACCEL_OFFSET = 124
    const val JVF8_OUT_ANKLE_JERK_OFFSET = 128
    const val JVF8_OUT_LANDING_ASYM_OFFSET = 132
    const val JVF8_OUT_WRIST_Z_OFFSET = 136
    const val JVF8_OUT_FLAGS_OFFSET = 140

    const val JVF8_OUT_FLAG_HAS_WORLD_3D = 1
    const val JVF8_OUT_FLAG_IS_FRONT_FACING = 2
    const val JVF8_OUT_FLAG_IS_TRIP_JERK = 4
    const val JVF8_OUT_FLAG_IS_WALKING_STEP = 8

    private class Jvf8JvmScratch {
        val ch = FloatArray(JVF8_NUM_CHANNELS)
        val gatedX = FloatArray(JVF8_NUM_LANDMARKS)
        val gatedY = FloatArray(JVF8_NUM_LANDMARKS)
        val gatedZ = FloatArray(JVF8_NUM_LANDMARKS)
        val gatedZOk = BooleanArray(JVF8_NUM_LANDMARKS)
        val gatedValid = BooleanArray(JVF8_NUM_LANDMARKS)
        val footXPrev = FloatArray(4)
        val footDxPrev = FloatArray(4)
        val footInit = BooleanArray(4)
        val sgHip = FloatArray(5)
        val sgAnk = FloatArray(5)
        val sgLAnk = FloatArray(5)
        val sgRAnk = FloatArray(5)
        val lastX = FloatArray(JVF8_NUM_LANDMARKS)
        val lastY = FloatArray(JVF8_NUM_LANDMARKS)
        val lastZ = FloatArray(JVF8_NUM_LANDMARKS)
        val lastZOk = BooleanArray(JVF8_NUM_LANDMARKS)
        val hasLast = BooleanArray(JVF8_NUM_LANDMARKS)
        val drops = IntArray(JVF8_NUM_LANDMARKS)
    }

    private val jvf8JvmScratch: ThreadLocal<Jvf8JvmScratch> = ThreadLocal.withInitial {
        Jvf8JvmScratch()
    }

    private fun clampFiniteF32(v: Float, lo: Float, hi: Float, fb: Float): Float =
        if (v.isFinite()) flushDenormal(v.coerceIn(lo, hi)) else fb

    private fun sanitizeFiniteF32(v: Float, fb: Float): Float =
        if (v.isFinite()) flushDenormal(v) else fb

    private fun oneEuroSmoothingFactor(dt: Float, cutoff: Float): Float {
        if (!dt.isFinite() || !cutoff.isFinite() || dt <= 0f || cutoff <= 0f) return 0f
        val r = (2.0 * PI).toFloat() * cutoff * dt
        if (r == Float.POSITIVE_INFINITY) return 1.0f
        if (!r.isFinite() || r <= 0f) return 0f
        return (r / (r + 1.0f)).coerceIn(0f, 1f)
    }

    private fun oneEuroStepScalar(
        s: Jvf8JvmScratch,
        slot: Int,
        rawY: Float,
        dtSec: Float
    ): Float {
        if (!rawY.isFinite()) return 0f
        val safeY = flushDenormal(rawY)
        val safeDt = if (dtSec.isFinite() && dtSec > 1e-6f) dtSec else (1.0f / 30.0f)
        if (!s.footInit[slot]) {
            s.footXPrev[slot] = safeY
            s.footDxPrev[slot] = 0f
            s.footInit[slot] = true
            return safeY
        }
        val aD = oneEuroSmoothingFactor(safeDt, 1.0f)
        val dxRaw = (safeY.toDouble() - s.footXPrev[slot].toDouble()) / safeDt.toDouble()
        val dx = dxRaw.coerceIn(-Float.MAX_VALUE.toDouble(), Float.MAX_VALUE.toDouble()).toFloat()
        val edx = flushDenormal(aD * dx + (1.0f - aD) * s.footDxPrev[slot])
        val cutoff = 1.2f + 0.05f * abs(edx)
        val aX = oneEuroSmoothingFactor(safeDt, cutoff)
        val xHat = flushDenormal(
            (aX.toDouble() * safeY.toDouble() + (1.0 - aX).toDouble() * s.footXPrev[slot].toDouble()).toFloat()
        )
        return if (xHat.isFinite() && edx.isFinite()) {
            s.footXPrev[slot] = xHat
            s.footDxPrev[slot] = edx
            xHat
        } else {
            s.footXPrev[slot]
        }
    }

    private fun jvf8KneeFlexion(s: Jvf8JvmScratch, hIdx: Int, kIdx: Int, aIdx: Int): Float {
        if (!s.gatedValid[hIdx] || !s.gatedValid[kIdx] || !s.gatedValid[aIdx]) return 0f
        val ax = (s.gatedX[hIdx] - s.gatedX[kIdx]).toDouble()
        val ay = (s.gatedY[hIdx] - s.gatedY[kIdx]).toDouble()
        val bx = (s.gatedX[aIdx] - s.gatedX[kIdx]).toDouble()
        val by = (s.gatedY[aIdx] - s.gatedY[kIdx]).toDouble()
        val mag = hypot(ax, ay) * hypot(bx, by)
        if (!mag.isFinite() || mag < 1e-4) return 0f
        val cosTheta = ((ax * bx + ay * by) / mag).coerceIn(-1.0, 1.0)
        val inner = acos(cosTheta).toFloat()
        return clampFiniteF32(PI.toFloat() - inner, 0f, 2.6f, 0f)
    }

    private fun jvf8SgVel5(hist: FloatArray, dtSec: Float): Float =
        (26f * hist[0] - 27f * hist[1] - 40f * hist[2] - 13f * hist[3] + 54f * hist[4]) / (70f * dtSec)

    fun extractJvf8StepDirect(
        stateDirect: ByteBuffer,
        inFrameDirect: ByteBuffer,
        outFrameDirect: ByteBuffer
    ): Boolean {
        if (!stateDirect.isDirect || !inFrameDirect.isDirect || !outFrameDirect.isDirect) return false
        if (stateDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            inFrameDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            outFrameDirect.order() != ByteOrder.LITTLE_ENDIAN
        ) {
            return false
        }
        if (stateDirect.capacity() < JVF8_STATE_BYTES ||
            inFrameDirect.capacity() < JVF8_IN_BYTES ||
            outFrameDirect.capacity() < JVF8_OUT_BYTES
        ) {
            return false
        }
        if (stateDirect === inFrameDirect ||
            stateDirect === outFrameDirect ||
            inFrameDirect === outFrameDirect
        ) {
            return false
        }
        if (isNativeLoaded.get()) {
            return nativeExtractJvf8StepDirect(stateDirect, inFrameDirect, outFrameDirect) == 1
        }
        val s = jvf8JvmScratch.get() ?: return false
        return jvf8StepFallback(stateDirect, inFrameDirect, outFrameDirect, s)
    }

    private fun jvf8StepFallback(
        stateDirect: ByteBuffer,
        inDirect: ByteBuffer,
        outDirect: ByteBuffer,
        s: Jvf8JvmScratch
    ): Boolean {
        val magic = stateDirect.getInt(0)
        var hasBaseline = false
        var hasLastTs = false
        var hasPrevAnkY = false
        var hasPrevHipMid = false
        var lastTsNs = 0L
        var derivCount = 0
        var sgCount = 0
        var smTorso = 120f
        var smLeg = 140f
        var smHipY = 0f
        var smShoulderY = 0f
        var smAnkleY = 0f
        var prevAnkMidY = 0f
        var prevHipMidX = 0f
        var prevHipMidY = 0f
        var emaHipVx2 = 0f
        var emaHipVy2 = 0f
        var prevHipNorm = 0f
        var prevAnkleNorm = 0f
        var prevHipVel = 0f
        var prevAnkleVel = 0f
        var prevLAnkNorm = 0f
        var prevRAnkNorm = 0f
        var prevLAnkVel = 0f
        var prevRAnkVel = 0f
        var prevAnkleAccel = 0f
        var lastDtSec = 1.0f / 30.0f

        if (magic == JVF8_STATE_MAGIC) {
            val flags = stateDirect.getInt(4)
            hasBaseline = (flags and 1) != 0
            hasLastTs = (flags and 2) != 0
            hasPrevAnkY = (flags and 4) != 0
            hasPrevHipMid = (flags and 8) != 0
            lastTsNs = stateDirect.getLong(8)
            val rawDerivU32 = stateDirect.getInt(16).toLong() and 0xFFFF_FFFFL
            derivCount = rawDerivU32.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            sgCount = stateDirect.getInt(20).coerceIn(0, 5)
            val validMask = stateDirect.getInt(24)
            val validZMask = stateDirect.getInt(28)

            val rt = sanitizeFiniteF32(stateDirect.getFloat(32), 120f)
            smTorso = if (rt >= 24f) rt else 120f
            val rl = sanitizeFiniteF32(stateDirect.getFloat(36), 140f)
            smLeg = if (rl >= 24f * 0.85f) rl else 140f
            smHipY = sanitizeFiniteF32(stateDirect.getFloat(40), 0f)
            smShoulderY = sanitizeFiniteF32(stateDirect.getFloat(44), 0f)
            smAnkleY = sanitizeFiniteF32(stateDirect.getFloat(48), 0f)
            prevAnkMidY = sanitizeFiniteF32(stateDirect.getFloat(52), 0f)
            prevHipMidX = sanitizeFiniteF32(stateDirect.getFloat(56), 0f)
            prevHipMidY = sanitizeFiniteF32(stateDirect.getFloat(60), 0f)
            emaHipVx2 = sanitizeFiniteF32(stateDirect.getFloat(64), 0f).coerceAtLeast(0f)
            emaHipVy2 = sanitizeFiniteF32(stateDirect.getFloat(68), 0f).coerceAtLeast(0f)
            prevHipNorm = sanitizeFiniteF32(stateDirect.getFloat(72), 0f)
            prevAnkleNorm = sanitizeFiniteF32(stateDirect.getFloat(76), 0f)
            prevHipVel = sanitizeFiniteF32(stateDirect.getFloat(80), 0f)
            prevAnkleVel = sanitizeFiniteF32(stateDirect.getFloat(84), 0f)
            prevLAnkNorm = sanitizeFiniteF32(stateDirect.getFloat(88), 0f)
            prevRAnkNorm = sanitizeFiniteF32(stateDirect.getFloat(92), 0f)
            prevLAnkVel = sanitizeFiniteF32(stateDirect.getFloat(96), 0f)
            prevRAnkVel = sanitizeFiniteF32(stateDirect.getFloat(100), 0f)
            prevAnkleAccel = sanitizeFiniteF32(stateDirect.getFloat(104), 0f)
            val rdt = sanitizeFiniteF32(stateDirect.getFloat(108), 0f)
            lastDtSec = if (rdt > 1e-6f) rdt else (1.0f / 30.0f)

            for (slot in 0 until 4) {
                val base = 112 + slot * 8
                s.footXPrev[slot] = sanitizeFiniteF32(stateDirect.getFloat(base), 0f)
                s.footDxPrev[slot] = sanitizeFiniteF32(stateDirect.getFloat(base + 4), 0f)
                s.footInit[slot] = (flags and (1 shl (4 + slot))) != 0
            }
            for (i in 0 until 5) {
                s.sgHip[i] = sanitizeFiniteF32(stateDirect.getFloat(144 + i * 4), 0f)
                s.sgAnk[i] = sanitizeFiniteF32(stateDirect.getFloat(164 + i * 4), 0f)
                s.sgLAnk[i] = sanitizeFiniteF32(stateDirect.getFloat(184 + i * 4), 0f)
                s.sgRAnk[i] = sanitizeFiniteF32(stateDirect.getFloat(204 + i * 4), 0f)
            }
            for (i in 0 until JVF8_NUM_LANDMARKS) {
                s.hasLast[i] = (validMask and (1 shl i)) != 0
                s.lastZOk[i] = (validZMask and (1 shl i)) != 0
                s.lastX[i] = sanitizeFiniteF32(stateDirect.getFloat(224 + i * 4), 0f)
                s.lastY[i] = sanitizeFiniteF32(stateDirect.getFloat(292 + i * 4), 0f)
                s.lastZ[i] = sanitizeFiniteF32(stateDirect.getFloat(360 + i * 4), 0f)
                s.drops[i] = stateDirect.getInt(428 + i * 4).coerceIn(0, 2)
            }
        } else {
            for (slot in 0 until 4) {
                s.footXPrev[slot] = 0f
                s.footDxPrev[slot] = 0f
                s.footInit[slot] = false
            }
            for (i in 0 until 5) {
                s.sgHip[i] = 0f
                s.sgAnk[i] = 0f
                s.sgLAnk[i] = 0f
                s.sgRAnk[i] = 0f
            }
            for (i in 0 until JVF8_NUM_LANDMARKS) {
                s.hasLast[i] = false
                s.lastZOk[i] = false
                s.lastX[i] = 0f
                s.lastY[i] = 0f
                s.lastZ[i] = 0f
                s.drops[i] = 0
            }
        }

        val tsNs = inDirect.getLong(JVF8_IN_TIMESTAMP_NS_OFFSET)
        val effH = max(inDirect.getInt(JVF8_IN_IMAGE_HEIGHT_OFFSET), 1).toFloat()
        val inFlags = inDirect.getInt(JVF8_IN_FLAGS_OFFSET)
        val has3D = (inFlags and JVF8_IN_FLAG_HAS_WORLD_3D) != 0
        val zIsNorm = (inFlags and JVF8_IN_FLAG_Z_IS_TORSO_NORMALIZED) != 0
        val whip = inDirect.getFloat(JVF8_IN_AUDIO_WHIP_OFFSET)
        val madZ = inDirect.getFloat(JVF8_IN_AUDIO_MAD_Z_OFFSET)
        val optEnergy = inDirect.getFloat(JVF8_IN_OPTICAL_ENERGY_OFFSET)
        val presentMask = inDirect.getInt(JVF8_IN_PRESENT_MASK_OFFSET)

        for (i in 0 until JVF8_NUM_CHANNELS) s.ch[i] = 0f
        for (i in 0 until JVF8_NUM_LANDMARKS) {
            if (i == 0) {
                s.gatedValid[0] = false
                continue
            }
            val minConf = if (i == 1 || i == 2 || i == 7 || i == 8) 0.35f else 0.40f
            val present = (presentMask and (1 shl i)) != 0
            var ok = false
            if (present) {
                val base = JVF8_IN_LANDMARKS_OFFSET + i * 16
                val x = inDirect.getFloat(base)
                val y = inDirect.getFloat(base + 4)
                val z = inDirect.getFloat(base + 8)
                val c = inDirect.getFloat(base + 12)
                if (c >= minConf && x.isFinite() && y.isFinite()) {
                    val zValid = z.isFinite()
                    val sx = flushDenormal(x)
                    val sy = flushDenormal(y)
                    val sz = if (zValid) flushDenormal(z) else 0f
                    s.lastX[i] = sx
                    s.lastY[i] = sy
                    s.lastZ[i] = sz
                    s.lastZOk[i] = zValid
                    s.hasLast[i] = true
                    s.drops[i] = 0
                    s.gatedX[i] = sx
                    s.gatedY[i] = sy
                    s.gatedZ[i] = sz
                    s.gatedZOk[i] = zValid
                    s.gatedValid[i] = true
                    ok = true
                }
            }
            if (!ok) {
                if (s.hasLast[i] && s.drops[i] < 2) {
                    s.drops[i] += 1
                    s.gatedX[i] = s.lastX[i]
                    s.gatedY[i] = s.lastY[i]
                    s.gatedZ[i] = s.lastZ[i]
                    s.gatedZOk[i] = s.lastZOk[i]
                    s.gatedValid[i] = true
                } else {
                    s.gatedValid[i] = false
                }
            }
        }

        val hasPositiveGap: Boolean
        val dtNsSafe: Long
        if (hasLastTs) {
            val rawDiff = tsNs - lastTsNs
            val nonMonotonic = tsNs <= lastTsNs
            val overflow = !nonMonotonic && rawDiff < 0L
            val hugeGap = overflow || (!nonMonotonic && rawDiff >= 500_000_000L)
            val resetBase = nonMonotonic || overflow || (!nonMonotonic && rawDiff >= 2_000_000_000L)
            if (nonMonotonic || hugeGap) {
                for (slot in 0 until 4) {
                    s.footXPrev[slot] = 0f
                    s.footDxPrev[slot] = 0f
                    s.footInit[slot] = false
                }
                if (resetBase) hasBaseline = false
                hasPrevAnkY = false
                prevAnkMidY = 0f
                hasPrevHipMid = false
                prevHipMidX = 0f
                prevHipMidY = 0f
                emaHipVx2 = 0f
                emaHipVy2 = 0f
                hasPositiveGap = false
                dtNsSafe = 0L
            } else {
                hasPositiveGap = true
                dtNsSafe = rawDiff
            }
        } else {
            hasPositiveGap = false
            dtNsSafe = 0L
        }
        val filterDtSec = if (hasPositiveGap) (dtNsSafe.toDouble() * 1e-9).toFloat() else (1.0f / 30.0f)

        val hasLAnk = s.gatedValid[11]
        val hasRAnk = s.gatedValid[12]
        val hasLHeel = s.gatedValid[13]
        val hasRHeel = s.gatedValid[14]
        val lAnkY = if (hasLAnk) oneEuroStepScalar(s, 0, s.gatedY[11], filterDtSec) else 0f
        val rAnkY = if (hasRAnk) oneEuroStepScalar(s, 1, s.gatedY[12], filterDtSec) else 0f
        val lHeelY = if (hasLHeel) oneEuroStepScalar(s, 2, s.gatedY[13], filterDtSec) else 0f
        val rHeelY = if (hasRHeel) oneEuroStepScalar(s, 3, s.gatedY[14], filterDtSec) else 0f

        val shMidY = when {
            s.gatedValid[1] && s.gatedValid[2] -> 0.5f * (s.gatedY[1] + s.gatedY[2])
            s.gatedValid[1] -> s.gatedY[1]
            s.gatedValid[2] -> s.gatedY[2]
            else -> effH * 0.30f
        }
        val hipMidY = when {
            s.gatedValid[7] && s.gatedValid[8] -> 0.5f * (s.gatedY[7] + s.gatedY[8])
            s.gatedValid[7] -> s.gatedY[7]
            s.gatedValid[8] -> s.gatedY[8]
            else -> shMidY + effH * 0.22f
        }
        val rawTorsoDiff = abs(hipMidY - shMidY)
        val rawTorso = if (rawTorsoDiff.isFinite()) max(rawTorsoDiff, 24f) else 24f
        val ankMidY = when {
            hasLAnk && hasRAnk -> 0.5f * (lAnkY + rAnkY)
            hasLAnk -> lAnkY
            hasRAnk -> rAnkY
            else -> hipMidY + rawTorso * 1.15f
        }
        val rawLegDiff = abs(ankMidY - hipMidY)
        val rawLeg = if (rawLegDiff.isFinite()) max(rawLegDiff, rawTorso * 0.85f) else rawTorso * 0.85f

        if (!hasBaseline) {
            smTorso = rawTorso
            smLeg = rawLeg
            smHipY = hipMidY
            smShoulderY = shMidY
            smAnkleY = ankMidY
            hasBaseline = true
        } else {
            val aScale = (1.0 - exp(-filterDtSec.toDouble() / 0.40)).toFloat().coerceIn(0.02f, 0.35f)
            val aBase = (1.0 - exp(-filterDtSec.toDouble() / 0.80)).toFloat().coerceIn(0.01f, 0.25f)
            smTorso = sanitizeFiniteF32(smTorso * (1f - aScale) + rawTorso * aScale, rawTorso)
            smLeg = sanitizeFiniteF32(smLeg * (1f - aScale) + rawLeg * aScale, rawLeg)
            smHipY = sanitizeFiniteF32(smHipY * (1f - aBase) + hipMidY * aBase, hipMidY)
            smShoulderY = sanitizeFiniteF32(smShoulderY * (1f - aBase) + shMidY * aBase, shMidY)
            smAnkleY = sanitizeFiniteF32(smAnkleY * (1f - aBase) + ankMidY * aBase, ankMidY)
        }

        val scale = if (smTorso.isFinite()) max(smTorso, 24f) else 120f
        val legScale = if (smLeg.isFinite()) max(smLeg, 24f) else 140f

        s.ch[0] = clampFiniteF32((smHipY - hipMidY) / scale, -3f, 3f, 0f)
        s.ch[1] = clampFiniteF32((smShoulderY - shMidY) / scale, -3f, 3f, 0f)
        s.ch[2] = if (hasLAnk) clampFiniteF32((smAnkleY - lAnkY) / legScale, -3f, 3f, 0f) else 0f
        s.ch[3] = if (hasRAnk) clampFiniteF32((smAnkleY - rAnkY) / legScale, -3f, 3f, 0f) else 0f
        s.ch[4] = if (hasLAnk && hasRAnk) clampFiniteF32((lAnkY - rAnkY) / legScale, -2.5f, 2.5f, 0f) else 0f
        s.ch[5] = jvf8KneeFlexion(s, 7, 9, 11)
        s.ch[6] = jvf8KneeFlexion(s, 8, 10, 12)
        s.ch[7] = if (s.gatedValid[9] && s.gatedValid[10]) {
            clampFiniteF32((s.gatedY[9] - s.gatedY[10]) / legScale, -2.5f, 2.5f, 0f)
        } else 0f
        s.ch[8] = if (hasLHeel && s.gatedValid[15]) {
            clampFiniteF32((s.gatedY[15] - lHeelY) / scale, -1.5f, 1.5f, 0f)
        } else 0f
        s.ch[9] = if (hasRHeel && s.gatedValid[16]) {
            clampFiniteF32((s.gatedY[16] - rHeelY) / scale, -1.5f, 1.5f, 0f)
        } else 0f

        val shSpan = if (s.gatedValid[1] && s.gatedValid[2]) {
            val d = abs(s.gatedX[1] - s.gatedX[2])
            if (d.isFinite()) max(d, scale * 0.25f) else scale * 0.65f
        } else scale * 0.65f
        val shSign = if (s.gatedValid[1] && s.gatedValid[2] && s.gatedX[1] < s.gatedX[2]) 1f else -1f
        val hasLW = s.gatedValid[5]
        val hasRW = s.gatedValid[6]
        s.ch[10] = if (hasLW && hasRW) clampFiniteF32(abs(s.gatedX[5] - s.gatedX[6]) / shSpan, 0f, 3.5f, 1f) else 1f
        s.ch[11] = if (hasLW && hasRW) clampFiniteF32(((s.gatedX[6] - s.gatedX[5]) * shSign) / shSpan, -2.5f, 2.5f, 1f) else 1f
        s.ch[12] = if (has3D && hasLW && hasRW && s.gatedZOk[5] && s.gatedZOk[6]) {
            val dz = if (zIsNorm) (s.gatedZ[5] - s.gatedZ[6]) else (s.gatedZ[5] - s.gatedZ[6]) / scale
            clampFiniteF32(dz, -2.5f, 2.5f, 0f)
        } else 0f
        val yawRatio = if (s.gatedValid[1] && s.gatedValid[2]) {
            clampFiniteF32(abs(s.gatedX[1] - s.gatedX[2]) / scale, 0f, 2.0f, 0.5f)
        } else 0.5f
        s.ch[13] = yawRatio
        s.ch[14] = clampFiniteF32(scale / effH, 0.02f, 1.0f, 0.02f)

        val cLa = jvf8RawDistalConf(inDirect, presentMask, 11)
        val cRa = jvf8RawDistalConf(inDirect, presentMask, 12)
        val cLw = jvf8RawDistalConf(inDirect, presentMask, 5)
        val cRw = jvf8RawDistalConf(inDirect, presentMask, 6)
        val meanDistal = clampFiniteF32((cLa + cRa + cLw + cRw) * 0.25f, 0f, 1f, 0f)
        s.ch[15] = meanDistal
        s.ch[16] = clampFiniteF32(whip, 0f, 4f, 0f)
        s.ch[17] = clampFiniteF32(madZ, -2f, 6f, 0f)

        val proxyCh18 = if (hasPrevAnkY && prevAnkMidY.isFinite() && ankMidY.isFinite()) {
            clampFiniteF32(abs(ankMidY - prevAnkMidY) / (legScale * 0.12f), 0f, 6f, 0f)
        } else 0f
        if (ankMidY.isFinite()) {
            prevAnkMidY = flushDenormal(ankMidY)
            hasPrevAnkY = true
        } else {
            hasPrevAnkY = false
        }
        s.ch[18] = if (optEnergy.isFinite() && optEnergy > 0f) clampFiniteF32(optEnergy, 0f, 6f, 0f) else proxyCh18
        s.ch[19] = if (hasLAnk && hasRAnk && scale > 1e-4f) {
            clampFiniteF32(abs(s.gatedX[11] - s.gatedX[12]) / scale, 0f, 6f, 0f)
        } else 0f

        if (hasLW && hasRW) {
            s.ch[20] = clampFiniteF32((hipMidY - 0.5f * (s.gatedY[5] + s.gatedY[6])) / scale, -2.5f, 3.0f, 0f)
            s.ch[21] = clampFiniteF32((s.gatedY[5] - s.gatedY[6]) / scale, -3.0f, 3.0f, 0f)
        } else if (hasLW || hasRW) {
            val wy = if (hasLW) s.gatedY[5] else s.gatedY[6]
            s.ch[20] = clampFiniteF32((hipMidY - wy) / scale, -2.5f, 3.0f, 0f)
            s.ch[21] = 0f
        } else {
            s.ch[20] = 0f
            s.ch[21] = 0f
        }

        val hasHipX = s.gatedValid[7] || s.gatedValid[8]
        val hipMidX = when {
            s.gatedValid[7] && s.gatedValid[8] -> 0.5f * (s.gatedX[7] + s.gatedX[8])
            s.gatedValid[7] -> s.gatedX[7]
            s.gatedValid[8] -> s.gatedX[8]
            else -> Float.NaN
        }
        if (hasHipX && hipMidX.isFinite() && hipMidY.isFinite() && hasPrevHipMid && prevHipMidX.isFinite() && prevHipMidY.isFinite()) {
            val dxHip = (hipMidX - prevHipMidX) / scale
            val dyHip = (hipMidY - prevHipMidY) / scale
            if (dxHip.isFinite() && dyHip.isFinite()) {
                val aKe = (1.0 - exp(-filterDtSec.toDouble() / 0.2498)).toFloat().coerceIn(0.01f, 0.90f)
                emaHipVx2 = sanitizeFiniteF32(emaHipVx2 * (1f - aKe) + (dxHip * dxHip) * aKe, 0f)
                emaHipVy2 = sanitizeFiniteF32(emaHipVy2 * (1f - aKe) + (dyHip * dyHip) * aKe, 0f)
                s.ch[22] = clampFiniteF32(emaHipVy2 / (emaHipVy2 + emaHipVx2 + 1e-6f), 0f, 1f, 0f)
            } else {
                s.ch[22] = 0f
            }
        } else {
            s.ch[22] = 0f
        }
        if (hasHipX && hipMidX.isFinite() && hipMidY.isFinite()) {
            prevHipMidX = flushDenormal(hipMidX)
            prevHipMidY = flushDenormal(hipMidY)
            hasPrevHipMid = true
        }

        val dElbL = if (s.gatedValid[3] && s.gatedValid[1]) (s.gatedY[3] - s.gatedY[1]) / scale else Float.NaN
        val dElbR = if (s.gatedValid[4] && s.gatedValid[2]) (s.gatedY[4] - s.gatedY[2]) / scale else Float.NaN
        val elbRel = when {
            dElbL.isFinite() && dElbR.isFinite() -> 0.5f * (dElbL + dElbR)
            dElbL.isFinite() -> dElbL
            dElbR.isFinite() -> dElbR
            else -> 0f
        }
        s.ch[23] = clampFiniteF32(elbRel, -2.0f, 2.5f, 0f)

        val ankMidNorm = 0.5f * (s.ch[2] + s.ch[3])
        val ankDiff = abs(s.ch[2] - s.ch[3])
        var asym = clampFiniteF32(ankDiff, 0f, 5f, 0f)
        var hipVelOut = 0f
        var hipAccelOut = 0f
        var ankVelOut = 0f
        var ankAccelOut = 0f
        var ankJerkOut = 0f
        var tripFlag = false
        var walkFlag = false

        if (hasLastTs) {
            if (hasPositiveGap) {
                val dtSec = (dtNsSafe.toDouble() * 1e-9).toFloat()
                sgCount = jvf8PushSg(s, sgCount, s.ch[0], ankMidNorm, s.ch[2], s.ch[3])
                val useSg = sgCount >= 5 && dtNsSafe in 15_000_000L..80_000_000L
                val rawHipVel = if (useSg) jvf8SgVel5(s.sgHip, dtSec) else (s.ch[0] - prevHipNorm) / dtSec
                val rawAnkVel = if (useSg) jvf8SgVel5(s.sgAnk, dtSec) else (ankMidNorm - prevAnkleNorm) / dtSec
                val rawLVel = if (useSg) jvf8SgVel5(s.sgLAnk, dtSec) else (s.ch[2] - prevLAnkNorm) / dtSec
                val rawRVel = if (useSg) jvf8SgVel5(s.sgRAnk, dtSec) else (s.ch[3] - prevRAnkNorm) / dtSec
                val hipVel = sanitizeFiniteF32(rawHipVel, 0f)
                val ankVel = sanitizeFiniteF32(rawAnkVel, 0f)
                val lVel = sanitizeFiniteF32(rawLVel, 0f)
                val rVel = sanitizeFiniteF32(rawRVel, 0f)
                val hipAccel = sanitizeFiniteF32((hipVel - prevHipVel) / dtSec, 0f)
                val ankAccel = sanitizeFiniteF32((ankVel - prevAnkleVel) / dtSec, 0f)
                val rawJerk = if (derivCount >= 1) (ankAccel - prevAnkleAccel) / dtSec else 0f
                val safeJerk = clampFiniteF32(rawJerk, -20_000f, 20_000f, 0f)
                asym = clampFiniteF32(ankDiff + abs(lVel - rVel) * 0.05f, 0f, 5f, 0f)

                hipVelOut = hipVel
                hipAccelOut = hipAccel
                ankVelOut = ankVel
                ankAccelOut = ankAccel
                ankJerkOut = safeJerk
                tripFlag = (abs(safeJerk) >= 4_500f && asym >= 0.35f) ||
                    (abs(safeJerk) >= 8_500f && ankAccel <= -160f)
                walkFlag = !tripFlag &&
                    ankDiff >= 0.20f &&
                    s.ch[0] < 0.045f &&
                    abs(hipVel) < 0.95f &&
                    min(s.ch[2], s.ch[3]) <= 0.025f &&
                    abs(ankVel) < 2.4f

                prevHipVel = hipVel
                prevAnkleVel = ankVel
                prevLAnkVel = lVel
                prevRAnkVel = rVel
                prevAnkleAccel = ankAccel
                if (derivCount < Int.MAX_VALUE) derivCount += 1
                lastDtSec = dtSec
            } else {
                asym = 0f
                prevHipVel = 0f
                prevAnkleVel = 0f
                prevLAnkVel = 0f
                prevRAnkVel = 0f
                prevAnkleAccel = 0f
                derivCount = 0
                sgCount = jvf8PushSg(s, 0, s.ch[0], ankMidNorm, s.ch[2], s.ch[3])
            }
        } else {
            derivCount = 0
            sgCount = jvf8PushSg(s, 0, s.ch[0], ankMidNorm, s.ch[2], s.ch[3])
        }

        val wristZNorm = if (has3D && hasLW && hasRW && s.gatedZOk[5] && s.gatedZOk[6]) {
            val lHzOk = s.gatedValid[7] && s.gatedZOk[7]
            val rHzOk = s.gatedValid[8] && s.gatedZOk[8]
            val hipMidZ = when {
                lHzOk && rHzOk -> 0.5f * (s.gatedZ[7] + s.gatedZ[8])
                lHzOk -> s.gatedZ[7]
                rHzOk -> s.gatedZ[8]
                else -> 0f
            }
            val rawBehind = max(s.gatedZ[5] - hipMidZ, s.gatedZ[6] - hipMidZ)
            val behindNorm = if (zIsNorm) rawBehind else rawBehind / scale
            clampFiniteF32(behindNorm, -2.5f, 2.5f, 0f)
        } else 0f

        lastTsNs = tsNs
        hasLastTs = true
        prevHipNorm = s.ch[0]
        prevAnkleNorm = ankMidNorm
        prevLAnkNorm = s.ch[2]
        prevRAnkNorm = s.ch[3]

        // Serialize updated state back to stateDirect
        var stFlags = 0
        if (hasBaseline) stFlags = stFlags or 1
        if (hasLastTs) stFlags = stFlags or 2
        if (hasPrevAnkY) stFlags = stFlags or 4
        if (hasPrevHipMid) stFlags = stFlags or 8
        for (slot in 0 until 4) {
            if (s.footInit[slot]) stFlags = stFlags or (1 shl (4 + slot))
        }
        var validMaskOut = 0
        var validZMaskOut = 0
        for (i in 0 until JVF8_NUM_LANDMARKS) {
            if (s.hasLast[i]) validMaskOut = validMaskOut or (1 shl i)
            if (s.lastZOk[i]) validZMaskOut = validZMaskOut or (1 shl i)
        }
        stateDirect.putInt(0, JVF8_STATE_MAGIC)
        stateDirect.putInt(4, stFlags)
        stateDirect.putLong(8, lastTsNs)
        stateDirect.putInt(16, derivCount)
        stateDirect.putInt(20, sgCount)
        stateDirect.putInt(24, validMaskOut)
        stateDirect.putInt(28, validZMaskOut)
        stateDirect.putFloat(32, smTorso)
        stateDirect.putFloat(36, smLeg)
        stateDirect.putFloat(40, smHipY)
        stateDirect.putFloat(44, smShoulderY)
        stateDirect.putFloat(48, smAnkleY)
        stateDirect.putFloat(52, prevAnkMidY)
        stateDirect.putFloat(56, prevHipMidX)
        stateDirect.putFloat(60, prevHipMidY)
        stateDirect.putFloat(64, emaHipVx2)
        stateDirect.putFloat(68, emaHipVy2)
        stateDirect.putFloat(72, prevHipNorm)
        stateDirect.putFloat(76, prevAnkleNorm)
        stateDirect.putFloat(80, prevHipVel)
        stateDirect.putFloat(84, prevAnkleVel)
        stateDirect.putFloat(88, prevLAnkNorm)
        stateDirect.putFloat(92, prevRAnkNorm)
        stateDirect.putFloat(96, prevLAnkVel)
        stateDirect.putFloat(100, prevRAnkVel)
        stateDirect.putFloat(104, prevAnkleAccel)
        stateDirect.putFloat(108, lastDtSec)
        for (slot in 0 until 4) {
            val base = 112 + slot * 8
            stateDirect.putFloat(base, s.footXPrev[slot])
            stateDirect.putFloat(base + 4, s.footDxPrev[slot])
        }
        for (i in 0 until 5) {
            stateDirect.putFloat(144 + i * 4, s.sgHip[i])
            stateDirect.putFloat(164 + i * 4, s.sgAnk[i])
            stateDirect.putFloat(184 + i * 4, s.sgLAnk[i])
            stateDirect.putFloat(204 + i * 4, s.sgRAnk[i])
        }
        for (i in 0 until JVF8_NUM_LANDMARKS) {
            stateDirect.putFloat(224 + i * 4, s.lastX[i])
            stateDirect.putFloat(292 + i * 4, s.lastY[i])
            stateDirect.putFloat(360 + i * 4, s.lastZ[i])
            stateDirect.putInt(428 + i * 4, s.drops[i])
        }
        for (off in 496 until JVF8_STATE_BYTES step 4) {
            stateDirect.putInt(off, 0)
        }

        // Encode output
        for (i in 0 until JVF8_NUM_CHANNELS) {
            outDirect.putFloat(i * 4, s.ch[i])
        }
        outDirect.putFloat(JVF8_OUT_TORSO_SCALE_OFFSET, scale)
        outDirect.putFloat(JVF8_OUT_LEG_SCALE_OFFSET, legScale)
        outDirect.putFloat(JVF8_OUT_MEAN_DISTAL_CONF_OFFSET, meanDistal)
        outDirect.putFloat(JVF8_OUT_LAST_DT_SEC_OFFSET, lastDtSec)
        outDirect.putFloat(JVF8_OUT_HIP_VEL_OFFSET, hipVelOut)
        outDirect.putFloat(JVF8_OUT_HIP_ACCEL_OFFSET, hipAccelOut)
        outDirect.putFloat(JVF8_OUT_ANKLE_VEL_OFFSET, ankVelOut)
        outDirect.putFloat(JVF8_OUT_ANKLE_ACCEL_OFFSET, ankAccelOut)
        outDirect.putFloat(JVF8_OUT_ANKLE_JERK_OFFSET, ankJerkOut)
        outDirect.putFloat(JVF8_OUT_LANDING_ASYM_OFFSET, asym)
        outDirect.putFloat(JVF8_OUT_WRIST_Z_OFFSET, wristZNorm)
        var outFlags = 0
        if (has3D) outFlags = outFlags or JVF8_OUT_FLAG_HAS_WORLD_3D
        if (yawRatio >= 0.34f) outFlags = outFlags or JVF8_OUT_FLAG_IS_FRONT_FACING
        if (tripFlag) outFlags = outFlags or JVF8_OUT_FLAG_IS_TRIP_JERK
        if (walkFlag) outFlags = outFlags or JVF8_OUT_FLAG_IS_WALKING_STEP
        outDirect.putInt(JVF8_OUT_FLAGS_OFFSET, outFlags)
        for (off in 144 until JVF8_OUT_BYTES step 4) {
            outDirect.putInt(off, 0)
        }
        return true
    }

    private fun jvf8RawDistalConf(inDirect: ByteBuffer, presentMask: Int, lmIdx: Int): Float {
        if ((presentMask and (1 shl lmIdx)) == 0) return 0f
        val c = inDirect.getFloat(JVF8_IN_LANDMARKS_OFFSET + lmIdx * 16 + 12)
        return if (c.isFinite()) c.coerceIn(0f, 1f) else 0f
    }

    private fun jvf8PushSg(
        s: Jvf8JvmScratch,
        sgCount: Int,
        hipVal: Float,
        ankVal: Float,
        lAnkVal: Float,
        rAnkVal: Float
    ): Int {
        if (sgCount < 5) {
            s.sgHip[sgCount] = hipVal
            s.sgAnk[sgCount] = ankVal
            s.sgLAnk[sgCount] = lAnkVal
            s.sgRAnk[sgCount] = rAnkVal
            return sgCount + 1
        }
        for (i in 0 until 4) {
            s.sgHip[i] = s.sgHip[i + 1]
            s.sgAnk[i] = s.sgAnk[i + 1]
            s.sgLAnk[i] = s.sgLAnk[i + 1]
            s.sgRAnk[i] = s.sgRAnk[i + 1]
        }
        s.sgHip[4] = hipVal
        s.sgAnk[4] = ankVal
        s.sgLAnk[4] = lAnkVal
        s.sgRAnk[4] = rAnkVal
        return 5
    }

    // =========================================================================
    // v10-M3 Priority 2: Trick Kinematic Gate SSoT (Live + Studio)
    // =========================================================================
    const val EB2D_IN_BYTES = 80
    const val STUDIO_MOVE_IN_BYTES = 72
    const val TRICK_FACTOR_IN_BYTES = 96
    const val TRICK_FACTOR_OUT_BYTES = 96

    const val TRICK_FACTOR_IN_FLIGHT_MS_OFFSET = 0
    const val TRICK_FACTOR_IN_JUMP_GAP_MS_OFFSET = 8
    const val TRICK_FACTOR_IN_JUMP_AMP_OFFSET = 16
    const val TRICK_FACTOR_IN_ROLLING_AMP_OFFSET = 20
    const val TRICK_FACTOR_IN_AUDIO_BURSTS_OFFSET = 24
    const val TRICK_FACTOR_IN_VISUAL_PASSES_OFFSET = 28
    const val TRICK_FACTOR_IN_FLAGS_OFFSET = 32
    const val TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET = 36
    const val TRICK_FACTOR_IN_ARM_LOGITS_OFFSET = 48
    const val TRICK_FACTOR_IN_LEG_LOGITS_OFFSET = 64
    const val TRICK_FACTOR_IN_NEURAL_ROPE_IDX_OFFSET = 84
    const val TRICK_FACTOR_IN_NEURAL_ROPE_LOGIT_OFFSET = 88

    const val TRICK_FACTOR_OUT_TOP1_MOVE_OFFSET = 0
    const val TRICK_FACTOR_OUT_TOP1_CONF_OFFSET = 4
    const val TRICK_FACTOR_OUT_TOP2_MOVE_OFFSET = 8
    const val TRICK_FACTOR_OUT_TOP2_CONF_OFFSET = 12
    const val TRICK_FACTOR_OUT_ARM_FACTOR_OFFSET = 16
    const val TRICK_FACTOR_OUT_LEG_FACTOR_OFFSET = 20
    const val TRICK_FACTOR_OUT_MULT_FACTOR_OFFSET = 24
    const val TRICK_FACTOR_OUT_RELEASE_FACTOR_OFFSET = 28
    const val TRICK_FACTOR_OUT_FLAGS_OFFSET = 32
    const val TRICK_FACTOR_OUT_ARM_LOG_ODDS_OFFSET = 36
    const val TRICK_FACTOR_OUT_LEG_LOG_ODDS_OFFSET = 56
    const val TRICK_FACTOR_OUT_MULT_LOG_ODDS_OFFSET = 76
    const val TRICK_FACTOR_OUT_REL_LOG_ODDS_OFFSET = 88

    private val eb2dScratchDirect: ThreadLocal<ByteBuffer> = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(EB2D_IN_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    }
    private val studioMoveScratchDirect: ThreadLocal<ByteBuffer> = ThreadLocal.withInitial {
        ByteBuffer.allocateDirect(STUDIO_MOVE_IN_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    }

    private class TrickFactorJvmScratch {
        val ropeLogits = FloatArray(3)
        val armLogits = FloatArray(4)
        val legLogits = FloatArray(5)
        val armLogOdds = FloatArray(5)
        val legLogOdds = FloatArray(5)
        val multLogOdds = FloatArray(3)
        val relLogOdds = FloatArray(2)
    }

    private val trickFactorJvmScratch: ThreadLocal<TrickFactorJvmScratch> = ThreadLocal.withInitial {
        TrickFactorJvmScratch()
    }

    fun classifyMultiplicity(
        flightMs: Long,
        jumpAmplitude: Float,
        rollingJumpAmp: Float,
        multiPassEvidence: Int,
        neuralReady: Boolean = false,
        neuralRopeIdx: Int = 0,
        neuralRopeLogit: Float = 0f
    ): Int {
        if (isNativeLoaded.get()) {
            return nativeClassifyMultiplicity(
                flightMs,
                jumpAmplitude,
                rollingJumpAmp,
                multiPassEvidence,
                neuralReady,
                neuralRopeIdx,
                neuralRopeLogit
            )
        }
        return classifyMultiplicityJvm(
            flightMs,
            jumpAmplitude,
            rollingJumpAmp,
            multiPassEvidence,
            neuralReady,
            neuralRopeIdx,
            neuralRopeLogit
        )
    }

    private fun classifyMultiplicityJvm(
        flightMs: Long,
        jumpAmplitude: Float,
        rollingJumpAmp: Float,
        multiPassEvidence: Int,
        neuralReady: Boolean,
        neuralRopeIdx: Int,
        neuralRopeLogit: Float
    ): Int {
        if (flightMs < 0L) return 0
        val safeAmp = if (jumpAmplitude.isFinite() && jumpAmplitude > 0f) jumpAmplitude else 0f
        val safeBase = if (rollingJumpAmp.isFinite()) max(rollingJumpAmp, 0.06f) else 0.08f
        val rawRatio = safeAmp / safeBase
        val ampRatio = if (rawRatio.isFinite()) rawRatio else 0f
        val safeLogit = if (neuralRopeLogit.isFinite()) neuralRopeLogit else 0f

        val isTriple = (flightMs >= 460L && multiPassEvidence >= 3 && safeAmp >= 0.16f && ampRatio >= 1.85f) ||
            (flightMs >= 500L && safeAmp >= 0.16f && ampRatio >= 2.05f) ||
            (neuralReady && neuralRopeIdx == 2 && safeLogit > 1.2f && flightMs >= 460L)
        if (isTriple) return 2

        val isDouble = (flightMs >= 240L && multiPassEvidence >= 2 && safeAmp >= 0.10f && ampRatio >= 1.38f) ||
            (flightMs >= 310L && (multiPassEvidence >= 2 || (safeAmp >= 0.10f && ampRatio >= 1.62f))) ||
            (neuralReady && neuralRopeIdx == 1 && safeLogit > 1.0f && ampRatio >= 1.35f)
        return if (isDouble) 1 else 0
    }

    private fun isArmTuckedBehindHip2dJvm(
        shX: Float,
        shY: Float,
        elbX: Float,
        elbY: Float,
        wrX: Float,
        wrY: Float,
        hipMidX: Float,
        torsoScale: Float
    ): Boolean {
        if (!shX.isFinite() || !shY.isFinite() || !elbX.isFinite() || !elbY.isFinite() ||
            !wrX.isFinite() || !wrY.isFinite() || !hipMidX.isFinite() ||
            !torsoScale.isFinite() || torsoScale <= 0f
        ) {
            return false
        }
        val upperArmLen = hypot((elbX - shX).toDouble(), (elbY - shY).toDouble()).toFloat()
        val forearmLen = hypot((wrX - elbX).toDouble(), (wrY - elbY).toDouble()).toFloat()
        if (upperArmLen < torsoScale * 0.15f) return false
        val foreshortened = (forearmLen / max(upperArmLen, 1e-3f)) <= 0.78f
        val shoulderSide = shX - hipMidX
        val wristSide = wrX - hipMidX
        val crossedBehind = (shoulderSide * wristSide) < 0f &&
            abs(wristSide) >= torsoScale * 0.12f &&
            abs(wristSide) <= torsoScale * 0.65f
        val elbowNearTorso = abs(elbX - hipMidX) <= torsoScale * 0.55f
        return foreshortened && crossedBehind && elbowNearTorso
    }

    fun evaluateEb2dGeometryDirect(inDirect: ByteBuffer): Int {
        if (!inDirect.isDirect || inDirect.order() != ByteOrder.LITTLE_ENDIAN || inDirect.capacity() < EB2D_IN_BYTES) {
            return -3
        }
        if (isNativeLoaded.get()) {
            return nativeEvaluateEb2dGeometryDirect(inDirect)
        }
        val flags = inDirect.getInt(0)
        val ok = evaluateEb2dGeometryJvm(
            yawOrFrontOk = (flags and 1) != 0,
            allowOcclusionFallback = (flags and 2) != 0,
            lShX = inDirect.getFloat(4),
            lShY = inDirect.getFloat(8),
            lElbX = inDirect.getFloat(12),
            lElbY = inDirect.getFloat(16),
            lWrX = inDirect.getFloat(20),
            lWrY = inDirect.getFloat(24),
            lWrConf = inDirect.getFloat(28),
            rShX = inDirect.getFloat(32),
            rShY = inDirect.getFloat(36),
            rElbX = inDirect.getFloat(40),
            rElbY = inDirect.getFloat(44),
            rWrX = inDirect.getFloat(48),
            rWrY = inDirect.getFloat(52),
            rWrConf = inDirect.getFloat(56),
            hipMidX = inDirect.getFloat(60),
            hipMidY = inDirect.getFloat(64),
            torsoScale = inDirect.getFloat(68),
            wristSpanNorm = inDirect.getFloat(72)
        )
        return if (ok) 1 else 0
    }

    fun evaluateEb2dGeometry(
        yawOrFrontOk: Boolean,
        allowOcclusionFallback: Boolean,
        lShX: Float,
        lShY: Float,
        lElbX: Float,
        lElbY: Float,
        lWrX: Float,
        lWrY: Float,
        lWrConf: Float,
        rShX: Float,
        rShY: Float,
        rElbX: Float,
        rElbY: Float,
        rWrX: Float,
        rWrY: Float,
        rWrConf: Float,
        hipMidX: Float,
        hipMidY: Float,
        torsoScale: Float,
        wristSpanNorm: Float
    ): Boolean {
        if (isNativeLoaded.get()) {
            val buf = eb2dScratchDirect.get()
            if (buf != null) {
                var flags = 0
                if (yawOrFrontOk) flags = flags or 1
                if (allowOcclusionFallback) flags = flags or 2
                buf.putInt(0, flags)
                buf.putFloat(4, lShX)
                buf.putFloat(8, lShY)
                buf.putFloat(12, lElbX)
                buf.putFloat(16, lElbY)
                buf.putFloat(20, lWrX)
                buf.putFloat(24, lWrY)
                buf.putFloat(28, lWrConf)
                buf.putFloat(32, rShX)
                buf.putFloat(36, rShY)
                buf.putFloat(40, rElbX)
                buf.putFloat(44, rElbY)
                buf.putFloat(48, rWrX)
                buf.putFloat(52, rWrY)
                buf.putFloat(56, rWrConf)
                buf.putFloat(60, hipMidX)
                buf.putFloat(64, hipMidY)
                buf.putFloat(68, torsoScale)
                buf.putFloat(72, wristSpanNorm)
                buf.putInt(76, 0)
                val res = nativeEvaluateEb2dGeometryDirect(buf)
                if (res >= 0) return res == 1
            }
        }
        return evaluateEb2dGeometryJvm(
            yawOrFrontOk, allowOcclusionFallback,
            lShX, lShY, lElbX, lElbY, lWrX, lWrY, lWrConf,
            rShX, rShY, rElbX, rElbY, rWrX, rWrY, rWrConf,
            hipMidX, hipMidY, torsoScale, wristSpanNorm
        )
    }

    private fun evaluateEb2dGeometryJvm(
        yawOrFrontOk: Boolean,
        allowOcclusionFallback: Boolean,
        lShX: Float,
        lShY: Float,
        lElbX: Float,
        lElbY: Float,
        lWrX: Float,
        lWrY: Float,
        lWrConf: Float,
        rShX: Float,
        rShY: Float,
        rElbX: Float,
        rElbY: Float,
        rWrX: Float,
        rWrY: Float,
        rWrConf: Float,
        hipMidX: Float,
        hipMidY: Float,
        torsoScale: Float,
        wristSpanNorm: Float
    ): Boolean {
        if (!yawOrFrontOk || !lWrX.isFinite() || !lWrY.isFinite() || !rWrX.isFinite() || !rWrY.isFinite() ||
            !hipMidX.isFinite() || !hipMidY.isFinite() || !torsoScale.isFinite() || torsoScale <= 0f ||
            !wristSpanNorm.isFinite()
        ) {
            return false
        }
        val bothSameSide = (lWrX > hipMidX && rWrX > hipMidX) || (lWrX < hipMidX && rWrX < hipMidX)
        val narrowWristX = wristSpanNorm < 0.56f
        val bothNearHipHeight = abs(lWrY - hipMidY) <= torsoScale * 0.45f &&
            abs(rWrY - hipMidY) <= torsoScale * 0.45f
        val leftBehind = isArmTuckedBehindHip2dJvm(lShX, lShY, lElbX, lElbY, lWrX, lWrY, hipMidX, torsoScale)
        val rightBehind = isArmTuckedBehindHip2dJvm(rShX, rShY, rElbX, rElbY, rWrX, rWrY, hipMidX, torsoScale)
        val occluded = allowOcclusionFallback && lWrConf.isFinite() && rWrConf.isFinite() &&
            ((lWrConf < 0.65f && rWrConf >= 0.78f) || (rWrConf < 0.65f && lWrConf >= 0.78f))
        return bothSameSide && narrowWristX && bothNearHipHeight && (leftBehind || rightBehind || occluded)
    }

    fun resolveStudioOnnxMoveDirect(inDirect: ByteBuffer): Int {
        if (!inDirect.isDirect || inDirect.order() != ByteOrder.LITTLE_ENDIAN || inDirect.capacity() < STUDIO_MOVE_IN_BYTES) {
            return -3
        }
        if (isNativeLoaded.get()) {
            return nativeResolveStudioOnnxMoveDirect(inDirect)
        }
        val s = trickFactorJvmScratch.get() ?: return 0
        val cycleDtMs = inDirect.getLong(0)
        val fallbackMove = inDirect.getInt(8)
        val flags = inDirect.getInt(12)
        val hasRope = (flags and 2) != 0
        val hasArm = (flags and 4) != 0
        val hasLeg = (flags and 8) != 0
        if (hasRope) {
            for (i in 0 until 3) s.ropeLogits[i] = inDirect.getFloat(16 + i * 4)
        }
        if (hasArm) {
            for (i in 0 until 4) s.armLogits[i] = inDirect.getFloat(28 + i * 4)
        }
        if (hasLeg) {
            for (i in 0 until 5) s.legLogits[i] = inDirect.getFloat(44 + i * 4)
        }
        return resolveStudioOnnxMoveJvm(
            fallbackMoveOrdinal = fallbackMove,
            cycleDtMs = cycleDtMs,
            isDegradedFallback = (flags and 1) != 0,
            ropeMultLogits = if (hasRope) s.ropeLogits else null,
            armLogits = if (hasArm) s.armLogits else null,
            legLogits = if (hasLeg) s.legLogits else null
        )
    }

    fun resolveStudioOnnxMove(
        fallbackMoveOrdinal: Int,
        cycleDtMs: Long,
        isDegradedFallback: Boolean,
        ropeMultLogits: FloatArray?,
        armLogits: FloatArray?,
        legLogits: FloatArray?
    ): Int {
        if (isNativeLoaded.get()) {
            val buf = studioMoveScratchDirect.get()
            if (buf != null) {
                var flags = 0
                if (isDegradedFallback) flags = flags or 1
                if (ropeMultLogits != null && ropeMultLogits.size >= 3) {
                    flags = flags or 2
                    for (i in 0 until 3) buf.putFloat(16 + i * 4, ropeMultLogits[i])
                }
                if (armLogits != null && armLogits.size >= 4) {
                    flags = flags or 4
                    for (i in 0 until 4) buf.putFloat(28 + i * 4, armLogits[i])
                }
                if (legLogits != null && legLogits.size >= 5) {
                    flags = flags or 8
                    for (i in 0 until 5) buf.putFloat(44 + i * 4, legLogits[i])
                }
                buf.putLong(0, cycleDtMs)
                buf.putInt(8, fallbackMoveOrdinal)
                buf.putInt(12, flags)
                buf.putLong(64, 0L)
                val res = nativeResolveStudioOnnxMoveDirect(buf)
                if (res >= 0) return res
            }
        }
        return resolveStudioOnnxMoveJvm(
            fallbackMoveOrdinal, cycleDtMs, isDegradedFallback,
            ropeMultLogits, armLogits, legLogits
        )
    }

    private fun resolveStudioOnnxMoveJvm(
        fallbackMoveOrdinal: Int,
        cycleDtMs: Long,
        isDegradedFallback: Boolean,
        ropeMultLogits: FloatArray?,
        armLogits: FloatArray?,
        legLogits: FloatArray?
    ): Int {
        val rawFb = if (fallbackMoveOrdinal in 0..18) fallbackMoveOrdinal else 0
        val tooShortMulti = (cycleDtMs in 1L..579L && rawFb == 5) ||
            (cycleDtMs in 1L..489L && (rawFb == 4 || rawFb == 10))
        val safeFallback = if (tooShortMulti) 0 else rawFb
        if (isDegradedFallback) return safeFallback

        val allowTu = cycleDtMs >= 580L
        val allowDu = cycleDtMs >= 490L
        if (ropeMultLogits != null && ropeMultLogits.size >= 3) {
            val r0 = if (ropeMultLogits[0].isFinite()) ropeMultLogits[0] else 0f
            val r1 = if (ropeMultLogits[1].isFinite()) ropeMultLogits[1] else 0f
            val r2 = if (ropeMultLogits[2].isFinite()) ropeMultLogits[2] else 0f
            if (allowTu && r2 > 1.2f && r2 >= r1 && r2 >= r0) return 5
            if (allowDu && r1 > 1.0f && r1 >= r0) return 4
        }
        if (safeFallback == 0) return 0

        if (armLogits != null && armLogits.size >= 4) {
            val a0 = if (armLogits[0].isFinite()) armLogits[0] else 0f
            val a1 = if (armLogits[1].isFinite()) armLogits[1] else 0f
            val a2 = if (armLogits[2].isFinite()) armLogits[2] else 0f
            val a3 = if (armLogits[3].isFinite()) armLogits[3] else 0f
            val crossLogit = max(a1, a2)
            if (crossLogit > 1.1f && crossLogit >= a0 && crossLogit >= a3) {
                if (safeFallback == 8) return 8
                if (safeFallback == 3 || safeFallback == 10) return safeFallback
            }
            if (a3 > 1.1f && a3 >= a0 && safeFallback == 7) return 7
        }

        if (legLogits != null && legLogits.size >= 5) {
            var bestIdx = 0
            var bestVal = if (legLogits[0].isFinite()) legLogits[0] else 0f
            for (k in 1..4) {
                val v = if (legLogits[k].isFinite()) legLogits[k] else Float.NEGATIVE_INFINITY
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = k
                }
            }
            if (bestIdx != 0 && bestVal > 1.1f) {
                val candidate = when (bestIdx) {
                    1 -> 1
                    2 -> 6
                    3 -> 2
                    4 -> 11
                    else -> 0
                }
                if (candidate == safeFallback) return candidate
            }
        }
        return safeFallback
    }

    fun resolveTrickFactorizedDirect(inDirect: ByteBuffer, outDirect: ByteBuffer): Boolean {
        if (!inDirect.isDirect || !outDirect.isDirect) return false
        if (inDirect.order() != ByteOrder.LITTLE_ENDIAN || outDirect.order() != ByteOrder.LITTLE_ENDIAN) {
            return false
        }
        if (inDirect.capacity() < TRICK_FACTOR_IN_BYTES || outDirect.capacity() < TRICK_FACTOR_OUT_BYTES) {
            return false
        }
        if (inDirect === outDirect) return false
        if (isNativeLoaded.get()) {
            return nativeResolveTrickFactorizedDirect(inDirect, outDirect) == 1
        }
        val s = trickFactorJvmScratch.get() ?: return false
        return resolveTrickFactorizedJvm(inDirect, outDirect, s)
    }

    private fun trickSigmoidJvm(x: Float): Float {
        if (!x.isFinite()) return 0.5f
        val clamped = x.coerceIn(-12f, 12f)
        return (1.0 / (1.0 + exp(-clamped.toDouble()))).toFloat()
    }

    private fun trickSanitizeLogitJvm(v: Float): Float =
        if (v.isFinite()) v.coerceIn(-5f, 5f) else 0f

    private fun trickArgmaxJvm(arr: FloatArray, len: Int): Int {
        var best = 0
        var bestVal = if (arr[0].isFinite()) arr[0] else Float.NEGATIVE_INFINITY
        for (i in 1 until len) {
            val v = arr[i]
            if (v.isFinite() && v > bestVal) {
                bestVal = v
                best = i
            }
        }
        return best
    }

    private fun resolveTrickFactorizedJvm(
        inDirect: ByteBuffer,
        outDirect: ByteBuffer,
        s: TrickFactorJvmScratch
    ): Boolean {
        val flightMs = inDirect.getLong(TRICK_FACTOR_IN_FLIGHT_MS_OFFSET)
        val jumpGapMs = inDirect.getLong(TRICK_FACTOR_IN_JUMP_GAP_MS_OFFSET)
        val jumpAmp = inDirect.getFloat(TRICK_FACTOR_IN_JUMP_AMP_OFFSET)
        val rollingAmp = inDirect.getFloat(TRICK_FACTOR_IN_ROLLING_AMP_OFFSET)
        val audioBursts = inDirect.getInt(TRICK_FACTOR_IN_AUDIO_BURSTS_OFFSET)
        val visualPasses = inDirect.getInt(TRICK_FACTOR_IN_VISUAL_PASSES_OFFSET)
        val flags = inDirect.getInt(TRICK_FACTOR_IN_FLAGS_OFFSET)
        val neuralRopeIdx = inDirect.getInt(TRICK_FACTOR_IN_NEURAL_ROPE_IDX_OFFSET)
        val neuralRopeLogit = inDirect.getFloat(TRICK_FACTOR_IN_NEURAL_ROPE_LOGIT_OFFSET)

        val hadCross = (flags and (1 shl 0)) != 0
        val hadHighKnee = (flags and (1 shl 1)) != 0
        val hadToad = (flags and (1 shl 2)) != 0
        val hadSideSwing = (flags and (1 shl 3)) != 0
        val hadHeelToe = (flags and (1 shl 4)) != 0
        val hadBoxer = (flags and (1 shl 5)) != 0
        val hadSkiers = (flags and (1 shl 6)) != 0
        val hadEb = (flags and (1 shl 7)) != 0
        val hadMicRelease = (flags and (1 shl 8)) != 0
        val cadenceDropped = (flags and (1 shl 9)) != 0
        val neuralReady = (flags and (1 shl 10)) != 0
        val hasRopeLogits = (flags and (1 shl 11)) != 0
        val hasArmLogits = (flags and (1 shl 12)) != 0
        val hasLegLogits = (flags and (1 shl 13)) != 0

        val multiPass = max(audioBursts, visualPasses)
        val safeAmp = if (jumpAmp.isFinite() && jumpAmp > 0f) jumpAmp else 0f
        val safeBase = if (rollingAmp.isFinite()) max(rollingAmp, 0.06f) else 0.08f
        val rawRatio = safeAmp / safeBase
        val ampRatio = if (rawRatio.isFinite()) rawRatio else 0f

        var loSingle = 0.4f
        var loDouble = -1.6f
        var loTriple = -2.6f
        if (flightMs >= 240L) {
            loDouble += ((flightMs - 240L).toFloat() / 90f).coerceIn(0f, 1.8f)
        }
        if (ampRatio >= 1.38f) {
            loDouble += ((ampRatio - 1.38f) * 2.4f).coerceIn(0f, 1.8f)
        }
        if (multiPass >= 2) {
            loDouble += 1.6f
            loSingle -= 0.8f
        }
        if (flightMs >= 460L) {
            loTriple += ((flightMs - 460L).toFloat() / 80f).coerceIn(0f, 2.2f)
        }
        if (ampRatio >= 1.85f) {
            loTriple += ((ampRatio - 1.85f) * 2.5f).coerceIn(0f, 2.0f)
        }
        if (multiPass >= 3) {
            loTriple += 2.2f
            loDouble -= 0.4f
        }
        if (neuralReady && hasRopeLogits) {
            val r0 = inDirect.getFloat(TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET)
            val r1 = inDirect.getFloat(TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET + 4)
            val r2 = inDirect.getFloat(TRICK_FACTOR_IN_ROPE_LOGITS_OFFSET + 8)
            loSingle += (if (r0.isFinite()) r0.coerceIn(-4f, 4f) else 0f) * 0.45f
            loDouble += (if (r1.isFinite()) r1.coerceIn(-4f, 4f) else 0f) * 0.65f
            loTriple += (if (r2.isFinite()) r2.coerceIn(-4f, 4f) else 0f) * 0.70f
        }
        s.multLogOdds[0] = loSingle
        s.multLogOdds[1] = loDouble
        s.multLogOdds[2] = loTriple

        val multFactor = classifyMultiplicityJvm(
            flightMs, jumpAmp, rollingAmp, multiPass, neuralReady, neuralRopeIdx, neuralRopeLogit
        )
        val isTripleUnder = multFactor == 2 && (jumpGapMs <= 0L || jumpGapMs >= 580L) && flightMs >= 420L
        val isDoubleUnder = !isTripleUnder && multFactor == 1 &&
            (jumpGapMs <= 0L || jumpGapMs >= 490L || (flightMs >= 300L && jumpGapMs >= 380L))

        s.armLogOdds[0] = 0.25f
        s.armLogOdds[1] = -1.40f
        s.armLogOdds[2] = -1.60f
        s.armLogOdds[3] = -1.50f
        s.armLogOdds[4] = -1.80f
        if (hadCross) s.armLogOdds[1] += 3.10f
        if (hadEb) s.armLogOdds[2] += 3.50f
        if (hadSideSwing && !hadEb) s.armLogOdds[3] += 2.95f
        if (hadToad) s.armLogOdds[4] += 3.80f
        if (neuralReady && hasArmLogits) {
            val nOpen = trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_ARM_LOGITS_OFFSET))
            val nCross = trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_ARM_LOGITS_OFFSET + 4))
            val nEb = trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_ARM_LOGITS_OFFSET + 8))
            val nSide = trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_ARM_LOGITS_OFFSET + 12))
            s.armLogOdds[0] += nOpen * 0.40f
            if (hadCross || hadEb) s.armLogOdds[1] += max(nCross, nEb) * 1.35f
            if (hadEb) s.armLogOdds[2] += nEb * 1.15f
            if (hadSideSwing && !hadEb) s.armLogOdds[3] += nSide * 1.25f
        }
        val armFactor = trickArgmaxJvm(s.armLogOdds, 5)

        s.legLogOdds[0] = 0.25f
        s.legLogOdds[1] = -1.30f
        s.legLogOdds[2] = -1.40f
        s.legLogOdds[3] = -1.45f
        s.legLogOdds[4] = -1.45f
        if (hadBoxer) s.legLogOdds[1] += 2.60f
        if (hadHighKnee) s.legLogOdds[2] += 2.85f
        if (hadHeelToe) s.legLogOdds[3] += 3.00f
        if (hadSkiers) s.legLogOdds[4] += 2.75f
        if (neuralReady && hasLegLogits) {
            s.legLogOdds[0] += trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_LEG_LOGITS_OFFSET)) * 0.40f
            if (hadBoxer) s.legLogOdds[1] += trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_LEG_LOGITS_OFFSET + 4)) * 1.25f
            if (hadHighKnee) s.legLogOdds[2] += trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_LEG_LOGITS_OFFSET + 8)) * 1.30f
            if (hadHeelToe) s.legLogOdds[3] += trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_LEG_LOGITS_OFFSET + 12)) * 1.35f
            if (hadSkiers) s.legLogOdds[4] += trickSanitizeLogitJvm(inDirect.getFloat(TRICK_FACTOR_IN_LEG_LOGITS_OFFSET + 16)) * 1.30f
        }
        val legFactor = trickArgmaxJvm(s.legLogOdds, 5)

        s.relLogOdds[0] = 0.50f
        s.relLogOdds[1] = -1.80f
        if (hadMicRelease) {
            s.relLogOdds[1] += 2.40f
            if (cadenceDropped || audioBursts == 0) s.relLogOdds[1] += 1.20f
        }
        val relFactor = trickArgmaxJvm(s.relLogOdds, 2)
        val isMicRelease = relFactor == 1

        var top1Move = 0
        var top1Conf = 0.40f
        var top2Move = 0
        var top2Conf = 0.40f

        val anyCross = hadEb || hadCross
        for (step in 0 until 10) {
            var mv = -1
            var rawScore = 0f
            when (step) {
                0 -> if (isTripleUnder) { mv = 5; rawScore = max(0.94f, trickSigmoidJvm(s.multLogOdds[2])) }
                1 -> if (isDoubleUnder && anyCross) {
                    val duSc = max(0.90f, min(trickSigmoidJvm(s.multLogOdds[1]), 0.98f))
                    mv = 10; rawScore = max(0.92f, duSc + 0.015f)
                }
                2 -> if (isDoubleUnder) { mv = 4; rawScore = max(0.90f, min(trickSigmoidJvm(s.multLogOdds[1]), 0.98f)) }
                3 -> if (hadToad) { mv = 8; rawScore = max(0.88f, trickSigmoidJvm(s.armLogOdds[4])) }
                4 -> if (hadEb) { mv = 3; rawScore = max(0.88f, trickSigmoidJvm(s.armLogOdds[2])) }
                else if (hadCross) { mv = 3; rawScore = max(0.86f, trickSigmoidJvm(s.armLogOdds[1])) }
                5 -> if (hadSideSwing) { mv = 7; rawScore = max(0.82f, trickSigmoidJvm(s.armLogOdds[3])) }
                6 -> if (hadHeelToe) { mv = 2; rawScore = max(0.80f, trickSigmoidJvm(s.legLogOdds[3])) }
                7 -> if (hadHighKnee) { mv = 6; rawScore = max(0.78f, trickSigmoidJvm(s.legLogOdds[2])) }
                8 -> if (hadSkiers) { mv = 11; rawScore = max(0.76f, trickSigmoidJvm(s.legLogOdds[4])) }
                9 -> if (hadBoxer) { mv = 1; rawScore = max(0.74f, trickSigmoidJvm(s.legLogOdds[1])) }
            }
            if (mv >= 0) {
                val sc = if (rawScore.isFinite()) rawScore.coerceIn(0f, 0.99f) else 0f
                if (sc > top1Conf) {
                    top2Move = top1Move
                    top2Conf = top1Conf
                    top1Move = mv
                    top1Conf = sc
                } else if (sc > top2Conf || top2Move == top1Move) {
                    top2Move = mv
                    top2Conf = sc
                }
            }
        }

        outDirect.putInt(TRICK_FACTOR_OUT_TOP1_MOVE_OFFSET, top1Move)
        outDirect.putFloat(TRICK_FACTOR_OUT_TOP1_CONF_OFFSET, top1Conf)
        outDirect.putInt(TRICK_FACTOR_OUT_TOP2_MOVE_OFFSET, top2Move)
        outDirect.putFloat(TRICK_FACTOR_OUT_TOP2_CONF_OFFSET, top2Conf)
        outDirect.putInt(TRICK_FACTOR_OUT_ARM_FACTOR_OFFSET, armFactor)
        outDirect.putInt(TRICK_FACTOR_OUT_LEG_FACTOR_OFFSET, legFactor)
        outDirect.putInt(TRICK_FACTOR_OUT_MULT_FACTOR_OFFSET, multFactor)
        outDirect.putInt(TRICK_FACTOR_OUT_RELEASE_FACTOR_OFFSET, relFactor)
        var outFlags = 0
        if (isDoubleUnder) outFlags = outFlags or 1
        if (isTripleUnder) outFlags = outFlags or 2
        if (isMicRelease) outFlags = outFlags or 4
        outDirect.putInt(TRICK_FACTOR_OUT_FLAGS_OFFSET, outFlags)
        for (i in 0 until 5) outDirect.putFloat(TRICK_FACTOR_OUT_ARM_LOG_ODDS_OFFSET + i * 4, s.armLogOdds[i])
        for (i in 0 until 5) outDirect.putFloat(TRICK_FACTOR_OUT_LEG_LOG_ODDS_OFFSET + i * 4, s.legLogOdds[i])
        for (i in 0 until 3) outDirect.putFloat(TRICK_FACTOR_OUT_MULT_LOG_ODDS_OFFSET + i * 4, s.multLogOdds[i])
        for (i in 0 until 2) outDirect.putFloat(TRICK_FACTOR_OUT_REL_LOG_ODDS_OFFSET + i * 4, s.relLogOdds[i])
        return true
    }

    // =========================================================================
    // v10-M3 Priority 3: SessionConsensusGate & Online ModeDecoder SSoT
    // =========================================================================
    const val CONSENSUS_FEAT8_STRIDE = 8
    const val CONSENSUS_SPLIT_PARAMS_BYTES = 40
    const val CONSENSUS_PEAK_PARAMS_BYTES = 56

    const val MODE_DECODER_STATE_BYTES = 96
    const val MODE_DECODER_IN_BYTES = 40
    const val MODE_DECODER_OUT_BYTES = 40
    private const val MODE_DECODER_STATE_MAGIC = 0x4D444543

    const val DECODER_EVENT_NONE = 0
    const val DECODER_EVENT_JUMP = 1
    const val DECODER_EVENT_TRIP = 2

    const val DECODER_SOURCE_VISION = 0
    const val DECODER_SOURCE_AUDIO = 1
    const val DECODER_SOURCE_FUSED = 2

    private val peakSelectScoresDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val peakSelectTsDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()
    private val peakSelectOutDirect: ThreadLocal<ByteBuffer?> = ThreadLocal()

    private fun consensusFeatAt(feat8Buf: ByteBuffer, frameIdx: Int, slot: Int): Float =
        feat8Buf.getFloat((frameIdx * CONSENSUS_FEAT8_STRIDE + slot) * 4)

    private fun consensusAudioSupportDirect(feat8Buf: ByteBuffer, frameIdx: Int): Boolean {
        val ch16 = consensusFeatAt(feat8Buf, frameIdx, 6)
        val ch17 = consensusFeatAt(feat8Buf, frameIdx, 7)
        return ch16.isFinite() && ch17.isFinite() && ch16.toDouble() >= 0.60 && ch17.toDouble() >= 1.50
    }

    private fun consensusDeltaDirect(feat8Buf: ByteBuffer, idxA: Int, idxB: Int): Double {
        var result = 0.0
        for (slot in 0..2) {
            val va = consensusFeatAt(feat8Buf, idxA, slot)
            val vb = consensusFeatAt(feat8Buf, idxB, slot)
            if (!va.isFinite() || !vb.isFinite()) return 0.0
            val d = abs(va.toDouble() - vb.toDouble())
            if (d > result) result = d
        }
        return result
    }

    private fun consensusIdleDirect(
        feat8Buf: ByteBuffer,
        i: Int,
        start: Int,
        end: Int,
        threshold: Double
    ): Boolean {
        if (consensusAudioSupportDirect(feat8Buf, i)) return false
        if (end - start == 1) return 0.0 < threshold
        val d = when (i) {
            start -> consensusDeltaDirect(feat8Buf, i, i + 1)
            end - 1 -> consensusDeltaDirect(feat8Buf, i - 1, i)
            else -> min(consensusDeltaDirect(feat8Buf, i - 1, i), consensusDeltaDirect(feat8Buf, i, i + 1))
        }
        return d < threshold
    }

    private fun consensusAppendRangeDirect(
        outRangesDirect: ByteBuffer,
        sessionCount: Int,
        maxSessions: Int,
        start: Int,
        end: Int
    ): Int {
        if (start >= end || sessionCount >= maxSessions) return sessionCount
        outRangesDirect.putInt(sessionCount * 8, start)
        outRangesDirect.putInt(sessionCount * 8 + 4, end)
        return sessionCount + 1
    }

    private fun consensusSplitIdleDirect(
        feat8Buf: ByteBuffer,
        start: Int,
        end: Int,
        minActivityDelta: Double,
        minIdleFrames: Int,
        outRangesDirect: ByteBuffer,
        initialCount: Int,
        maxSessions: Int
    ): Int {
        var cnt = initialCount
        if (end - start < minIdleFrames) {
            return consensusAppendRangeDirect(outRangesDirect, cnt, maxSessions, start, end)
        }
        var current = start
        var i = start
        while (i < end) {
            if (!consensusIdleDirect(feat8Buf, i, start, end, minActivityDelta)) {
                i++
                continue
            }
            val runStart = i++
            while (i < end && consensusIdleDirect(feat8Buf, i, start, end, minActivityDelta)) i++
            if (i - runStart >= minIdleFrames) {
                cnt = consensusAppendRangeDirect(outRangesDirect, cnt, maxSessions, current, runStart)
                current = i
            }
        }
        return consensusAppendRangeDirect(outRangesDirect, cnt, maxSessions, current, end)
    }

    private fun consensusSplitConfDirect(
        feat8Buf: ByteBuffer,
        start: Int,
        end: Int,
        minPoseConf: Double,
        minLowConfFrames: Int,
        minActivityDelta: Double,
        minIdleFrames: Int,
        outRangesDirect: ByteBuffer,
        initialCount: Int,
        maxSessions: Int
    ): Int {
        var cnt = initialCount
        var current = start
        var i = start
        while (i < end) {
            val c0 = consensusFeatAt(feat8Buf, i, 5)
            if (c0.isFinite() && c0.toDouble() >= minPoseConf) {
                i++
                continue
            }
            val runStart = i++
            while (i < end) {
                val ck = consensusFeatAt(feat8Buf, i, 5)
                if (ck.isFinite() && ck.toDouble() >= minPoseConf) break
                i++
            }
            if (i - runStart >= minLowConfFrames) {
                cnt = consensusSplitIdleDirect(
                    feat8Buf, current, runStart, minActivityDelta, minIdleFrames,
                    outRangesDirect, cnt, maxSessions
                )
                current = i
            }
        }
        return consensusSplitIdleDirect(
            feat8Buf, current, end, minActivityDelta, minIdleFrames,
            outRangesDirect, cnt, maxSessions
        )
    }

    const val MAX_CONSENSUS_FRAMES = 200_000

    fun consensusProminenceDirect(
        feat8Direct: ByteBuffer,
        start: Int,
        end: Int,
        slot: Int
    ): Double {
        if (!feat8Direct.isDirect || feat8Direct.order() != ByteOrder.LITTLE_ENDIAN ||
            start < 0 || start >= end || slot !in 0 until CONSENSUS_FEAT8_STRIDE ||
            feat8Direct.capacity().toLong() < end.toLong() * CONSENSUS_FEAT8_STRIDE.toLong() * 4L
        ) {
            return 0.0
        }
        for (i in start until end) {
            if (!consensusFeatAt(feat8Direct, i, slot).isFinite()) return 0.0
        }
        var minIndex = start
        var maxIndex = start
        for (i in start + 1 until end) {
            val v = consensusFeatAt(feat8Direct, i, slot)
            if (v < consensusFeatAt(feat8Direct, minIndex, slot)) minIndex = i
            if (v > consensusFeatAt(feat8Direct, maxIndex, slot)) maxIndex = i
        }
        var result = 0.0
        for (kind in 0..1) {
            val index = if (kind == 0) minIndex else maxIndex
            if (index > start && index < end - 1) {
                var left = if (kind == 0) Double.NEGATIVE_INFINITY else Double.POSITIVE_INFINITY
                var right = left
                for (i in start until end) {
                    val v = consensusFeatAt(feat8Direct, i, slot).toDouble()
                    if (i < index) left = if (kind == 0) max(left, v) else min(left, v)
                    else if (i > index) right = if (kind == 0) max(right, v) else min(right, v)
                }
                val value = consensusFeatAt(feat8Direct, index, slot).toDouble()
                val p = if (kind == 0) min(left - value, right - value) else min(value - left, value - right)
                if (p > result) result = p
            }
        }
        return if (result.isFinite()) result else 0.0
    }

    fun sessionConsensusSplitDirect(
        tsMsDirect: ByteBuffer,
        feat8Direct: ByteBuffer,
        frameCount: Int,
        paramsDirect: ByteBuffer,
        outRangesDirect: ByteBuffer
    ): Int {
        if (frameCount < 0 || frameCount > MAX_CONSENSUS_FRAMES) return -3
        if (!tsMsDirect.isDirect || !feat8Direct.isDirect || !paramsDirect.isDirect || !outRangesDirect.isDirect) {
            return -1
        }
        if (tsMsDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            feat8Direct.order() != ByteOrder.LITTLE_ENDIAN ||
            paramsDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            outRangesDirect.order() != ByteOrder.LITTLE_ENDIAN
        ) {
            return -3
        }
        if (paramsDirect.capacity() < CONSENSUS_SPLIT_PARAMS_BYTES) return -3
        if (outRangesDirect === tsMsDirect || outRangesDirect === feat8Direct || outRangesDirect === paramsDirect) {
            return -5
        }
        val maxGapMs = paramsDirect.getLong(0)
        val minPoseConf = paramsDirect.getDouble(8)
        val minActivityDelta = paramsDirect.getDouble(16)
        val minLowConfFrames = paramsDirect.getInt(24)
        val minIdleFrames = paramsDirect.getInt(28)
        val flags = paramsDirect.getInt(32)
        val useFeatures = (flags and 1) != 0
        if (maxGapMs <= 0L || minLowConfFrames <= 0 || minIdleFrames <= 0) return -3
        if (useFeatures && (!minPoseConf.isFinite() || !minActivityDelta.isFinite())) return -3
        if (frameCount == 0) return 0

        val reqTs = frameCount.toLong() * 8L
        val reqFeat = frameCount.toLong() * 32L
        if (tsMsDirect.capacity().toLong() < reqTs ||
            feat8Direct.capacity().toLong() < reqFeat ||
            outRangesDirect.capacity().toLong() < reqTs
        ) {
            return -3
        }
        if (isNativeLoaded.get()) {
            return nativeSessionConsensusSplitDirect(tsMsDirect, feat8Direct, frameCount, paramsDirect, outRangesDirect)
        }
        var sessionCount = 0
        var start = 0
        var i = 1
        while (i <= frameCount) {
            var boundary = i == frameCount
            if (!boundary) {
                val previous = tsMsDirect.getLong((i - 1) * 8)
                val current = tsMsDirect.getLong(i * 8)
                boundary = current <= previous ||
                    (previous <= Long.MAX_VALUE - maxGapMs && current > previous + maxGapMs)
            }
            if (boundary) {
                sessionCount = if (!useFeatures) {
                    consensusAppendRangeDirect(outRangesDirect, sessionCount, frameCount, start, i)
                } else {
                    consensusSplitConfDirect(
                        feat8Direct, start, i, minPoseConf, minLowConfFrames,
                        minActivityDelta, minIdleFrames, outRangesDirect, sessionCount, frameCount
                    )
                }
                start = i
            }
            i++
        }
        return sessionCount
    }

    fun sessionConsensusEvalPeakDirect(
        feat8Direct: ByteBuffer,
        windowLen: Int,
        paramsDirect: ByteBuffer
    ): Int {
        if (windowLen < 0 || windowLen > MAX_CONSENSUS_FRAMES) return -3
        if (!feat8Direct.isDirect || !paramsDirect.isDirect) return -1
        if (feat8Direct.order() != ByteOrder.LITTLE_ENDIAN || paramsDirect.order() != ByteOrder.LITTLE_ENDIAN) {
            return -3
        }
        if (paramsDirect.capacity() < CONSENSUS_PEAK_PARAMS_BYTES) return -3
        if (feat8Direct === paramsDirect) return -5
        if (windowLen < 3) return 0
        val reqFeat = windowLen.toLong() * 32L
        if (feat8Direct.capacity().toLong() < reqFeat) return -3
        if (isNativeLoaded.get()) {
            return nativeSessionConsensusEvalPeakDirect(feat8Direct, windowLen, paramsDirect)
        }
        val modelScore = paramsDirect.getDouble(0)
        val minModelScore = paramsDirect.getDouble(8)
        val minKinematicLift = paramsDirect.getDouble(16)
        val minHipLift = paramsDirect.getDouble(24)
        val minDistalConf = paramsDirect.getDouble(32)
        val minWristActivity = paramsDirect.getDouble(40)
        val flags = paramsDirect.getInt(48)
        val allowAudioBypass = (flags and 1) != 0
        val kinematicOnly = (flags and 2) != 0

        if (!minKinematicLift.isFinite() || !minHipLift.isFinite() || !minDistalConf.isFinite()) return 0
        if (!kinematicOnly) {
            if (!modelScore.isFinite() || !minModelScore.isFinite() || !minWristActivity.isFinite()) return 0
            if (modelScore < minModelScore) return 0
        }

        var confSum = 0.0
        var audio = false
        for (i in 0 until windowLen) {
            val c0 = consensusFeatAt(feat8Direct, i, 0)
            val c2 = consensusFeatAt(feat8Direct, i, 1)
            val c3 = consensusFeatAt(feat8Direct, i, 2)
            val c15 = consensusFeatAt(feat8Direct, i, 5)
            if (!c0.isFinite() || !c2.isFinite() || !c3.isFinite() || !c15.isFinite()) return 0
            if (!kinematicOnly) {
                val c16 = consensusFeatAt(feat8Direct, i, 6)
                val c17 = consensusFeatAt(feat8Direct, i, 7)
                if (!c16.isFinite() || !c17.isFinite()) return 0
                if (minWristActivity > 0.0) {
                    val c10 = consensusFeatAt(feat8Direct, i, 3)
                    val c11 = consensusFeatAt(feat8Direct, i, 4)
                    if (!c10.isFinite() || !c11.isFinite()) return 0
                }
                if (c16.toDouble() >= 0.60 && c17.toDouble() >= 1.50) audio = true
            }
            confSum += c15.toDouble()
        }
        if (confSum / windowLen.toDouble() < minDistalConf) return 0
        if (consensusProminenceDirect(feat8Direct, 0, windowLen, 0) < minHipLift) return 0
        val promL = consensusProminenceDirect(feat8Direct, 0, windowLen, 1)
        val promR = consensusProminenceDirect(feat8Direct, 0, windowLen, 2)
        if (max(promL, promR) < minKinematicLift) return 0
        if (kinematicOnly) return 1

        if (allowAudioBypass && audio) return 1
        if (min(promL, promR) < minKinematicLift * 0.55) return 0
        if (minWristActivity > 0.0) {
            val maxWrist = max(
                consensusProminenceDirect(feat8Direct, 0, windowLen, 3),
                consensusProminenceDirect(feat8Direct, 0, windowLen, 4)
            )
            if (maxWrist < minWristActivity) return 0
        }
        return 1
    }

    private fun saturatingSubLong(a: Long, b: Long): Long {
        val diff = a - b
        if (((a xor b) and (a xor diff)) < 0L) {
            return if (a >= 0L) Long.MAX_VALUE else Long.MIN_VALUE
        }
        return diff
    }

    fun modeDecoderOnlineStepDirect(
        stateDirect: ByteBuffer,
        inDirect: ByteBuffer,
        outDirect: ByteBuffer
    ): Boolean {
        if (!stateDirect.isDirect || !inDirect.isDirect || !outDirect.isDirect) return false
        if (stateDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            inDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            outDirect.order() != ByteOrder.LITTLE_ENDIAN
        ) {
            return false
        }
        if (stateDirect.capacity() < MODE_DECODER_STATE_BYTES ||
            inDirect.capacity() < MODE_DECODER_IN_BYTES ||
            outDirect.capacity() < MODE_DECODER_OUT_BYTES
        ) {
            return false
        }
        if (stateDirect === inDirect || stateDirect === outDirect || inDirect === outDirect) {
            return false
        }
        if (isNativeLoaded.get()) {
            return nativeModeDecoderOnlineStepDirect(stateDirect, inDirect, outDirect) == 1
        }
        return modeDecoderOnlineStepJvm(stateDirect, inDirect, outDirect)
    }

    private fun modeDecoderOnlineStepJvm(
        stateDirect: ByteBuffer,
        inDirect: ByteBuffer,
        outDirect: ByteBuffer
    ): Boolean {
        var lastJumpMs = Long.MIN_VALUE
        var lastTripMs = Long.MIN_VALUE
        var prevTs = Long.MIN_VALUE
        var prevPrevTs = Long.MIN_VALUE
        var airborneStartMs = -1L
        var lastFlightMs = 0L
        var prevProb = 0f
        var prevPrevProb = 0f
        var prevHipLift = 0f
        var prevLiftMm = 0f
        var prevPrevLiftMm = 0f
        var prevBlocked = false

        if (stateDirect.getInt(0) == MODE_DECODER_STATE_MAGIC) {
            val stFlags = stateDirect.getInt(4)
            lastJumpMs = stateDirect.getLong(8)
            lastTripMs = stateDirect.getLong(16)
            prevTs = stateDirect.getLong(24)
            prevPrevTs = stateDirect.getLong(32)
            airborneStartMs = stateDirect.getLong(40)
            lastFlightMs = stateDirect.getLong(48).coerceIn(0L, 900L)
            prevProb = sanitizeFiniteF32(stateDirect.getFloat(56), 0f)
            prevPrevProb = sanitizeFiniteF32(stateDirect.getFloat(60), 0f)
            prevHipLift = sanitizeFiniteF32(stateDirect.getFloat(64), 0f)
            prevLiftMm = sanitizeFiniteF32(stateDirect.getFloat(68), 0f)
            prevPrevLiftMm = sanitizeFiniteF32(stateDirect.getFloat(72), 0f)
            prevBlocked = (stFlags and 1) != 0
        }

        val ts = inDirect.getLong(0)
        val safeHipLift = sanitizeFiniteF32(inDirect.getFloat(8), 0f)
        val rawLiftMm = inDirect.getFloat(12)
        val safeLiftMm = if (rawLiftMm.isFinite() && rawLiftMm > 0f) flushDenormal(rawLiftMm) else 0f
        val safeAudioZ = sanitizeFiniteF32(inDirect.getFloat(16), 0f)
        val pJump = inDirect.getFloat(20)
        val pActive = inDirect.getFloat(24)
        val pTrip = inDirect.getFloat(28)
        val inFlags = inDirect.getInt(32)
        val isTripJerk = (inFlags and 1) != 0
        val isWalkingStep = (inFlags and 2) != 0
        val isDegraded = (inFlags and 4) != 0

        if (prevTs != Long.MIN_VALUE &&
            (ts <= prevTs || (prevTs <= Long.MAX_VALUE - 150L && ts > prevTs + 150L))
        ) {
            lastJumpMs = Long.MIN_VALUE
            lastTripMs = Long.MIN_VALUE
            prevProb = 0f
            prevPrevProb = 0f
            prevPrevTs = Long.MIN_VALUE
            prevTs = Long.MIN_VALUE
            prevHipLift = 0f
            prevPrevLiftMm = 0f
            prevLiftMm = 0f
            prevBlocked = false
            airborneStartMs = -1L
        }

        var eventKind = DECODER_EVENT_NONE
        var sourceCode = DECODER_SOURCE_VISION
        var outTsMs = 0L
        var outSubMs = 0.0
        var outFlightMs = 0L
        var outConf = 0f
        var outAmp = 0f

        val pTripTriggered = (pTrip.isFinite() && pTrip >= 0.72f) || (pTrip == Float.POSITIVE_INFINITY)
        if (isTripJerk || pTripTriggered) {
            val emitTrip = lastTripMs == Long.MIN_VALUE || saturatingSubLong(ts, lastTripMs) > 450L
            lastTripMs = ts
            prevPrevProb = 0f
            prevProb = 0f
            prevPrevTs = Long.MIN_VALUE
            prevTs = ts
            prevHipLift = safeHipLift
            prevPrevLiftMm = 0f
            prevLiftMm = 0f
            prevBlocked = true
            airborneStartMs = -1L
            if (emitTrip) {
                eventKind = DECODER_EVENT_TRIP
                sourceCode = DECODER_SOURCE_VISION
                outTsMs = ts
                outSubMs = ts.toDouble()
                outFlightMs = 0L
                outConf = when {
                    pTrip.isFinite() -> pTrip.coerceIn(0.85f, 1.0f)
                    pTrip == Float.POSITIVE_INFINITY -> 1.0f
                    else -> 0.85f
                }
                outAmp = 0f
            }
        } else {
            val isAirborneNow = safeHipLift > 0.08f
            if (isAirborneNow && airborneStartMs < 0L) {
                airborneStartMs = ts
            } else if (!isAirborneNow && airborneStartMs >= 0L) {
                lastFlightMs = saturatingSubLong(ts, airborneStartMs).coerceIn(40L, 900L)
                airborneStartMs = -1L
            }

            val p = if (isDegraded) {
                if (pJump.isFinite()) (pJump * 0.7f + if (safeAudioZ > 1.5f) 0.3f else 0f).coerceIn(0f, 1f) else Float.NaN
            } else {
                pJump * (0.35f + 0.65f * pActive)
            }

            if (!p.isFinite()) {
                prevPrevProb = prevProb
                prevProb = 0f
                prevPrevTs = prevTs
                prevTs = ts
                prevHipLift = safeHipLift
                prevPrevLiftMm = prevLiftMm
                prevLiftMm = safeLiftMm
            } else {
                val inCooldown = prevTs != Long.MIN_VALUE && lastTripMs != Long.MIN_VALUE &&
                    saturatingSubLong(prevTs, lastTripMs) <= 220L
                val blocked = prevBlocked || isWalkingStep || inCooldown
                val hasLift = max(prevPrevLiftMm, max(prevLiftMm, safeLiftMm)) >= 15.0f
                val rawRefOk = prevTs != Long.MIN_VALUE &&
                    (lastJumpMs == Long.MIN_VALUE || saturatingSubLong(prevTs, lastJumpMs) >= 100L)

                if (!blocked && hasLift && prevProb >= 0.48f && prevProb >= prevPrevProb && prevProb > p && rawRefOk) {
                    val stepMs = if (prevPrevTs != Long.MIN_VALUE && prevTs > prevPrevTs) {
                        saturatingSubLong(prevTs, prevPrevTs).toDouble().coerceIn(5.0, 100.0)
                    } else 33.3333
                    val refinedMs = interpolatePeakMs(prevPrevProb, prevProb, p, prevTs.toDouble(), stepMs)
                    val safeRefined = if (refinedMs.isFinite()) refinedMs else prevTs.toDouble()
                    val roundedMs = Math.round(safeRefined)
                    if (lastJumpMs == Long.MIN_VALUE || saturatingSubLong(roundedMs, lastJumpMs) >= 100L) {
                        lastJumpMs = roundedMs
                        eventKind = DECODER_EVENT_JUMP
                        sourceCode = if (safeAudioZ > 1.4f && prevHipLift > 0.06f) {
                            DECODER_SOURCE_FUSED
                        } else if (safeAudioZ > 1.6f) {
                            DECODER_SOURCE_AUDIO
                        } else {
                            DECODER_SOURCE_VISION
                        }
                        outTsMs = roundedMs
                        outSubMs = safeRefined
                        outFlightMs = lastFlightMs
                        outConf = prevProb
                        outAmp = max(prevHipLift, 0f)
                    }
                }
                prevPrevProb = prevProb
                prevProb = flushDenormal(p)
                prevPrevTs = prevTs
                prevTs = ts
                prevHipLift = safeHipLift
                prevPrevLiftMm = prevLiftMm
                prevLiftMm = safeLiftMm
                prevBlocked = isWalkingStep
            }
        }

        stateDirect.putInt(0, MODE_DECODER_STATE_MAGIC)
        stateDirect.putInt(4, if (prevBlocked) 1 else 0)
        stateDirect.putLong(8, lastJumpMs)
        stateDirect.putLong(16, lastTripMs)
        stateDirect.putLong(24, prevTs)
        stateDirect.putLong(32, prevPrevTs)
        stateDirect.putLong(40, airborneStartMs)
        stateDirect.putLong(48, lastFlightMs)
        stateDirect.putFloat(56, prevProb)
        stateDirect.putFloat(60, prevPrevProb)
        stateDirect.putFloat(64, prevHipLift)
        stateDirect.putFloat(68, prevLiftMm)
        stateDirect.putFloat(72, prevPrevLiftMm)
        for (off in 76 until MODE_DECODER_STATE_BYTES step 4) {
            stateDirect.putInt(off, 0)
        }

        outDirect.putInt(0, eventKind)
        outDirect.putInt(4, sourceCode)
        outDirect.putLong(8, outTsMs)
        outDirect.putDouble(16, if (outSubMs.isFinite()) outSubMs else outTsMs.toDouble())
        outDirect.putLong(24, outFlightMs)
        outDirect.putFloat(32, if (outConf.isFinite()) outConf else 0f)
        outDirect.putFloat(36, if (outAmp.isFinite()) outAmp else 0f)
        return true
    }

    fun selectPeakIndicesDirect(
        scoresDirect: ByteBuffer,
        tsMsDirect: ByteBuffer,
        count: Int,
        threshold: Float,
        maxGapMs: Long,
        minRefractoryMs: Long,
        outIndicesDirect: ByteBuffer
    ): Int {
        if (count < 0 || count > MAX_CONSENSUS_FRAMES) return -3
        if (!scoresDirect.isDirect || !tsMsDirect.isDirect || !outIndicesDirect.isDirect) return -1
        if (scoresDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            tsMsDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            outIndicesDirect.order() != ByteOrder.LITTLE_ENDIAN
        ) {
            return -3
        }
        if (outIndicesDirect === scoresDirect || outIndicesDirect === tsMsDirect) return -5
        if (count < 3 || !threshold.isFinite()) return 0
        val reqF32 = count.toLong() * 4L
        val reqI64 = count.toLong() * 8L
        if (scoresDirect.capacity().toLong() < reqF32 ||
            tsMsDirect.capacity().toLong() < reqI64 ||
            outIndicesDirect.capacity().toLong() < reqF32
        ) {
            return -3
        }
        if (isNativeLoaded.get()) {
            return nativeSelectPeakIndicesDirect(
                scoresDirect, tsMsDirect, count, threshold, maxGapMs, minRefractoryMs, outIndicesDirect
            )
        }
        val effGap = max(maxGapMs, 1L)
        val effRef = max(minRefractoryMs, 0L)
        var kept = 0
        var hasLastTs = false
        var lastTs = 0L
        for (i in 1 until count - 1) {
            val ts = tsMsDirect.getLong(i * 8)
            val prevFrameTs = tsMsDirect.getLong((i - 1) * 8)
            if (ts <= prevFrameTs || (prevFrameTs <= Long.MAX_VALUE - effGap && ts > prevFrameTs + effGap)) {
                hasLastTs = false
            }
            val prev = scoresDirect.getFloat((i - 1) * 4)
            val cur = scoresDirect.getFloat(i * 4)
            val next = scoresDirect.getFloat((i + 1) * 4)
            if (prev.isFinite() && cur.isFinite() && next.isFinite() && cur >= threshold && cur >= prev && cur > next) {
                val refOk = !hasLastTs || saturatingSubLong(ts, lastTs) >= effRef
                if (refOk) {
                    outIndicesDirect.putInt(kept * 4, i)
                    kept++
                    lastTs = ts
                    hasLastTs = true
                }
            }
        }
        return kept
    }

    fun selectPeakIndices(
        scores: FloatArray,
        timestampsMs: LongArray,
        count: Int,
        threshold: Float,
        maxGapMs: Long,
        minRefractoryMs: Long,
        outIndices: IntArray
    ): Int {
        val n = min(count, min(scores.size, timestampsMs.size))
        if (n < 3 || !threshold.isFinite() || outIndices.isEmpty()) return 0
        if (isNativeLoaded.get() && n <= 65_536) {
            val scBuf = acquireDirectScratch(peakSelectScoresDirect, n * 4)
            val tsBuf = acquireDirectScratch(peakSelectTsDirect, n * 8)
            val outBuf = acquireDirectScratch(peakSelectOutDirect, n * 4)
            for (i in 0 until n) {
                scBuf.putFloat(i * 4, scores[i])
                tsBuf.putLong(i * 8, timestampsMs[i])
            }
            val keptNative = nativeSelectPeakIndicesDirect(
                scBuf, tsBuf, n, threshold, maxGapMs, minRefractoryMs, outBuf
            )
            if (keptNative >= 0) {
                val lim = min(keptNative, outIndices.size)
                for (k in 0 until lim) outIndices[k] = outBuf.getInt(k * 4)
                return lim
            }
        }
        val effGap = max(maxGapMs, 1L)
        val effRef = max(minRefractoryMs, 0L)
        var kept = 0
        var hasLastTs = false
        var lastTs = 0L
        for (i in 1 until n - 1) {
            val ts = timestampsMs[i]
            val prevFrameTs = timestampsMs[i - 1]
            if (ts <= prevFrameTs || (prevFrameTs <= Long.MAX_VALUE - effGap && ts > prevFrameTs + effGap)) {
                hasLastTs = false
            }
            val prev = scores[i - 1]
            val cur = scores[i]
            val next = scores[i + 1]
            if (prev.isFinite() && cur.isFinite() && next.isFinite() && cur >= threshold && cur >= prev && cur > next) {
                val refOk = !hasLastTs || saturatingSubLong(ts, lastTs) >= effRef
                if (refOk) {
                    if (kept < outIndices.size) {
                        outIndices[kept] = i
                        kept++
                    }
                    lastTs = ts
                    hasLastTs = true
                }
            }
        }
        return kept
    }

    // =========================================================================
    // v10 Shot 2: Halpe26 PoseRoi + Crop/Normalize + SimCC Unproject + 24-ch JVF8 SSoT
    // =========================================================================
    const val HALPE26_NUM_KEYPOINTS = 26
    const val HALPE26_NOSE = 0
    const val HALPE26_LEFT_EYE = 1
    const val HALPE26_RIGHT_EYE = 2
    const val HALPE26_LEFT_EAR = 3
    const val HALPE26_RIGHT_EAR = 4
    const val HALPE26_LEFT_SHOULDER = 5
    const val HALPE26_RIGHT_SHOULDER = 6
    const val HALPE26_LEFT_ELBOW = 7
    const val HALPE26_RIGHT_ELBOW = 8
    const val HALPE26_LEFT_WRIST = 9
    const val HALPE26_RIGHT_WRIST = 10
    const val HALPE26_LEFT_HIP = 11
    const val HALPE26_RIGHT_HIP = 12
    const val HALPE26_LEFT_KNEE = 13
    const val HALPE26_RIGHT_KNEE = 14
    const val HALPE26_LEFT_ANKLE = 15
    const val HALPE26_RIGHT_ANKLE = 16
    const val HALPE26_HEAD = 17
    const val HALPE26_NECK = 18
    const val HALPE26_HIP_CENTER = 19
    const val HALPE26_LEFT_BIG_TOE = 20
    const val HALPE26_RIGHT_BIG_TOE = 21
    const val HALPE26_LEFT_SMALL_TOE = 22
    const val HALPE26_RIGHT_SMALL_TOE = 23
    const val HALPE26_LEFT_HEEL = 24
    const val HALPE26_RIGHT_HEEL = 25

    const val POSE_ROI_INPUT_W = 192
    const val POSE_ROI_INPUT_H = 256
    const val POSE_ROI_PLANE_FLOATS = POSE_ROI_INPUT_W * POSE_ROI_INPUT_H
    const val POSE_ROI_TENSOR_FLOATS = 3 * POSE_ROI_PLANE_FLOATS
    const val POSE_ROI_TENSOR_BYTES = POSE_ROI_TENSOR_FLOATS * 4
    const val POSE_ROI_KEYPOINTS_FLOATS = HALPE26_NUM_KEYPOINTS * 3
    const val POSE_ROI_KEYPOINTS_BYTES = POSE_ROI_KEYPOINTS_FLOATS * 4
    const val POSE_ROI_STATE_BYTES = 64
    const val POSE_ROI_OUT_BYTES = 16
    private const val POSE_ROI_ASPECT_RATIO = POSE_ROI_INPUT_W.toFloat() / POSE_ROI_INPUT_H.toFloat()
    private const val POSE_ROI_BBOX_PAD_SCALE = 1.25f
    private const val POSE_ROI_VISIBLE_CONF_THRESH = 0.30f
    private const val POSE_ROI_MIN_VISIBLE_KPTS = 4
    private const val POSE_ROI_DEFAULT_SMOOTH_ALPHA = 0.35f
    private const val POSE_ROI_DEFAULT_MAX_LOST_FRAMES = 3
    private const val POSE_ROI_STATE_MAGIC = 0x50524F49

    private const val HALPE26_IMAGENET_MEAN_R = 123.675f
    private const val HALPE26_IMAGENET_MEAN_G = 116.28f
    private const val HALPE26_IMAGENET_MEAN_B = 103.53f
    private const val HALPE26_IMAGENET_INV_STD_R = 1.0f / 58.395f
    private const val HALPE26_IMAGENET_INV_STD_G = 1.0f / 57.12f
    private const val HALPE26_IMAGENET_INV_STD_B = 1.0f / 57.375f

    const val HALPE26_STATE_BYTES = 640
    const val HALPE26_IN_BYTES = 352
    const val HALPE26_OUT_BYTES = 160
    private const val HALPE26_STATE_MAGIC = 0x48323646

    const val HALPE26_IN_TIMESTAMP_NS_OFFSET = 0
    const val HALPE26_IN_IMAGE_WIDTH_OFFSET = 8
    const val HALPE26_IN_IMAGE_HEIGHT_OFFSET = 12
    const val HALPE26_IN_FLAGS_OFFSET = 16
    const val HALPE26_IN_AUDIO_WHIP_OFFSET = 20
    const val HALPE26_IN_AUDIO_MAD_Z_OFFSET = 24
    const val HALPE26_IN_OPTICAL_ENERGY_OFFSET = 28
    const val HALPE26_IN_PRESENT_MASK_OFFSET = 32
    const val HALPE26_IN_KEYPOINTS_OFFSET = 40
    const val HALPE26_IN_FLAG_ENABLE_CH12_WRIST_ORBIT = 1

    const val HALPE26_OUT_CHANNELS_OFFSET = 0
    const val HALPE26_OUT_TORSO_SCALE_OFFSET = 96
    const val HALPE26_OUT_LEG_SCALE_OFFSET = 100
    const val HALPE26_OUT_MEAN_DISTAL_CONF_OFFSET = 104
    const val HALPE26_OUT_LAST_DT_SEC_OFFSET = 108
    const val HALPE26_OUT_HIP_VEL_OFFSET = 112
    const val HALPE26_OUT_HIP_ACCEL_OFFSET = 116
    const val HALPE26_OUT_ANKLE_VEL_OFFSET = 120
    const val HALPE26_OUT_ANKLE_ACCEL_OFFSET = 124
    const val HALPE26_OUT_ANKLE_JERK_OFFSET = 128
    const val HALPE26_OUT_LANDING_ASYM_OFFSET = 132
    const val HALPE26_OUT_FLAGS_OFFSET = 136

    const val HALPE26_OUT_FLAG_IS_FRONT_FACING = 1
    const val HALPE26_OUT_FLAG_IS_TRIP_JERK = 2
    const val HALPE26_OUT_FLAG_IS_WALKING_STEP = 4

    private val poseRoiDummyKptDirect: ByteBuffer =
        ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)

    private class Halpe26JvmScratch {
        val ch = FloatArray(JVF8_NUM_CHANNELS)
        val gatedX = FloatArray(HALPE26_NUM_KEYPOINTS)
        val gatedY = FloatArray(HALPE26_NUM_KEYPOINTS)
        val gatedValid = BooleanArray(HALPE26_NUM_KEYPOINTS)
        val footXPrev = FloatArray(4)
        val footDxPrev = FloatArray(4)
        val footInit = BooleanArray(4)
        val sgHip = FloatArray(5)
        val sgAnk = FloatArray(5)
        val sgLAnk = FloatArray(5)
        val sgRAnk = FloatArray(5)
        val lastX = FloatArray(HALPE26_NUM_KEYPOINTS)
        val lastY = FloatArray(HALPE26_NUM_KEYPOINTS)
        val hasLast = BooleanArray(HALPE26_NUM_KEYPOINTS)
        val drops = IntArray(HALPE26_NUM_KEYPOINTS)
        var hipVxPrev = 0f
        var hipVxDxPrev = 0f
        var hipVxInit = false
        var hipVyPrev = 0f
        var hipVyDxPrev = 0f
        var hipVyInit = false
    }

    private val halpe26JvmScratch: ThreadLocal<Halpe26JvmScratch> = ThreadLocal.withInitial {
        Halpe26JvmScratch()
    }

    fun allocatePoseRoiStateDirect(): ByteBuffer =
        ByteBuffer.allocateDirect(POSE_ROI_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    fun allocatePoseRoiOutDirect(): ByteBuffer =
        ByteBuffer.allocateDirect(POSE_ROI_OUT_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    fun allocateHalpe26StateDirect(): ByteBuffer =
        ByteBuffer.allocateDirect(HALPE26_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    fun allocateHalpe26InputDirect(): ByteBuffer =
        ByteBuffer.allocateDirect(HALPE26_IN_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    fun allocateHalpe26OutputDirect(): ByteBuffer =
        ByteBuffer.allocateDirect(HALPE26_OUT_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    private fun writeFullFrameLetterboxRoi(frameW: Int, frameH: Int, outRoiDirect: ByteBuffer) {
        val fw = max(frameW, 1).toFloat()
        val fh = max(frameH, 1).toFloat()
        val frameAspect = fw / fh
        val roiW: Float
        val roiH: Float
        if (frameAspect >= POSE_ROI_ASPECT_RATIO) {
            roiW = fw
            roiH = roiW / POSE_ROI_ASPECT_RATIO
        } else {
            roiH = fh
            roiW = roiH * POSE_ROI_ASPECT_RATIO
        }
        outRoiDirect.putFloat(0, flushDenormal(0.5f * (fw - roiW)))
        outRoiDirect.putFloat(4, flushDenormal(0.5f * (fh - roiH)))
        outRoiDirect.putFloat(8, flushDenormal(max(roiW, 1.0f)))
        outRoiDirect.putFloat(12, flushDenormal(max(roiH, 1.0f)))
    }

    /**
     * Zero-GC Halpe26 self-bootstrap PoseRoi tracker step.
     *
     * When `hasKeypoints == false`, queries the current ROI (initializing full-frame 3:4 letterbox
     * on frame 1 or resolution change). When `hasKeypoints == true`, updates the tracker with
     * 26 `[x, y, conf]` keypoints in upright frame pixel coordinates.
     *
     * @return `1` when tracking lock is active, `0` when in full-frame letterbox mode, or a
     * negative error code (`-1`/`-2`/`-3`/`-5`) on invalid arguments or overlapping direct buffers.
     */
    fun poseRoiUpdateDirect(
        stateDirect: ByteBuffer?,
        keypointsDirect: ByteBuffer?,
        hasKeypoints: Boolean,
        frameW: Int,
        frameH: Int,
        outRoiDirect: ByteBuffer?
    ): Int {
        if (frameW <= 0 || frameH <= 0) return -3
        if (stateDirect == null || outRoiDirect == null) return -2
        if (!stateDirect.isDirect || !outRoiDirect.isDirect) return -2
        if (stateDirect.order() != ByteOrder.LITTLE_ENDIAN || outRoiDirect.order() != ByteOrder.LITTLE_ENDIAN) {
            return -3
        }
        if (stateDirect.capacity() < POSE_ROI_STATE_BYTES || outRoiDirect.capacity() < POSE_ROI_OUT_BYTES) {
            return -3
        }
        if (stateDirect === outRoiDirect) return -5
        if (hasKeypoints) {
            if (keypointsDirect == null || !keypointsDirect.isDirect) return -1
            if (keypointsDirect.order() != ByteOrder.LITTLE_ENDIAN ||
                keypointsDirect.capacity() < POSE_ROI_KEYPOINTS_BYTES
            ) {
                return -3
            }
            if (keypointsDirect === stateDirect || keypointsDirect === outRoiDirect) return -5
        }
        if (isNativeLoaded.get()) {
            val kptArg = keypointsDirect ?: poseRoiDummyKptDirect
            return nativePoseRoiUpdateDirect(stateDirect, kptArg, hasKeypoints, frameW, frameH, outRoiDirect)
        }
        return poseRoiUpdateFallback(stateDirect, keypointsDirect, hasKeypoints, frameW, frameH, outRoiDirect)
    }

    private fun poseRoiUpdateFallback(
        stateDirect: ByteBuffer,
        keypointsDirect: ByteBuffer?,
        hasKeypoints: Boolean,
        frameW: Int,
        frameH: Int,
        outRoiDirect: ByteBuffer
    ): Int {
        var hasTrack = false
        var lostFrames = 0
        var maxLostFrames = POSE_ROI_DEFAULT_MAX_LOST_FRAMES
        var stW = 0
        var stH = 0
        var roiX = 0f
        var roiY = 0f
        var roiW = POSE_ROI_INPUT_W.toFloat()
        var roiH = POSE_ROI_INPUT_H.toFloat()
        var smoothAlpha = POSE_ROI_DEFAULT_SMOOTH_ALPHA
        var confThresh = POSE_ROI_VISIBLE_CONF_THRESH

        if (stateDirect.getInt(0) == POSE_ROI_STATE_MAGIC) {
            hasTrack = (stateDirect.getInt(4) and 1) != 0
            lostFrames = max(stateDirect.getInt(8), 0)
            maxLostFrames = stateDirect.getInt(12).coerceIn(1, 30)
            stW = stateDirect.getInt(16)
            stH = stateDirect.getInt(20)
            roiX = sanitizeFiniteF32(stateDirect.getFloat(24), 0f)
            roiY = sanitizeFiniteF32(stateDirect.getFloat(28), 0f)
            roiW = max(sanitizeFiniteF32(stateDirect.getFloat(32), POSE_ROI_INPUT_W.toFloat()), 1.0f)
            roiH = max(sanitizeFiniteF32(stateDirect.getFloat(36), POSE_ROI_INPUT_H.toFloat()), 1.0f)
            val a = sanitizeFiniteF32(stateDirect.getFloat(40), POSE_ROI_DEFAULT_SMOOTH_ALPHA)
            smoothAlpha = if (a > 0f) a.coerceIn(0.05f, 1.0f) else POSE_ROI_DEFAULT_SMOOTH_ALPHA
            val c = sanitizeFiniteF32(stateDirect.getFloat(44), POSE_ROI_VISIBLE_CONF_THRESH)
            confThresh = if (c > 0f) c.coerceIn(0.05f, 0.95f) else POSE_ROI_VISIBLE_CONF_THRESH
        }

        if (stW != frameW || stH != frameH) {
            stW = frameW
            stH = frameH
            hasTrack = false
            lostFrames = 0
        }

        val fwF = frameW.toFloat()
        val fhF = frameH.toFloat()
        writeFullFrameLetterboxRoi(frameW, frameH, outRoiDirect)
        val fullX = outRoiDirect.getFloat(0)
        val fullY = outRoiDirect.getFloat(4)
        val fullW = outRoiDirect.getFloat(8)
        val fullH = outRoiDirect.getFloat(12)

        if (!hasKeypoints) {
            if (!hasTrack) {
                roiX = fullX
                roiY = fullY
                roiW = fullW
                roiH = fullH
            }
        } else if (keypointsDirect != null) {
            var minX = Float.POSITIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            var maxX = Float.NEGATIVE_INFINITY
            var maxY = Float.NEGATIVE_INFINITY
            var visible = 0
            for (k in 0 until HALPE26_NUM_KEYPOINTS) {
                val off = k * 12
                val x = keypointsDirect.getFloat(off)
                val y = keypointsDirect.getFloat(off + 4)
                val c = keypointsDirect.getFloat(off + 8)
                if (c.isFinite() && c >= confThresh && x.isFinite() && y.isFinite()) {
                    val cx = x.coerceIn(0f, fwF)
                    val cy = y.coerceIn(0f, fhF)
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy
                    visible++
                }
            }
            if (visible < POSE_ROI_MIN_VISIBLE_KPTS || !minX.isFinite() || !maxX.isFinite()) {
                lostFrames++
                if (!hasTrack || lostFrames >= maxLostFrames) {
                    hasTrack = false
                    roiX = fullX
                    roiY = fullY
                    roiW = fullW
                    roiH = fullH
                }
            } else {
                val cx = 0.5f * (minX + maxX)
                val cy = 0.5f * (minY + maxY)
                val rawW = max(maxX - minX, max(fwF * 0.08f, 16.0f))
                val rawH = max(maxY - minY, max(fhF * 0.12f, 24.0f))
                var tw = rawW * POSE_ROI_BBOX_PAD_SCALE
                var th = rawH * POSE_ROI_BBOX_PAD_SCALE
                if ((tw / th) > POSE_ROI_ASPECT_RATIO) {
                    th = tw / POSE_ROI_ASPECT_RATIO
                } else {
                    tw = th * POSE_ROI_ASPECT_RATIO
                }
                if (tw > fullW || th > fullH) {
                    tw = fullW
                    th = fullH
                }
                val tx = if (tw <= fwF) (cx - 0.5f * tw).coerceIn(0f, fwF - tw) else 0.5f * (fwF - tw)
                val ty = if (th <= fhF) (cy - 0.5f * th).coerceIn(0f, fhF - th) else 0.5f * (fhF - th)
                lostFrames = 0
                if (!hasTrack) {
                    roiX = flushDenormal(tx)
                    roiY = flushDenormal(ty)
                    roiW = flushDenormal(max(tw, 1.0f))
                    roiH = flushDenormal(max(th, 1.0f))
                    hasTrack = true
                } else {
                    val prevCx = roiX + 0.5f * roiW
                    val prevCy = roiY + 0.5f * roiH
                    val tgtCx = tx + 0.5f * tw
                    val tgtCy = ty + 0.5f * th
                    val smCx = prevCx + smoothAlpha * (tgtCx - prevCx)
                    val smCy = prevCy + smoothAlpha * (tgtCy - prevCy)
                    val smW = roiW + smoothAlpha * (tw - roiW)
                    val finalW = smW.coerceIn(1.0f, fullW)
                    val finalH = (finalW / POSE_ROI_ASPECT_RATIO).coerceIn(1.0f, fullH)
                    val finalX = if (finalW <= fwF) (smCx - 0.5f * finalW).coerceIn(0f, fwF - finalW) else 0.5f * (fwF - finalW)
                    val finalY = if (finalH <= fhF) (smCy - 0.5f * finalH).coerceIn(0f, fhF - finalH) else 0.5f * (fhF - finalH)
                    roiX = flushDenormal(finalX)
                    roiY = flushDenormal(finalY)
                    roiW = flushDenormal(finalW)
                    roiH = flushDenormal(finalH)
                }
            }
        }

        stateDirect.putInt(0, POSE_ROI_STATE_MAGIC)
        stateDirect.putInt(4, if (hasTrack) 1 else 0)
        stateDirect.putInt(8, lostFrames)
        stateDirect.putInt(12, maxLostFrames)
        stateDirect.putInt(16, stW)
        stateDirect.putInt(20, stH)
        stateDirect.putFloat(24, roiX)
        stateDirect.putFloat(28, roiY)
        stateDirect.putFloat(32, roiW)
        stateDirect.putFloat(36, roiH)
        stateDirect.putFloat(40, smoothAlpha)
        stateDirect.putFloat(44, confThresh)
        for (off in 48 until POSE_ROI_STATE_BYTES step 4) {
            stateDirect.putInt(off, 0)
        }

        outRoiDirect.putFloat(0, roiX)
        outRoiDirect.putFloat(4, roiY)
        outRoiDirect.putFloat(8, roiW)
        outRoiDirect.putFloat(12, roiH)
        return if (hasTrack) 1 else 0
    }

    /**
     * Zero-GC bilinear ARGB8888 ROI crop + ImageNet normalization into `[1, 3, 256, 192]` NCHW float32.
     * Empirically locked to `bgrOrder = false` (RGB) for `rtmpose_t_halpe26.onnx`.
     */
    fun poseRoiCropNormalizeArgbDirect(
        argbDirect: ByteBuffer?,
        frameW: Int,
        frameH: Int,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        bgrOrder: Boolean = false,
        outNchwDirect: ByteBuffer?
    ): Boolean {
        if (frameW <= 0 || frameH <= 0) return false
        if (!roiX.isFinite() || !roiY.isFinite() || !roiW.isFinite() || !roiH.isFinite() ||
            roiW <= 0f || roiH <= 0f
        ) {
            return false
        }
        if (argbDirect == null || outNchwDirect == null) return false
        if (!argbDirect.isDirect || !outNchwDirect.isDirect) return false
        if (argbDirect.order() != ByteOrder.LITTLE_ENDIAN || outNchwDirect.order() != ByteOrder.LITTLE_ENDIAN) {
            return false
        }
        val reqArgbBytes = frameW.toLong() * frameH.toLong() * 4L
        if (reqArgbBytes <= 0L || reqArgbBytes > Int.MAX_VALUE.toLong()) return false
        if (argbDirect.capacity().toLong() < reqArgbBytes || outNchwDirect.capacity() < POSE_ROI_TENSOR_BYTES) {
            return false
        }
        if (argbDirect === outNchwDirect) return false
        if (isNativeLoaded.get()) {
            return nativePoseRoiCropNormalizeArgbDirect(
                argbDirect, frameW, frameH, roiX, roiY, roiW, roiH, bgrOrder, outNchwDirect
            ) == 1
        }
        val m0 = if (bgrOrder) HALPE26_IMAGENET_MEAN_B else HALPE26_IMAGENET_MEAN_R
        val m1 = HALPE26_IMAGENET_MEAN_G
        val m2 = if (bgrOrder) HALPE26_IMAGENET_MEAN_R else HALPE26_IMAGENET_MEAN_B
        val s0 = if (bgrOrder) HALPE26_IMAGENET_INV_STD_B else HALPE26_IMAGENET_INV_STD_R
        val s1 = HALPE26_IMAGENET_INV_STD_G
        val s2 = if (bgrOrder) HALPE26_IMAGENET_INV_STD_R else HALPE26_IMAGENET_INV_STD_B
        val pad0 = flushDenormal(-m0 * s0)
        val pad1 = flushDenormal(-m1 * s1)
        val pad2 = flushDenormal(-m2 * s2)
        val scaleX = roiW / POSE_ROI_INPUT_W.toFloat()
        val scaleY = roiH / POSE_ROI_INPUT_H.toFloat()
        val maxX = (frameW - 1).toFloat()
        val maxY = (frameH - 1).toFloat()
        val planeBytes = POSE_ROI_PLANE_FLOATS * 4
        val plane2Bytes = 2 * planeBytes

        for (oy in 0 until POSE_ROI_INPUT_H) {
            val sy = roiY + (oy.toFloat() + 0.5f) * scaleY - 0.5f
            val dstRow = oy * POSE_ROI_INPUT_W
            if (sy < 0f || sy > maxY) {
                for (ox in 0 until POSE_ROI_INPUT_W) {
                    val bOff = (dstRow + ox) * 4
                    outNchwDirect.putFloat(bOff, pad0)
                    outNchwDirect.putFloat(planeBytes + bOff, pad1)
                    outNchwDirect.putFloat(plane2Bytes + bOff, pad2)
                }
                continue
            }
            val iy0 = min(sy.toInt(), frameH - 1)
            val iy1 = min(iy0 + 1, frameH - 1)
            val wy = sy - iy0.toFloat()
            val row0 = iy0 * frameW
            val row1 = iy1 * frameW
            for (ox in 0 until POSE_ROI_INPUT_W) {
                val sx = roiX + (ox.toFloat() + 0.5f) * scaleX - 0.5f
                val bOff = (dstRow + ox) * 4
                if (sx < 0f || sx > maxX) {
                    outNchwDirect.putFloat(bOff, pad0)
                    outNchwDirect.putFloat(planeBytes + bOff, pad1)
                    outNchwDirect.putFloat(plane2Bytes + bOff, pad2)
                    continue
                }
                val ix0 = min(sx.toInt(), frameW - 1)
                val ix1 = min(ix0 + 1, frameW - 1)
                val wx = sx - ix0.toFloat()
                val w00 = (1f - wx) * (1f - wy)
                val w10 = wx * (1f - wy)
                val w01 = (1f - wx) * wy
                val w11 = wx * wy

                val p00 = argbDirect.getInt((row0 + ix0) * 4)
                val p10 = argbDirect.getInt((row0 + ix1) * 4)
                val p01 = argbDirect.getInt((row1 + ix0) * 4)
                val p11 = argbDirect.getInt((row1 + ix1) * 4)

                val r = ((p00 ushr 16) and 0xFF) * w00 + ((p10 ushr 16) and 0xFF) * w10 +
                    ((p01 ushr 16) and 0xFF) * w01 + ((p11 ushr 16) and 0xFF) * w11
                val g = ((p00 ushr 8) and 0xFF) * w00 + ((p10 ushr 8) and 0xFF) * w10 +
                    ((p01 ushr 8) and 0xFF) * w01 + ((p11 ushr 8) and 0xFF) * w11
                val b = (p00 and 0xFF) * w00 + (p10 and 0xFF) * w10 +
                    (p01 and 0xFF) * w01 + (p11 and 0xFF) * w11

                val c0 = if (bgrOrder) b else r
                val c2 = if (bgrOrder) r else b
                outNchwDirect.putFloat(bOff, flushDenormal((c0 - m0) * s0))
                outNchwDirect.putFloat(planeBytes + bOff, flushDenormal((g - m1) * s1))
                outNchwDirect.putFloat(plane2Bytes + bOff, flushDenormal((c2 - m2) * s2))
            }
        }
        return true
    }

    /**
     * Zero-GC fused NV21 -> Rotated Bilinear ROI Crop & ImageNet Normalize directly into
     * `[1, 3, 256, 192]` NCHW float32. Converts YUV->RGB ONLY for the 192x256 output ROI pixels.
     */
    fun poseRoiCropNormalizeNv21Direct(
        nv21Direct: ByteBuffer?,
        rawW: Int,
        rawH: Int,
        rotationDegrees: Int,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        bgrOrder: Boolean = false,
        outNchwDirect: ByteBuffer?
    ): Boolean {
        if (rawW <= 0 || rawH <= 0) return false
        if (!roiX.isFinite() || !roiY.isFinite() || !roiW.isFinite() || !roiH.isFinite() ||
            roiW <= 0f || roiH <= 0f
        ) {
            return false
        }
        if (nv21Direct == null || outNchwDirect == null) return false
        if (!nv21Direct.isDirect || !outNchwDirect.isDirect) return false
        if (outNchwDirect.order() != ByteOrder.LITTLE_ENDIAN) return false
        val yPlaneSize = rawW.toLong() * rawH.toLong()
        val reqNv21Bytes = yPlaneSize + (yPlaneSize ushr 1)
        if (yPlaneSize <= 0L || reqNv21Bytes > Int.MAX_VALUE.toLong()) return false
        if (nv21Direct.capacity().toLong() < reqNv21Bytes || outNchwDirect.capacity() < POSE_ROI_TENSOR_BYTES) {
            return false
        }
        if (nv21Direct === outNchwDirect) return false
        if (isNativeLoaded.get()) {
            return nativePoseRoiCropNormalizeNv21Direct(
                nv21Direct, rawW, rawH, rotationDegrees,
                roiX, roiY, roiW, roiH, bgrOrder, outNchwDirect
            ) == 1
        }
        val normRot = ((rotationDegrees % 360) + 360) % 360
        val swapDims = normRot == 90 || normRot == 270
        val effW = if (swapDims) rawH else rawW
        val effH = if (swapDims) rawW else rawH
        val ySize = yPlaneSize.toInt()
        val nvCap = nv21Direct.capacity()

        val m0 = if (bgrOrder) HALPE26_IMAGENET_MEAN_B else HALPE26_IMAGENET_MEAN_R
        val m1 = HALPE26_IMAGENET_MEAN_G
        val m2 = if (bgrOrder) HALPE26_IMAGENET_MEAN_R else HALPE26_IMAGENET_MEAN_B
        val s0 = if (bgrOrder) HALPE26_IMAGENET_INV_STD_B else HALPE26_IMAGENET_INV_STD_R
        val s1 = HALPE26_IMAGENET_INV_STD_G
        val s2 = if (bgrOrder) HALPE26_IMAGENET_INV_STD_R else HALPE26_IMAGENET_INV_STD_B
        val pad0 = flushDenormal(-m0 * s0)
        val pad1 = flushDenormal(-m1 * s1)
        val pad2 = flushDenormal(-m2 * s2)
        val scaleX = roiW / POSE_ROI_INPUT_W.toFloat()
        val scaleY = roiH / POSE_ROI_INPUT_H.toFloat()
        val maxX = (effW - 1).toFloat()
        val maxY = (effH - 1).toFloat()
        val planeBytes = POSE_ROI_PLANE_FLOATS * 4
        val plane2Bytes = 2 * planeBytes

        for (oy in 0 until POSE_ROI_INPUT_H) {
            val sy = roiY + (oy.toFloat() + 0.5f) * scaleY - 0.5f
            val dstRow = oy * POSE_ROI_INPUT_W
            if (sy < 0f || sy > maxY) {
                for (ox in 0 until POSE_ROI_INPUT_W) {
                    val bOff = (dstRow + ox) * 4
                    outNchwDirect.putFloat(bOff, pad0)
                    outNchwDirect.putFloat(planeBytes + bOff, pad1)
                    outNchwDirect.putFloat(plane2Bytes + bOff, pad2)
                }
                continue
            }
            val iy0 = min(sy.toInt(), effH - 1)
            val iy1 = min(iy0 + 1, effH - 1)
            val wy = sy - iy0.toFloat()
            for (ox in 0 until POSE_ROI_INPUT_W) {
                val sx = roiX + (ox.toFloat() + 0.5f) * scaleX - 0.5f
                val bOff = (dstRow + ox) * 4
                if (sx < 0f || sx > maxX) {
                    outNchwDirect.putFloat(bOff, pad0)
                    outNchwDirect.putFloat(planeBytes + bOff, pad1)
                    outNchwDirect.putFloat(plane2Bytes + bOff, pad2)
                    continue
                }
                val ix0 = min(sx.toInt(), effW - 1)
                val ix1 = min(ix0 + 1, effW - 1)
                val wx = sx - ix0.toFloat()
                val w00 = (1f - wx) * (1f - wy)
                val w10 = wx * (1f - wy)
                val w01 = (1f - wx) * wy
                val w11 = wx * wy

                val p00 = sampleNv21RgbPacked(nv21Direct, nvCap, ySize, rawW, effW, effH, normRot, ix0, iy0)
                val p10 = sampleNv21RgbPacked(nv21Direct, nvCap, ySize, rawW, effW, effH, normRot, ix1, iy0)
                val p01 = sampleNv21RgbPacked(nv21Direct, nvCap, ySize, rawW, effW, effH, normRot, ix0, iy1)
                val p11 = sampleNv21RgbPacked(nv21Direct, nvCap, ySize, rawW, effW, effH, normRot, ix1, iy1)

                val r = ((p00 ushr 16) and 0xFF) * w00 + ((p10 ushr 16) and 0xFF) * w10 +
                    ((p01 ushr 16) and 0xFF) * w01 + ((p11 ushr 16) and 0xFF) * w11
                val g = ((p00 ushr 8) and 0xFF) * w00 + ((p10 ushr 8) and 0xFF) * w10 +
                    ((p01 ushr 8) and 0xFF) * w01 + ((p11 ushr 8) and 0xFF) * w11
                val b = (p00 and 0xFF) * w00 + (p10 and 0xFF) * w10 +
                    (p01 and 0xFF) * w01 + (p11 and 0xFF) * w11

                val c0 = if (bgrOrder) b else r
                val c2 = if (bgrOrder) r else b
                outNchwDirect.putFloat(bOff, flushDenormal((c0 - m0) * s0))
                outNchwDirect.putFloat(planeBytes + bOff, flushDenormal((g - m1) * s1))
                outNchwDirect.putFloat(plane2Bytes + bOff, flushDenormal((c2 - m2) * s2))
            }
        }
        return true
    }

    /**
     * Zero-GC fused YUV_420_888 (CameraX MediaImage Y/U/V direct planes) -> Rotated Bilinear ROI
     * Crop & ImageNet Normalize directly into `[1, 3, 256, 192]` NCHW float32.
     */
    fun poseRoiCropNormalizeYuvDirect(
        yDirect: ByteBuffer?,
        uDirect: ByteBuffer?,
        vDirect: ByteBuffer?,
        yRowStride: Int,
        yPixelStride: Int,
        uRowStride: Int,
        uPixelStride: Int,
        vRowStride: Int,
        vPixelStride: Int,
        rawW: Int,
        rawH: Int,
        rotationDegrees: Int,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        bgrOrder: Boolean = false,
        outNchwDirect: ByteBuffer?
    ): Boolean {
        if (rawW <= 0 || rawH <= 0 ||
            yRowStride <= 0 || yPixelStride <= 0 ||
            uRowStride <= 0 || uPixelStride <= 0 ||
            vRowStride <= 0 || vPixelStride <= 0
        ) {
            return false
        }
        if (!roiX.isFinite() || !roiY.isFinite() || !roiW.isFinite() || !roiH.isFinite() ||
            roiW <= 0f || roiH <= 0f
        ) {
            return false
        }
        if (yDirect == null || uDirect == null || vDirect == null || outNchwDirect == null) return false
        if (!yDirect.isDirect || !uDirect.isDirect || !vDirect.isDirect || !outNchwDirect.isDirect) return false
        if (outNchwDirect.order() != ByteOrder.LITTLE_ENDIAN) return false
        if (yDirect.capacity() <= 0 || uDirect.capacity() <= 0 || vDirect.capacity() <= 0 ||
            outNchwDirect.capacity() < POSE_ROI_TENSOR_BYTES
        ) {
            return false
        }
        if (outNchwDirect === yDirect || outNchwDirect === uDirect || outNchwDirect === vDirect) return false
        if (isNativeLoaded.get()) {
            return nativePoseRoiCropNormalizeYuvDirect(
                yDirect, uDirect, vDirect,
                yRowStride, yPixelStride, uRowStride, uPixelStride, vRowStride, vPixelStride,
                rawW, rawH, rotationDegrees,
                roiX, roiY, roiW, roiH, bgrOrder, outNchwDirect
            ) == 1
        }
        val normRot = ((rotationDegrees % 360) + 360) % 360
        val swapDims = normRot == 90 || normRot == 270
        val effW = if (swapDims) rawH else rawW
        val effH = if (swapDims) rawW else rawH
        val yCap = yDirect.capacity()
        val uCap = uDirect.capacity()
        val vCap = vDirect.capacity()

        val m0 = if (bgrOrder) HALPE26_IMAGENET_MEAN_B else HALPE26_IMAGENET_MEAN_R
        val m1 = HALPE26_IMAGENET_MEAN_G
        val m2 = if (bgrOrder) HALPE26_IMAGENET_MEAN_R else HALPE26_IMAGENET_MEAN_B
        val s0 = if (bgrOrder) HALPE26_IMAGENET_INV_STD_B else HALPE26_IMAGENET_INV_STD_R
        val s1 = HALPE26_IMAGENET_INV_STD_G
        val s2 = if (bgrOrder) HALPE26_IMAGENET_INV_STD_R else HALPE26_IMAGENET_INV_STD_B
        val pad0 = flushDenormal(-m0 * s0)
        val pad1 = flushDenormal(-m1 * s1)
        val pad2 = flushDenormal(-m2 * s2)
        val scaleX = roiW / POSE_ROI_INPUT_W.toFloat()
        val scaleY = roiH / POSE_ROI_INPUT_H.toFloat()
        val maxX = (effW - 1).toFloat()
        val maxY = (effH - 1).toFloat()
        val planeBytes = POSE_ROI_PLANE_FLOATS * 4
        val plane2Bytes = 2 * planeBytes

        for (oy in 0 until POSE_ROI_INPUT_H) {
            val sy = roiY + (oy.toFloat() + 0.5f) * scaleY - 0.5f
            val dstRow = oy * POSE_ROI_INPUT_W
            if (sy < 0f || sy > maxY) {
                for (ox in 0 until POSE_ROI_INPUT_W) {
                    val bOff = (dstRow + ox) * 4
                    outNchwDirect.putFloat(bOff, pad0)
                    outNchwDirect.putFloat(planeBytes + bOff, pad1)
                    outNchwDirect.putFloat(plane2Bytes + bOff, pad2)
                }
                continue
            }
            val iy0 = min(sy.toInt(), effH - 1)
            val iy1 = min(iy0 + 1, effH - 1)
            val wy = sy - iy0.toFloat()
            for (ox in 0 until POSE_ROI_INPUT_W) {
                val sx = roiX + (ox.toFloat() + 0.5f) * scaleX - 0.5f
                val bOff = (dstRow + ox) * 4
                if (sx < 0f || sx > maxX) {
                    outNchwDirect.putFloat(bOff, pad0)
                    outNchwDirect.putFloat(planeBytes + bOff, pad1)
                    outNchwDirect.putFloat(plane2Bytes + bOff, pad2)
                    continue
                }
                val ix0 = min(sx.toInt(), effW - 1)
                val ix1 = min(ix0 + 1, effW - 1)
                val wx = sx - ix0.toFloat()
                val w00 = (1f - wx) * (1f - wy)
                val w10 = wx * (1f - wy)
                val w01 = (1f - wx) * wy
                val w11 = wx * wy

                val p00 = sampleYuv420RgbPacked(
                    yDirect, yCap, uDirect, uCap, vDirect, vCap,
                    yRowStride, yPixelStride, uRowStride, uPixelStride, vRowStride, vPixelStride,
                    effW, effH, normRot, ix0, iy0
                )
                val p10 = sampleYuv420RgbPacked(
                    yDirect, yCap, uDirect, uCap, vDirect, vCap,
                    yRowStride, yPixelStride, uRowStride, uPixelStride, vRowStride, vPixelStride,
                    effW, effH, normRot, ix1, iy0
                )
                val p01 = sampleYuv420RgbPacked(
                    yDirect, yCap, uDirect, uCap, vDirect, vCap,
                    yRowStride, yPixelStride, uRowStride, uPixelStride, vRowStride, vPixelStride,
                    effW, effH, normRot, ix0, iy1
                )
                val p11 = sampleYuv420RgbPacked(
                    yDirect, yCap, uDirect, uCap, vDirect, vCap,
                    yRowStride, yPixelStride, uRowStride, uPixelStride, vRowStride, vPixelStride,
                    effW, effH, normRot, ix1, iy1
                )

                val r = ((p00 ushr 16) and 0xFF) * w00 + ((p10 ushr 16) and 0xFF) * w10 +
                    ((p01 ushr 16) and 0xFF) * w01 + ((p11 ushr 16) and 0xFF) * w11
                val g = ((p00 ushr 8) and 0xFF) * w00 + ((p10 ushr 8) and 0xFF) * w10 +
                    ((p01 ushr 8) and 0xFF) * w01 + ((p11 ushr 8) and 0xFF) * w11
                val b = (p00 and 0xFF) * w00 + (p10 and 0xFF) * w10 +
                    (p01 and 0xFF) * w01 + (p11 and 0xFF) * w11

                val c0 = if (bgrOrder) b else r
                val c2 = if (bgrOrder) r else b
                outNchwDirect.putFloat(bOff, flushDenormal((c0 - m0) * s0))
                outNchwDirect.putFloat(planeBytes + bOff, flushDenormal((g - m1) * s1))
                outNchwDirect.putFloat(plane2Bytes + bOff, flushDenormal((c2 - m2) * s2))
            }
        }
        return true
    }

    private fun yuvBt601ToRgbPacked(yVal: Int, uVal: Int, vVal: Int): Int {
        val c = (yVal - 16).coerceAtLeast(0)
        val d = uVal - 128
        val e = vVal - 128
        val r = ((298 * c + 409 * e + 128) shr 8).coerceIn(0, 255)
        val g = ((298 * c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
        val b = ((298 * c + 516 * d + 128) shr 8).coerceIn(0, 255)
        return (r shl 16) or (g shl 8) or b
    }

    private fun sampleNv21RgbPacked(
        nv21Direct: ByteBuffer,
        nvCap: Int,
        ySize: Int,
        rawW: Int,
        effW: Int,
        effH: Int,
        normRot: Int,
        col: Int,
        row: Int
    ): Int {
        val srcRow: Int
        val srcCol: Int
        when (normRot) {
            90 -> {
                srcRow = effW - 1 - col
                srcCol = row
            }
            180 -> {
                srcRow = effH - 1 - row
                srcCol = effW - 1 - col
            }
            270 -> {
                srcRow = col
                srcCol = effH - 1 - row
            }
            else -> {
                srcRow = row
                srcCol = col
            }
        }
        val yIdx = srcRow * rawW + srcCol
        val yVal = if (yIdx in 0 until nvCap) (nv21Direct.get(yIdx).toInt() and 0xFF) else 16
        val uvOff = ySize + (srcRow ushr 1) * rawW + (srcCol and 1.inv())
        val vVal = if (uvOff in 0 until nvCap) (nv21Direct.get(uvOff).toInt() and 0xFF) else 128
        val uVal = if (uvOff + 1 in 0 until nvCap) (nv21Direct.get(uvOff + 1).toInt() and 0xFF) else 128
        return yuvBt601ToRgbPacked(yVal, uVal, vVal)
    }

    private fun sampleYuv420RgbPacked(
        yDirect: ByteBuffer,
        yCap: Int,
        uDirect: ByteBuffer,
        uCap: Int,
        vDirect: ByteBuffer,
        vCap: Int,
        yRowStride: Int,
        yPixelStride: Int,
        uRowStride: Int,
        uPixelStride: Int,
        vRowStride: Int,
        vPixelStride: Int,
        effW: Int,
        effH: Int,
        normRot: Int,
        col: Int,
        row: Int
    ): Int {
        val srcRow: Int
        val srcCol: Int
        when (normRot) {
            90 -> {
                srcRow = effW - 1 - col
                srcCol = row
            }
            180 -> {
                srcRow = effH - 1 - row
                srcCol = effW - 1 - col
            }
            270 -> {
                srcRow = col
                srcCol = effH - 1 - row
            }
            else -> {
                srcRow = row
                srcCol = col
            }
        }
        val yIdx = srcRow * yRowStride + srcCol * yPixelStride
        val uvRow = srcRow ushr 1
        val uvCol = srcCol ushr 1
        val uIdx = uvRow * uRowStride + uvCol * uPixelStride
        val vIdx = uvRow * vRowStride + uvCol * vPixelStride
        val yVal = if (yIdx in 0 until yCap) (yDirect.get(yIdx).toInt() and 0xFF) else 16
        val uVal = if (uIdx in 0 until uCap) (uDirect.get(uIdx).toInt() and 0xFF) else 128
        val vVal = if (vIdx in 0 until vCap) (vDirect.get(vIdx).toInt() and 0xFF) else 128
        return yuvBt601ToRgbPacked(yVal, uVal, vVal)
    }

    /**
     * Zero-GC Halpe26 1D SimCC local soft-argmax decode + ROI unprojection into 26 `[x, y, conf]`
     * keypoints in original upright frame pixel space (`outXycDirect`, 312 bytes).
     */
    fun decodeSimCcHalpe26UnprojectDirect(
        simccXDirect: ByteBuffer?,
        simccYDirect: ByteBuffer?,
        numBinsX: Int,
        numBinsY: Int,
        splitRatio: Float = 2.0f,
        windowRadius: Int = 4,
        temperature: Float = 1.0f,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        outXycDirect: ByteBuffer?
    ): Boolean {
        if (numBinsX <= 0 || numBinsY <= 0) return false
        if (!splitRatio.isFinite() || splitRatio <= 0f ||
            !roiX.isFinite() || !roiY.isFinite() || !roiW.isFinite() || !roiH.isFinite() ||
            roiW <= 0f || roiH <= 0f
        ) {
            return false
        }
        if (simccXDirect == null || simccYDirect == null || outXycDirect == null) return false
        if (!simccXDirect.isDirect || !simccYDirect.isDirect || !outXycDirect.isDirect) return false
        if (simccXDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            simccYDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            outXycDirect.order() != ByteOrder.LITTLE_ENDIAN
        ) {
            return false
        }
        val reqXBytes = HALPE26_NUM_KEYPOINTS.toLong() * numBinsX.toLong() * 4L
        val reqYBytes = HALPE26_NUM_KEYPOINTS.toLong() * numBinsY.toLong() * 4L
        if (reqXBytes <= 0L || reqYBytes <= 0L ||
            simccXDirect.capacity().toLong() < reqXBytes ||
            simccYDirect.capacity().toLong() < reqYBytes ||
            outXycDirect.capacity() < POSE_ROI_KEYPOINTS_BYTES
        ) {
            return false
        }
        if (outXycDirect === simccXDirect || outXycDirect === simccYDirect) return false
        if (isNativeLoaded.get()) {
            return nativeDecodeSimCcHalpe26UnprojectDirect(
                simccXDirect, simccYDirect, numBinsX, numBinsY,
                splitRatio, windowRadius, temperature,
                roiX, roiY, roiW, roiH, outXycDirect
            ) == 1
        }
        val safeTemp = if (temperature.isFinite() && temperature > 1e-4f) temperature else SIMCC_DEFAULT_TEMP
        val safeRadius = windowRadius.coerceIn(1, 16)
        val invSplit = 1.0f / splitRatio
        val invTemp = 1.0 / safeTemp.toDouble()
        val scaleX = roiW / POSE_ROI_INPUT_W.toFloat()
        val scaleY = roiH / POSE_ROI_INPUT_H.toFloat()

        for (k in 0 until HALPE26_NUM_KEYPOINTS) {
            val xBase = k * numBinsX * 4
            val yBase = k * numBinsY * 4
            var bestX = -1
            var maxX = Float.NEGATIVE_INFINITY
            var minX = Float.POSITIVE_INFINITY
            for (i in 0 until numBinsX) {
                val v = simccXDirect.getFloat(xBase + i * 4)
                if (!v.isFinite()) continue
                if (v > maxX) { maxX = v; bestX = i }
                if (v < minX) minX = v
            }
            val spanX = if (bestX >= 0 && minX.isFinite()) maxX - minX else 0f

            var bestY = -1
            var maxY = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            for (i in 0 until numBinsY) {
                val v = simccYDirect.getFloat(yBase + i * 4)
                if (!v.isFinite()) continue
                if (v > maxY) { maxY = v; bestY = i }
                if (v < minY) minY = v
            }
            val spanY = if (bestY >= 0 && minY.isFinite()) maxY - minY else 0f

            val outOff = k * 12
            if (bestX < 0 || bestY < 0) {
                outXycDirect.putFloat(outOff, 0f)
                outXycDirect.putFloat(outOff + 4, 0f)
                outXycDirect.putFloat(outOff + 8, 0f)
                continue
            }

            val loX = max(bestX - safeRadius, 0)
            val hiX = min(bestX + safeRadius, numBinsX - 1)
            var sumWX = 0.0
            var sumPosX = 0.0
            for (i in loX..hiX) {
                val v = simccXDirect.getFloat(xBase + i * 4)
                if (!v.isFinite()) continue
                val w = exp(((v - maxX).toDouble() * invTemp).coerceIn(-40.0, 0.0))
                sumWX += w
                sumPosX += w * i.toDouble()
            }
            val subX = if (sumWX > 1e-12) (sumPosX / sumWX).toFloat() else bestX.toFloat()

            val loY = max(bestY - safeRadius, 0)
            val hiY = min(bestY + safeRadius, numBinsY - 1)
            var sumWY = 0.0
            var sumPosY = 0.0
            for (i in loY..hiY) {
                val v = simccYDirect.getFloat(yBase + i * 4)
                if (!v.isFinite()) continue
                val w = exp(((v - maxY).toDouble() * invTemp).coerceIn(-40.0, 0.0))
                sumWY += w
                sumPosY += w * i.toDouble()
            }
            val subY = if (sumWY > 1e-12) (sumPosY / sumWY).toFloat() else bestY.toFloat()

            val conf = if (spanX < 1e-5f || spanY < 1e-5f) {
                0f
            } else {
                (0.5f * (simccSigmoidJvm(maxX) + simccSigmoidJvm(maxY))).coerceIn(0f, 1f)
            }
            if (!conf.isFinite() || conf <= 0f) {
                outXycDirect.putFloat(outOff, 0f)
                outXycDirect.putFloat(outOff + 4, 0f)
                outXycDirect.putFloat(outOff + 8, 0f)
            } else {
                val cropX = subX * invSplit
                val cropY = subY * invSplit
                val frameX = roiX + (cropX + 0.5f) * scaleX - 0.5f
                val frameY = roiY + (cropY + 0.5f) * scaleY - 0.5f
                outXycDirect.putFloat(outOff, if (frameX.isFinite()) flushDenormal(frameX) else 0f)
                outXycDirect.putFloat(outOff + 4, if (frameY.isFinite()) flushDenormal(frameY) else 0f)
                outXycDirect.putFloat(outOff + 8, flushDenormal(conf))
            }
        }
        return true
    }

    /**
     * Zero-GC Halpe26 24-ch JVF8 feature extraction step (`enableCh12WristOrbit = false` locked
     * via `HALPE26_IN_FLAGS_OFFSET`). Routes through Rust JNI when loaded, with exact Zero-GC
     * host-JVM fallback for unit tests.
     */
    fun extractHalpe26StepDirect(
        stateDirect: ByteBuffer?,
        inFrameDirect: ByteBuffer?,
        outFrameDirect: ByteBuffer?
    ): Boolean {
        if (stateDirect == null || inFrameDirect == null || outFrameDirect == null) return false
        if (!stateDirect.isDirect || !inFrameDirect.isDirect || !outFrameDirect.isDirect) return false
        if (stateDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            inFrameDirect.order() != ByteOrder.LITTLE_ENDIAN ||
            outFrameDirect.order() != ByteOrder.LITTLE_ENDIAN
        ) {
            return false
        }
        if (stateDirect.capacity() < HALPE26_STATE_BYTES ||
            inFrameDirect.capacity() < HALPE26_IN_BYTES ||
            outFrameDirect.capacity() < HALPE26_OUT_BYTES
        ) {
            return false
        }
        if (stateDirect === inFrameDirect ||
            stateDirect === outFrameDirect ||
            inFrameDirect === outFrameDirect
        ) {
            return false
        }
        if (isNativeLoaded.get()) {
            return nativeExtractHalpe26StepDirect(stateDirect, inFrameDirect, outFrameDirect) == 1
        }
        val s = halpe26JvmScratch.get() ?: return false
        return halpe26StepFallback(stateDirect, inFrameDirect, outFrameDirect, s)
    }

    private fun halpe26WrapPi(delta: Float): Float {
        if (!delta.isFinite()) return 0f
        val tau = (2.0 * PI).toFloat()
        var a = (delta + PI.toFloat()) % tau
        if (a < 0f) a += tau
        return a - PI.toFloat()
    }

    private fun halpe26OneEuroFoot(s: Halpe26JvmScratch, slot: Int, rawY: Float, dtSec: Float): Float {
        if (!rawY.isFinite()) return 0f
        val safeY = flushDenormal(rawY)
        val safeDt = if (dtSec.isFinite() && dtSec > 1e-6f) dtSec else (1.0f / 30.0f)
        if (!s.footInit[slot]) {
            s.footXPrev[slot] = safeY
            s.footDxPrev[slot] = 0f
            s.footInit[slot] = true
            return safeY
        }
        val aD = oneEuroSmoothingFactor(safeDt, 1.0f)
        val dx = ((safeY.toDouble() - s.footXPrev[slot].toDouble()) / safeDt.toDouble())
            .coerceIn(-Float.MAX_VALUE.toDouble(), Float.MAX_VALUE.toDouble()).toFloat()
        val edx = flushDenormal(aD * dx + (1.0f - aD) * s.footDxPrev[slot])
        val cutoff = 1.2f + 0.05f * abs(edx)
        val aX = oneEuroSmoothingFactor(safeDt, cutoff)
        val xHat = flushDenormal(
            (aX.toDouble() * safeY.toDouble() + (1.0 - aX).toDouble() * s.footXPrev[slot].toDouble()).toFloat()
        )
        return if (xHat.isFinite() && edx.isFinite()) {
            s.footXPrev[slot] = xHat
            s.footDxPrev[slot] = edx
            xHat
        } else {
            s.footXPrev[slot]
        }
    }

    private fun halpe26OneEuroHipVel(s: Halpe26JvmScratch, isY: Boolean, rawV: Float, dtSec: Float): Float {
        if (!rawV.isFinite()) return 0f
        val safeV = flushDenormal(rawV)
        val safeDt = if (dtSec.isFinite() && dtSec > 1e-6f) dtSec else (1.0f / 30.0f)
        val inited = if (isY) s.hipVyInit else s.hipVxInit
        if (!inited) {
            if (isY) {
                s.hipVyPrev = safeV; s.hipVyDxPrev = 0f; s.hipVyInit = true
            } else {
                s.hipVxPrev = safeV; s.hipVxDxPrev = 0f; s.hipVxInit = true
            }
            return safeV
        }
        val prev = if (isY) s.hipVyPrev else s.hipVxPrev
        val dxPrev = if (isY) s.hipVyDxPrev else s.hipVxDxPrev
        val aD = oneEuroSmoothingFactor(safeDt, 1.0f)
        val dx = ((safeV.toDouble() - prev.toDouble()) / safeDt.toDouble())
            .coerceIn(-Float.MAX_VALUE.toDouble(), Float.MAX_VALUE.toDouble()).toFloat()
        val edx = flushDenormal(aD * dx + (1.0f - aD) * dxPrev)
        val cutoff = 2.0f + 0.05f * abs(edx)
        val aX = oneEuroSmoothingFactor(safeDt, cutoff)
        val xHat = flushDenormal((aX.toDouble() * safeV.toDouble() + (1.0 - aX).toDouble() * prev.toDouble()).toFloat())
        return if (xHat.isFinite() && edx.isFinite()) {
            if (isY) {
                s.hipVyPrev = xHat; s.hipVyDxPrev = edx
            } else {
                s.hipVxPrev = xHat; s.hipVxDxPrev = edx
            }
            xHat
        } else {
            prev
        }
    }

    private fun halpe26KneeFlexion(s: Halpe26JvmScratch, hIdx: Int, kIdx: Int, aIdx: Int): Float {
        if (!s.gatedValid[hIdx] || !s.gatedValid[kIdx] || !s.gatedValid[aIdx]) return 0f
        val ax = (s.gatedX[hIdx] - s.gatedX[kIdx]).toDouble()
        val ay = (s.gatedY[hIdx] - s.gatedY[kIdx]).toDouble()
        val bx = (s.gatedX[aIdx] - s.gatedX[kIdx]).toDouble()
        val by = (s.gatedY[aIdx] - s.gatedY[kIdx]).toDouble()
        val mag = hypot(ax, ay) * hypot(bx, by)
        if (!mag.isFinite() || mag < 1e-4) return 0f
        val cosTheta = ((ax * bx + ay * by) / mag).coerceIn(-1.0, 1.0)
        return clampFiniteF32(PI.toFloat() - acos(cosTheta).toFloat(), 0f, 2.6f, 0f)
    }

    private fun halpe26StepFallback(
        stateDirect: ByteBuffer,
        inDirect: ByteBuffer,
        outDirect: ByteBuffer,
        s: Halpe26JvmScratch
    ): Boolean {
        val nominalDt = 1.0f / 30.0f
        var hasBaseline = false
        var hasLastTs = false
        var hasPrevAnkMid = false
        var hasPrevHipMid = false
        var hasPrevLWristAng = false
        var hasPrevRWristAng = false
        var lastTsNs = 0L
        var derivCount = 0
        var sgCount = 0
        var smTorso = 120f
        var smLeg = 140f
        var smHipY = 0f
        var smShY = 0f
        var smAnkY = 0f
        var prevAnkMidY = 0f
        var prevHipMidX = 0f
        var prevHipMidY = 0f
        var emaHipVx2 = 0f
        var emaHipVy2 = 0f
        var prevHipNorm = 0f
        var prevAnkNorm = 0f
        var prevHipVel = 0f
        var prevAnkVel = 0f
        var prevLAnkNorm = 0f
        var prevRAnkNorm = 0f
        var prevLAnkVel = 0f
        var prevRAnkVel = 0f
        var prevAnkAccel = 0f
        var lastDtSec = nominalDt
        var prevLWristAng = 0f
        var prevRWristAng = 0f

        for (i in 0 until 4) {
            s.footXPrev[i] = 0f; s.footDxPrev[i] = 0f; s.footInit[i] = false
        }
        s.hipVxPrev = 0f; s.hipVxDxPrev = 0f; s.hipVxInit = false
        s.hipVyPrev = 0f; s.hipVyDxPrev = 0f; s.hipVyInit = false
        for (i in 0 until 5) {
            s.sgHip[i] = 0f; s.sgAnk[i] = 0f; s.sgLAnk[i] = 0f; s.sgRAnk[i] = 0f
        }
        for (i in 0 until HALPE26_NUM_KEYPOINTS) {
            s.hasLast[i] = false; s.lastX[i] = 0f; s.lastY[i] = 0f; s.drops[i] = 0
        }

        if (stateDirect.getInt(0) == HALPE26_STATE_MAGIC) {
            val flags = stateDirect.getInt(4)
            hasBaseline = (flags and 1) != 0
            hasLastTs = (flags and 2) != 0
            hasPrevAnkMid = (flags and 4) != 0
            hasPrevHipMid = (flags and 8) != 0
            for (slot in 0 until 4) {
                s.footInit[slot] = (flags and (1 shl (4 + slot))) != 0
            }
            s.hipVxInit = (flags and (1 shl 8)) != 0
            s.hipVyInit = (flags and (1 shl 9)) != 0
            hasPrevLWristAng = (flags and (1 shl 10)) != 0
            hasPrevRWristAng = (flags and (1 shl 11)) != 0
            lastTsNs = stateDirect.getLong(8)
            derivCount = max(stateDirect.getInt(16), 0)
            sgCount = stateDirect.getInt(20).coerceIn(0, 5)
            val validMask = stateDirect.getInt(24)

            val rawSmTorso = sanitizeFiniteF32(stateDirect.getFloat(32), 120f)
            smTorso = if (rawSmTorso >= 24f) rawSmTorso else 120f
            val rawSmLeg = sanitizeFiniteF32(stateDirect.getFloat(36), 140f)
            smLeg = if (rawSmLeg >= 24f * 0.85f) rawSmLeg else 140f
            smHipY = sanitizeFiniteF32(stateDirect.getFloat(40), 0f)
            smShY = sanitizeFiniteF32(stateDirect.getFloat(44), 0f)
            smAnkY = sanitizeFiniteF32(stateDirect.getFloat(48), 0f)
            prevAnkMidY = sanitizeFiniteF32(stateDirect.getFloat(52), 0f)
            prevHipMidX = sanitizeFiniteF32(stateDirect.getFloat(56), 0f)
            prevHipMidY = sanitizeFiniteF32(stateDirect.getFloat(60), 0f)
            emaHipVx2 = max(sanitizeFiniteF32(stateDirect.getFloat(64), 0f), 0f)
            emaHipVy2 = max(sanitizeFiniteF32(stateDirect.getFloat(68), 0f), 0f)
            prevHipNorm = sanitizeFiniteF32(stateDirect.getFloat(72), 0f)
            prevAnkNorm = sanitizeFiniteF32(stateDirect.getFloat(76), 0f)
            prevHipVel = sanitizeFiniteF32(stateDirect.getFloat(80), 0f)
            prevAnkVel = sanitizeFiniteF32(stateDirect.getFloat(84), 0f)
            prevLAnkNorm = sanitizeFiniteF32(stateDirect.getFloat(88), 0f)
            prevRAnkNorm = sanitizeFiniteF32(stateDirect.getFloat(92), 0f)
            prevLAnkVel = sanitizeFiniteF32(stateDirect.getFloat(96), 0f)
            prevRAnkVel = sanitizeFiniteF32(stateDirect.getFloat(100), 0f)
            prevAnkAccel = sanitizeFiniteF32(stateDirect.getFloat(104), 0f)
            val rawDt = sanitizeFiniteF32(stateDirect.getFloat(108), nominalDt)
            lastDtSec = if (rawDt > 1e-6f) rawDt else nominalDt
            prevLWristAng = sanitizeFiniteF32(stateDirect.getFloat(112), 0f)
            prevRWristAng = sanitizeFiniteF32(stateDirect.getFloat(116), 0f)

            for (slot in 0 until 4) {
                val base = 120 + slot * 8
                s.footXPrev[slot] = sanitizeFiniteF32(stateDirect.getFloat(base), 0f)
                s.footDxPrev[slot] = sanitizeFiniteF32(stateDirect.getFloat(base + 4), 0f)
            }
            s.hipVxPrev = sanitizeFiniteF32(stateDirect.getFloat(152), 0f)
            s.hipVxDxPrev = sanitizeFiniteF32(stateDirect.getFloat(156), 0f)
            s.hipVyPrev = sanitizeFiniteF32(stateDirect.getFloat(160), 0f)
            s.hipVyDxPrev = sanitizeFiniteF32(stateDirect.getFloat(164), 0f)
            for (i in 0 until 5) {
                s.sgHip[i] = sanitizeFiniteF32(stateDirect.getFloat(168 + i * 4), 0f)
                s.sgAnk[i] = sanitizeFiniteF32(stateDirect.getFloat(188 + i * 4), 0f)
                s.sgLAnk[i] = sanitizeFiniteF32(stateDirect.getFloat(208 + i * 4), 0f)
                s.sgRAnk[i] = sanitizeFiniteF32(stateDirect.getFloat(228 + i * 4), 0f)
            }
            for (i in 0 until HALPE26_NUM_KEYPOINTS) {
                s.hasLast[i] = (validMask and (1 shl i)) != 0
                s.lastX[i] = sanitizeFiniteF32(stateDirect.getFloat(248 + i * 4), 0f)
                s.lastY[i] = sanitizeFiniteF32(stateDirect.getFloat(352 + i * 4), 0f)
                s.drops[i] = stateDirect.getInt(456 + i * 4).coerceIn(0, 2)
            }
        }

        val tsNs = inDirect.getLong(HALPE26_IN_TIMESTAMP_NS_OFFSET)
        val effH = max(inDirect.getInt(HALPE26_IN_IMAGE_HEIGHT_OFFSET), 1).toFloat()
        val inFlags = inDirect.getInt(HALPE26_IN_FLAGS_OFFSET)
        val enableCh12 = (inFlags and HALPE26_IN_FLAG_ENABLE_CH12_WRIST_ORBIT) != 0
        val audioWhip = inDirect.getFloat(HALPE26_IN_AUDIO_WHIP_OFFSET)
        val audioMadZ = inDirect.getFloat(HALPE26_IN_AUDIO_MAD_Z_OFFSET)
        val optEnergy = inDirect.getFloat(HALPE26_IN_OPTICAL_ENERGY_OFFSET)
        val presentMask = inDirect.getInt(HALPE26_IN_PRESENT_MASK_OFFSET)

        for (k in 0 until HALPE26_NUM_KEYPOINTS) {
            val isCore = k == HALPE26_LEFT_SHOULDER || k == HALPE26_RIGHT_SHOULDER ||
                k == HALPE26_NECK || k == HALPE26_LEFT_HIP || k == HALPE26_RIGHT_HIP ||
                k == HALPE26_HIP_CENTER
            val minConf = if (isCore) 0.35f else 0.40f
            val present = (presentMask and (1 shl k)) != 0
            val off = HALPE26_IN_KEYPOINTS_OFFSET + k * 12
            val x = inDirect.getFloat(off)
            val y = inDirect.getFloat(off + 4)
            val c = inDirect.getFloat(off + 8)
            if (present && c.isFinite() && c >= minConf && x.isFinite() && y.isFinite()) {
                val sx = flushDenormal(x)
                val sy = flushDenormal(y)
                s.lastX[k] = sx; s.lastY[k] = sy; s.hasLast[k] = true; s.drops[k] = 0
                s.gatedX[k] = sx; s.gatedY[k] = sy; s.gatedValid[k] = true
            } else if (s.hasLast[k] && s.drops[k] < 2) {
                s.drops[k]++
                s.gatedX[k] = s.lastX[k]; s.gatedY[k] = s.lastY[k]; s.gatedValid[k] = true
            } else {
                s.gatedValid[k] = false
            }
        }

        val dtNs = if (hasLastTs) tsNs - lastTsNs else 0L
        val filterDtSec = if (hasLastTs) {
            if (dtNs >= 500_000_000L || dtNs <= 0L) {
                for (slot in 0 until 4) {
                    s.footInit[slot] = false; s.footXPrev[slot] = 0f; s.footDxPrev[slot] = 0f
                }
                s.hipVxInit = false; s.hipVxPrev = 0f; s.hipVxDxPrev = 0f
                s.hipVyInit = false; s.hipVyPrev = 0f; s.hipVyDxPrev = 0f
                if (dtNs >= 2_000_000_000L || dtNs <= 0L) hasBaseline = false
                hasPrevAnkMid = false; prevAnkMidY = 0f
                hasPrevHipMid = false; prevHipMidX = 0f; prevHipMidY = 0f
                emaHipVx2 = 0f; emaHipVy2 = 0f
                hasPrevLWristAng = false; hasPrevRWristAng = false
                prevLWristAng = 0f; prevRWristAng = 0f
            }
            if (dtNs in 1L until 500_000_000L) (dtNs.toDouble() * 1e-9).toFloat() else nominalDt
        } else {
            nominalDt
        }

        val hasLAnk = s.gatedValid[HALPE26_LEFT_ANKLE]
        val hasRAnk = s.gatedValid[HALPE26_RIGHT_ANKLE]
        val hasLHeel = s.gatedValid[HALPE26_LEFT_HEEL]
        val hasRHeel = s.gatedValid[HALPE26_RIGHT_HEEL]
        val lAnkY = if (hasLAnk) halpe26OneEuroFoot(s, 0, s.gatedY[HALPE26_LEFT_ANKLE], filterDtSec) else 0f
        val rAnkY = if (hasRAnk) halpe26OneEuroFoot(s, 1, s.gatedY[HALPE26_RIGHT_ANKLE], filterDtSec) else 0f
        val lHeelY = if (hasLHeel) halpe26OneEuroFoot(s, 2, s.gatedY[HALPE26_LEFT_HEEL], filterDtSec) else 0f
        val rHeelY = if (hasRHeel) halpe26OneEuroFoot(s, 3, s.gatedY[HALPE26_RIGHT_HEEL], filterDtSec) else 0f

        val hasLSh = s.gatedValid[HALPE26_LEFT_SHOULDER]
        val hasRSh = s.gatedValid[HALPE26_RIGHT_SHOULDER]
        val hasNeck = s.gatedValid[HALPE26_NECK]
        val shMidY = when {
            hasLSh && hasRSh -> 0.5f * (s.gatedY[HALPE26_LEFT_SHOULDER] + s.gatedY[HALPE26_RIGHT_SHOULDER])
            hasLSh -> if (hasNeck) s.gatedY[HALPE26_NECK] else s.gatedY[HALPE26_LEFT_SHOULDER]
            hasRSh -> if (hasNeck) s.gatedY[HALPE26_NECK] else s.gatedY[HALPE26_RIGHT_SHOULDER]
            hasNeck -> s.gatedY[HALPE26_NECK]
            else -> effH * 0.30f
        }
        val hasLHip = s.gatedValid[HALPE26_LEFT_HIP]
        val hasRHip = s.gatedValid[HALPE26_RIGHT_HIP]
        val hasHipC = s.gatedValid[HALPE26_HIP_CENTER]
        val hipMidY = when {
            hasLHip && hasRHip -> 0.5f * (s.gatedY[HALPE26_LEFT_HIP] + s.gatedY[HALPE26_RIGHT_HIP])
            hasLHip -> if (hasHipC) s.gatedY[HALPE26_HIP_CENTER] else s.gatedY[HALPE26_LEFT_HIP]
            hasRHip -> if (hasHipC) s.gatedY[HALPE26_HIP_CENTER] else s.gatedY[HALPE26_RIGHT_HIP]
            hasHipC -> s.gatedY[HALPE26_HIP_CENTER]
            else -> shMidY + effH * 0.22f
        }
        val rawTorso = if (abs(hipMidY - shMidY).isFinite()) max(abs(hipMidY - shMidY), 24f) else 24f
        val ankMidY = when {
            hasLAnk && hasRAnk -> 0.5f * (lAnkY + rAnkY)
            hasLAnk -> lAnkY
            hasRAnk -> rAnkY
            else -> hipMidY + rawTorso * 1.15f
        }
        val rawLeg = if (abs(ankMidY - hipMidY).isFinite()) max(abs(ankMidY - hipMidY), rawTorso * 0.85f) else rawTorso * 0.85f

        if (!hasBaseline) {
            smTorso = rawTorso; smLeg = rawLeg; smHipY = hipMidY; smShY = shMidY; smAnkY = ankMidY
            hasBaseline = true
        } else {
            val aScale = (1.0 - exp(-filterDtSec.toDouble() / 0.40)).toFloat().coerceIn(0.02f, 0.35f)
            val aBase = (1.0 - exp(-filterDtSec.toDouble() / 0.80)).toFloat().coerceIn(0.01f, 0.25f)
            smTorso = sanitizeFiniteF32(smTorso * (1f - aScale) + rawTorso * aScale, rawTorso)
            smLeg = sanitizeFiniteF32(smLeg * (1f - aScale) + rawLeg * aScale, rawLeg)
            smHipY = sanitizeFiniteF32(smHipY * (1f - aBase) + hipMidY * aBase, hipMidY)
            smShY = sanitizeFiniteF32(smShY * (1f - aBase) + shMidY * aBase, shMidY)
            smAnkY = sanitizeFiniteF32(smAnkY * (1f - aBase) + ankMidY * aBase, ankMidY)
        }

        val scale = if (smTorso.isFinite()) max(smTorso, 24f) else 120f
        val legScale = if (smLeg.isFinite()) max(smLeg, 24f) else 140f

        for (i in 0 until JVF8_NUM_CHANNELS) s.ch[i] = 0f
        s.ch[0] = clampFiniteF32((smHipY - hipMidY) / scale, -3f, 3f, 0f)
        s.ch[1] = clampFiniteF32((smShY - shMidY) / scale, -3f, 3f, 0f)
        s.ch[2] = if (hasLAnk) clampFiniteF32((smAnkY - lAnkY) / legScale, -3f, 3f, 0f) else 0f
        s.ch[3] = if (hasRAnk) clampFiniteF32((smAnkY - rAnkY) / legScale, -3f, 3f, 0f) else 0f
        s.ch[4] = if (hasLAnk && hasRAnk) clampFiniteF32((lAnkY - rAnkY) / legScale, -2.5f, 2.5f, 0f) else 0f
        s.ch[5] = halpe26KneeFlexion(s, HALPE26_LEFT_HIP, HALPE26_LEFT_KNEE, HALPE26_LEFT_ANKLE)
        s.ch[6] = halpe26KneeFlexion(s, HALPE26_RIGHT_HIP, HALPE26_RIGHT_KNEE, HALPE26_RIGHT_ANKLE)
        s.ch[7] = if (s.gatedValid[HALPE26_LEFT_KNEE] && s.gatedValid[HALPE26_RIGHT_KNEE]) {
            clampFiniteF32((s.gatedY[HALPE26_LEFT_KNEE] - s.gatedY[HALPE26_RIGHT_KNEE]) / legScale, -2.5f, 2.5f, 0f)
        } else 0f

        val hasLBig = s.gatedValid[HALPE26_LEFT_BIG_TOE]
        val hasLSmall = s.gatedValid[HALPE26_LEFT_SMALL_TOE]
        val hasLToe = hasLBig || hasLSmall
        val lToeY = when {
            hasLBig && hasLSmall -> 0.5f * (s.gatedY[HALPE26_LEFT_BIG_TOE] + s.gatedY[HALPE26_LEFT_SMALL_TOE])
            hasLBig -> s.gatedY[HALPE26_LEFT_BIG_TOE]
            hasLSmall -> s.gatedY[HALPE26_LEFT_SMALL_TOE]
            else -> 0f
        }
        val hasRBig = s.gatedValid[HALPE26_RIGHT_BIG_TOE]
        val hasRSmall = s.gatedValid[HALPE26_RIGHT_SMALL_TOE]
        val hasRToe = hasRBig || hasRSmall
        val rToeY = when {
            hasRBig && hasRSmall -> 0.5f * (s.gatedY[HALPE26_RIGHT_BIG_TOE] + s.gatedY[HALPE26_RIGHT_SMALL_TOE])
            hasRBig -> s.gatedY[HALPE26_RIGHT_BIG_TOE]
            hasRSmall -> s.gatedY[HALPE26_RIGHT_SMALL_TOE]
            else -> 0f
        }
        s.ch[8] = if (hasLHeel && hasLToe) clampFiniteF32((lToeY - lHeelY) / scale, -1.5f, 1.5f, 0f) else 0f
        s.ch[9] = if (hasRHeel && hasRToe) clampFiniteF32((rToeY - rHeelY) / scale, -1.5f, 1.5f, 0f) else 0f

        val shSpanFloor = scale * 0.40f
        val shSpan = if (hasLSh && hasRSh) {
            val d = abs(s.gatedX[HALPE26_LEFT_SHOULDER] - s.gatedX[HALPE26_RIGHT_SHOULDER])
            if (d.isFinite()) max(d, shSpanFloor) else max(scale * 0.65f, shSpanFloor)
        } else {
            max(scale * 0.65f, shSpanFloor)
        }
        val shSign = if (hasLSh && hasRSh && s.gatedX[HALPE26_LEFT_SHOULDER] < s.gatedX[HALPE26_RIGHT_SHOULDER]) 1f else -1f
        val hasLW = s.gatedValid[HALPE26_LEFT_WRIST]
        val hasRW = s.gatedValid[HALPE26_RIGHT_WRIST]
        s.ch[10] = if (hasLW && hasRW) {
            clampFiniteF32(abs(s.gatedX[HALPE26_LEFT_WRIST] - s.gatedX[HALPE26_RIGHT_WRIST]) / shSpan, 0f, 3.5f, 1f)
        } else 1f
        s.ch[11] = if (hasLW && hasRW) {
            clampFiniteF32(((s.gatedX[HALPE26_RIGHT_WRIST] - s.gatedX[HALPE26_LEFT_WRIST]) * shSign) / shSpan, -2.5f, 2.5f, 1f)
        } else 1f

        val dtRatio = (filterDtSec / nominalDt).coerceIn(0.1f, 15.0f)
        var hasLOrb = false
        var lOrb = 0f
        if (s.gatedValid[HALPE26_LEFT_ELBOW] && hasLW) {
            val dx = s.gatedX[HALPE26_LEFT_WRIST] - s.gatedX[HALPE26_LEFT_ELBOW]
            val dy = s.gatedY[HALPE26_LEFT_WRIST] - s.gatedY[HALPE26_LEFT_ELBOW]
            if (hypot(dx.toDouble(), dy.toDouble()) > 1e-3) {
                val ang = atan2(dy, dx)
                if (hasPrevLWristAng) {
                    lOrb = abs(halpe26WrapPi(ang - prevLWristAng)) / dtRatio
                    hasLOrb = true
                }
                prevLWristAng = flushDenormal(ang)
                hasPrevLWristAng = true
            } else {
                hasPrevLWristAng = false
            }
        } else {
            hasPrevLWristAng = false
        }
        var hasROrb = false
        var rOrb = 0f
        if (s.gatedValid[HALPE26_RIGHT_ELBOW] && hasRW) {
            val dx = s.gatedX[HALPE26_RIGHT_WRIST] - s.gatedX[HALPE26_RIGHT_ELBOW]
            val dy = s.gatedY[HALPE26_RIGHT_WRIST] - s.gatedY[HALPE26_RIGHT_ELBOW]
            if (hypot(dx.toDouble(), dy.toDouble()) > 1e-3) {
                val ang = atan2(dy, dx)
                if (hasPrevRWristAng) {
                    rOrb = abs(halpe26WrapPi(ang - prevRWristAng)) / dtRatio
                    hasROrb = true
                }
                prevRWristAng = flushDenormal(ang)
                hasPrevRWristAng = true
            } else {
                hasPrevRWristAng = false
            }
        } else {
            hasPrevRWristAng = false
        }
        s.ch[12] = if (enableCh12) {
            val rawOrb = when {
                hasLOrb && hasROrb -> 0.5f * (lOrb + rOrb)
                hasLOrb -> lOrb
                hasROrb -> rOrb
                else -> 0f
            }
            clampFiniteF32(rawOrb, 0f, 2.5f, 0f)
        } else {
            0f
        }

        val yawRatio = if (hasLSh && hasRSh) {
            clampFiniteF32(abs(s.gatedX[HALPE26_LEFT_SHOULDER] - s.gatedX[HALPE26_RIGHT_SHOULDER]) / scale, 0f, 2f, 0.5f)
        } else 0.5f
        s.ch[13] = yawRatio
        s.ch[14] = clampFiniteF32(scale / effH, 0.02f, 1.0f, 0.02f)

        val cLa = if ((presentMask and (1 shl HALPE26_LEFT_ANKLE)) != 0) {
            val c = inDirect.getFloat(HALPE26_IN_KEYPOINTS_OFFSET + HALPE26_LEFT_ANKLE * 12 + 8)
            if (c.isFinite()) c.coerceIn(0f, 1f) else 0f
        } else 0f
        val cRa = if ((presentMask and (1 shl HALPE26_RIGHT_ANKLE)) != 0) {
            val c = inDirect.getFloat(HALPE26_IN_KEYPOINTS_OFFSET + HALPE26_RIGHT_ANKLE * 12 + 8)
            if (c.isFinite()) c.coerceIn(0f, 1f) else 0f
        } else 0f
        val cLw = if ((presentMask and (1 shl HALPE26_LEFT_WRIST)) != 0) {
            val c = inDirect.getFloat(HALPE26_IN_KEYPOINTS_OFFSET + HALPE26_LEFT_WRIST * 12 + 8)
            if (c.isFinite()) c.coerceIn(0f, 1f) else 0f
        } else 0f
        val cRw = if ((presentMask and (1 shl HALPE26_RIGHT_WRIST)) != 0) {
            val c = inDirect.getFloat(HALPE26_IN_KEYPOINTS_OFFSET + HALPE26_RIGHT_WRIST * 12 + 8)
            if (c.isFinite()) c.coerceIn(0f, 1f) else 0f
        } else 0f
        val meanDistal = clampFiniteF32((cLa + cRa + cLw + cRw) * 0.25f, 0f, 1f, 0f)
        s.ch[15] = meanDistal
        s.ch[16] = clampFiniteF32(audioWhip, 0f, 4f, 0f)
        s.ch[17] = clampFiniteF32(audioMadZ, -2f, 6f, 0f)

        val proxyCh18 = if (hasPrevAnkMid && prevAnkMidY.isFinite() && ankMidY.isFinite()) {
            clampFiniteF32(abs(ankMidY - prevAnkMidY) / (legScale * 0.12f), 0f, 6f, 0f)
        } else 0f
        if (ankMidY.isFinite()) {
            prevAnkMidY = flushDenormal(ankMidY); hasPrevAnkMid = true
        } else {
            hasPrevAnkMid = false
        }
        s.ch[18] = if (optEnergy.isFinite() && optEnergy > 0f) clampFiniteF32(optEnergy, 0f, 6f, 0f) else proxyCh18
        s.ch[19] = if (hasLAnk && hasRAnk && scale > 1e-4f) {
            clampFiniteF32(abs(s.gatedX[HALPE26_LEFT_ANKLE] - s.gatedX[HALPE26_RIGHT_ANKLE]) / scale, 0f, 6f, 0f)
        } else 0f

        when {
            hasLW && hasRW -> {
                s.ch[20] = clampFiniteF32((hipMidY - 0.5f * (s.gatedY[HALPE26_LEFT_WRIST] + s.gatedY[HALPE26_RIGHT_WRIST])) / scale, -2.5f, 3.0f, 0f)
                s.ch[21] = clampFiniteF32((s.gatedY[HALPE26_LEFT_WRIST] - s.gatedY[HALPE26_RIGHT_WRIST]) / scale, -3f, 3f, 0f)
            }
            hasLW -> {
                s.ch[20] = clampFiniteF32((hipMidY - s.gatedY[HALPE26_LEFT_WRIST]) / scale, -2.5f, 3.0f, 0f)
                s.ch[21] = 0f
            }
            hasRW -> {
                s.ch[20] = clampFiniteF32((hipMidY - s.gatedY[HALPE26_RIGHT_WRIST]) / scale, -2.5f, 3.0f, 0f)
                s.ch[21] = 0f
            }
        }

        val hasHipX = hasLHip || hasRHip || hasHipC
        val hipMidX = when {
            hasLHip && hasRHip -> 0.5f * (s.gatedX[HALPE26_LEFT_HIP] + s.gatedX[HALPE26_RIGHT_HIP])
            hasLHip -> if (hasHipC) s.gatedX[HALPE26_HIP_CENTER] else s.gatedX[HALPE26_LEFT_HIP]
            hasRHip -> if (hasHipC) s.gatedX[HALPE26_HIP_CENTER] else s.gatedX[HALPE26_RIGHT_HIP]
            hasHipC -> s.gatedX[HALPE26_HIP_CENTER]
            else -> 0f
        }
        if (hasHipX) {
            if (hipMidX.isFinite() && hipMidY.isFinite() && hasPrevHipMid && prevHipMidX.isFinite() && prevHipMidY.isFinite()) {
                val dxHip = (hipMidX - prevHipMidX) / scale
                val dyHip = (hipMidY - prevHipMidY) / scale
                if (dxHip.isFinite() && dyHip.isFinite()) {
                    val smVx = sanitizeFiniteF32(halpe26OneEuroHipVel(s, false, dxHip, filterDtSec), 0f)
                    val smVy = sanitizeFiniteF32(halpe26OneEuroHipVel(s, true, dyHip, filterDtSec), 0f)
                    val aKe = (1.0 - exp(-filterDtSec.toDouble() / 0.2498)).toFloat().coerceIn(0.01f, 0.90f)
                    emaHipVx2 = sanitizeFiniteF32(emaHipVx2 * (1f - aKe) + (smVx * smVx) * aKe, 0f)
                    emaHipVy2 = sanitizeFiniteF32(emaHipVy2 * (1f - aKe) + (smVy * smVy) * aKe, 0f)
                    s.ch[22] = clampFiniteF32(emaHipVy2 / (emaHipVy2 + emaHipVx2 + 1e-6f), 0f, 1f, 0f)
                }
            }
            if (hipMidX.isFinite() && hipMidY.isFinite()) {
                prevHipMidX = flushDenormal(hipMidX)
                prevHipMidY = flushDenormal(hipMidY)
                hasPrevHipMid = true
            }
        }

        val hasDElbL = s.gatedValid[HALPE26_LEFT_ELBOW] && hasLSh
        val dElbL = if (hasDElbL) (s.gatedY[HALPE26_LEFT_ELBOW] - s.gatedY[HALPE26_LEFT_SHOULDER]) / scale else 0f
        val hasDElbR = s.gatedValid[HALPE26_RIGHT_ELBOW] && hasRSh
        val dElbR = if (hasDElbR) (s.gatedY[HALPE26_RIGHT_ELBOW] - s.gatedY[HALPE26_RIGHT_SHOULDER]) / scale else 0f
        val elbRel = when {
            hasDElbL && dElbL.isFinite() && hasDElbR && dElbR.isFinite() -> 0.5f * (dElbL + dElbR)
            hasDElbL && dElbL.isFinite() -> dElbL
            hasDElbR && dElbR.isFinite() -> dElbR
            else -> 0f
        }
        s.ch[23] = clampFiniteF32(elbRel, -2.0f, 2.5f, 0f)

        val ankMidNorm = 0.5f * (s.ch[2] + s.ch[3])
        val ankDiff = abs(s.ch[2] - s.ch[3])
        var asym = clampFiniteF32(ankDiff, 0f, 5f, 0f)
        var hipVelOut = 0f
        var hipAccelOut = 0f
        var ankVelOut = 0f
        var ankAccelOut = 0f
        var ankJerkOut = 0f
        var tripFlag = false
        var walkFlag = false

        fun pushSg(hv: Float, av: Float, lav: Float, rav: Float) {
            if (sgCount < 5) {
                s.sgHip[sgCount] = hv; s.sgAnk[sgCount] = av; s.sgLAnk[sgCount] = lav; s.sgRAnk[sgCount] = rav
                sgCount++
            } else {
                for (i in 0 until 4) {
                    s.sgHip[i] = s.sgHip[i + 1]; s.sgAnk[i] = s.sgAnk[i + 1]
                    s.sgLAnk[i] = s.sgLAnk[i + 1]; s.sgRAnk[i] = s.sgRAnk[i + 1]
                }
                s.sgHip[4] = hv; s.sgAnk[4] = av; s.sgLAnk[4] = lav; s.sgRAnk[4] = rav
            }
        }

        if (hasLastTs && dtNs in 1L until 500_000_000L) {
            val dtSec = (dtNs.toDouble() * 1e-9).toFloat()
            pushSg(s.ch[0], ankMidNorm, s.ch[2], s.ch[3])
            val useSg = sgCount >= 5 && dtNs in 15_000_000L..80_000_000L
            val hipVel = sanitizeFiniteF32(if (useSg) jvf8SgVel5(s.sgHip, dtSec) else (s.ch[0] - prevHipNorm) / dtSec, 0f)
            val ankVel = sanitizeFiniteF32(if (useSg) jvf8SgVel5(s.sgAnk, dtSec) else (ankMidNorm - prevAnkNorm) / dtSec, 0f)
            val lAnkVel = sanitizeFiniteF32(if (useSg) jvf8SgVel5(s.sgLAnk, dtSec) else (s.ch[2] - prevLAnkNorm) / dtSec, 0f)
            val rAnkVel = sanitizeFiniteF32(if (useSg) jvf8SgVel5(s.sgRAnk, dtSec) else (s.ch[3] - prevRAnkNorm) / dtSec, 0f)
            val hipAccel = sanitizeFiniteF32((hipVel - prevHipVel) / dtSec, 0f)
            val ankAccel = sanitizeFiniteF32((ankVel - prevAnkVel) / dtSec, 0f)
            val safeJerk = clampFiniteF32(
                if (derivCount >= 1) (ankAccel - prevAnkAccel) / dtSec else 0f,
                -20_000f, 20_000f, 0f
            )
            asym = clampFiniteF32(ankDiff + abs(lAnkVel - rAnkVel) * 0.05f, 0f, 5f, 0f)
            hipVelOut = hipVel; ankVelOut = ankVel; hipAccelOut = hipAccel; ankAccelOut = ankAccel; ankJerkOut = safeJerk
            tripFlag = (abs(safeJerk) >= 4_500f && asym >= 0.35f) || (abs(safeJerk) >= 8_500f && ankAccel <= -160f)
            walkFlag = !tripFlag && ankDiff >= 0.20f && s.ch[0] < 0.045f && abs(hipVel) < 0.95f &&
                min(s.ch[2], s.ch[3]) <= 0.025f && abs(ankVel) < 2.4f
            prevHipVel = hipVel; prevAnkVel = ankVel; prevLAnkVel = lAnkVel; prevRAnkVel = rAnkVel
            prevAnkAccel = ankAccel
            if (derivCount < Int.MAX_VALUE) derivCount++
            lastDtSec = dtSec
        } else {
            if (hasLastTs) asym = 0f
            prevHipVel = 0f; prevAnkVel = 0f; prevLAnkVel = 0f; prevRAnkVel = 0f; prevAnkAccel = 0f
            derivCount = 0; sgCount = 0
            pushSg(s.ch[0], ankMidNorm, s.ch[2], s.ch[3])
        }

        lastTsNs = tsNs; hasLastTs = true
        prevHipNorm = s.ch[0]; prevAnkNorm = ankMidNorm; prevLAnkNorm = s.ch[2]; prevRAnkNorm = s.ch[3]

        var stFlags = 0
        if (hasBaseline) stFlags = stFlags or 1
        if (hasLastTs) stFlags = stFlags or 2
        if (hasPrevAnkMid) stFlags = stFlags or 4
        if (hasPrevHipMid) stFlags = stFlags or 8
        for (slot in 0 until 4) if (s.footInit[slot]) stFlags = stFlags or (1 shl (4 + slot))
        if (s.hipVxInit) stFlags = stFlags or (1 shl 8)
        if (s.hipVyInit) stFlags = stFlags or (1 shl 9)
        if (hasPrevLWristAng) stFlags = stFlags or (1 shl 10)
        if (hasPrevRWristAng) stFlags = stFlags or (1 shl 11)
        var validMaskOut = 0
        for (i in 0 until HALPE26_NUM_KEYPOINTS) if (s.hasLast[i]) validMaskOut = validMaskOut or (1 shl i)

        stateDirect.putInt(0, HALPE26_STATE_MAGIC)
        stateDirect.putInt(4, stFlags)
        stateDirect.putLong(8, lastTsNs)
        stateDirect.putInt(16, derivCount)
        stateDirect.putInt(20, sgCount)
        stateDirect.putInt(24, validMaskOut)
        stateDirect.putInt(28, 0)
        stateDirect.putFloat(32, smTorso)
        stateDirect.putFloat(36, smLeg)
        stateDirect.putFloat(40, smHipY)
        stateDirect.putFloat(44, smShY)
        stateDirect.putFloat(48, smAnkY)
        stateDirect.putFloat(52, prevAnkMidY)
        stateDirect.putFloat(56, prevHipMidX)
        stateDirect.putFloat(60, prevHipMidY)
        stateDirect.putFloat(64, emaHipVx2)
        stateDirect.putFloat(68, emaHipVy2)
        stateDirect.putFloat(72, prevHipNorm)
        stateDirect.putFloat(76, prevAnkNorm)
        stateDirect.putFloat(80, prevHipVel)
        stateDirect.putFloat(84, prevAnkVel)
        stateDirect.putFloat(88, prevLAnkNorm)
        stateDirect.putFloat(92, prevRAnkNorm)
        stateDirect.putFloat(96, prevLAnkVel)
        stateDirect.putFloat(100, prevRAnkVel)
        stateDirect.putFloat(104, prevAnkAccel)
        stateDirect.putFloat(108, lastDtSec)
        stateDirect.putFloat(112, prevLWristAng)
        stateDirect.putFloat(116, prevRWristAng)
        for (slot in 0 until 4) {
            val base = 120 + slot * 8
            stateDirect.putFloat(base, s.footXPrev[slot])
            stateDirect.putFloat(base + 4, s.footDxPrev[slot])
        }
        stateDirect.putFloat(152, s.hipVxPrev)
        stateDirect.putFloat(156, s.hipVxDxPrev)
        stateDirect.putFloat(160, s.hipVyPrev)
        stateDirect.putFloat(164, s.hipVyDxPrev)
        for (i in 0 until 5) {
            stateDirect.putFloat(168 + i * 4, s.sgHip[i])
            stateDirect.putFloat(188 + i * 4, s.sgAnk[i])
            stateDirect.putFloat(208 + i * 4, s.sgLAnk[i])
            stateDirect.putFloat(228 + i * 4, s.sgRAnk[i])
        }
        for (i in 0 until HALPE26_NUM_KEYPOINTS) {
            stateDirect.putFloat(248 + i * 4, s.lastX[i])
            stateDirect.putFloat(352 + i * 4, s.lastY[i])
            stateDirect.putInt(456 + i * 4, s.drops[i])
        }
        for (off in 560 until HALPE26_STATE_BYTES step 4) {
            stateDirect.putInt(off, 0)
        }

        for (i in 0 until JVF8_NUM_CHANNELS) outDirect.putFloat(i * 4, s.ch[i])
        outDirect.putFloat(HALPE26_OUT_TORSO_SCALE_OFFSET, scale)
        outDirect.putFloat(HALPE26_OUT_LEG_SCALE_OFFSET, legScale)
        outDirect.putFloat(HALPE26_OUT_MEAN_DISTAL_CONF_OFFSET, meanDistal)
        outDirect.putFloat(HALPE26_OUT_LAST_DT_SEC_OFFSET, lastDtSec)
        outDirect.putFloat(HALPE26_OUT_HIP_VEL_OFFSET, hipVelOut)
        outDirect.putFloat(HALPE26_OUT_HIP_ACCEL_OFFSET, hipAccelOut)
        outDirect.putFloat(HALPE26_OUT_ANKLE_VEL_OFFSET, ankVelOut)
        outDirect.putFloat(HALPE26_OUT_ANKLE_ACCEL_OFFSET, ankAccelOut)
        outDirect.putFloat(HALPE26_OUT_ANKLE_JERK_OFFSET, ankJerkOut)
        outDirect.putFloat(HALPE26_OUT_LANDING_ASYM_OFFSET, asym)
        var outFlags = 0
        if (yawRatio >= 0.34f) outFlags = outFlags or HALPE26_OUT_FLAG_IS_FRONT_FACING
        if (tripFlag) outFlags = outFlags or HALPE26_OUT_FLAG_IS_TRIP_JERK
        if (walkFlag) outFlags = outFlags or HALPE26_OUT_FLAG_IS_WALKING_STEP
        outDirect.putInt(HALPE26_OUT_FLAGS_OFFSET, outFlags)
        for (off in 140 until HALPE26_OUT_BYTES step 4) {
            outDirect.putInt(off, 0)
        }
        return true
    }

    @JvmStatic
    private external fun nativeExtractJvf8StepDirect(
        stateBuf: ByteBuffer,
        inFrameBuf: ByteBuffer,
        outFrameBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeClassifyMultiplicity(
        flightMs: Long,
        jumpAmplitude: Float,
        rollingJumpAmp: Float,
        multiPassEvidence: Int,
        neuralReady: Boolean,
        neuralRopeIdx: Int,
        neuralRopeLogit: Float
    ): Int

    @JvmStatic
    private external fun nativeEvaluateEb2dGeometryDirect(
        inBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeResolveStudioOnnxMoveDirect(
        inBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeResolveTrickFactorizedDirect(
        inBuf: ByteBuffer,
        outBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeSessionConsensusSplitDirect(
        tsMsBuf: ByteBuffer,
        feat8Buf: ByteBuffer,
        frameCount: Int,
        paramsBuf: ByteBuffer,
        outRangesBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeSessionConsensusEvalPeakDirect(
        feat8Buf: ByteBuffer,
        windowLen: Int,
        paramsBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeModeDecoderOnlineStepDirect(
        stateBuf: ByteBuffer,
        inBuf: ByteBuffer,
        outBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeSelectPeakIndicesDirect(
        scoresBuf: ByteBuffer,
        tsMsBuf: ByteBuffer,
        count: Int,
        threshold: Float,
        maxGapMs: Long,
        minRefractoryMs: Long,
        outIdxBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativePoseRoiUpdateDirect(
        stateBuf: ByteBuffer,
        keypointsBuf: ByteBuffer,
        hasKeypoints: Boolean,
        frameW: Int,
        frameH: Int,
        outRoiBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativePoseRoiCropNormalizeArgbDirect(
        argbBuf: ByteBuffer,
        frameW: Int,
        frameH: Int,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        bgrOrder: Boolean,
        outNchwBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativePoseRoiCropNormalizeNv21Direct(
        nv21Buf: ByteBuffer,
        rawW: Int,
        rawH: Int,
        rotationDegrees: Int,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        bgrOrder: Boolean,
        outNchwBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativePoseRoiCropNormalizeYuvDirect(
        yBuf: ByteBuffer,
        uBuf: ByteBuffer,
        vBuf: ByteBuffer,
        yRowStride: Int,
        yPixelStride: Int,
        uRowStride: Int,
        uPixelStride: Int,
        vRowStride: Int,
        vPixelStride: Int,
        rawW: Int,
        rawH: Int,
        rotationDegrees: Int,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        bgrOrder: Boolean,
        outNchwBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeDecodeSimCcHalpe26UnprojectDirect(
        simccXBuf: ByteBuffer,
        simccYBuf: ByteBuffer,
        numBinsX: Int,
        numBinsY: Int,
        splitRatio: Float,
        windowRadius: Int,
        temperature: Float,
        roiX: Float,
        roiY: Float,
        roiW: Float,
        roiH: Float,
        outXycBuf: ByteBuffer
    ): Int

    @JvmStatic
    private external fun nativeExtractHalpe26StepDirect(
        stateBuf: ByteBuffer,
        inFrameBuf: ByteBuffer,
        outFrameBuf: ByteBuffer
    ): Int
}
