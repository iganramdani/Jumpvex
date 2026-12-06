package com.jumpropeai.nativebridge

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs

object JumpvexNativeBridge {
    private val isNativeLoaded = AtomicBoolean(false)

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
}
