package com.jumpropeai.ai.temporal

import com.jumpropeai.ai.signal.FeatureFrame
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

/**
 * AI Engine v22 — Live Tier Pure-Kotlin `JVX10` Strict Causal Streaming Core (`< 200 us/frame`, Zero-GC).
 *
 * Mirrors `LiveCausalJvx10` and `export_jvx10()` in `training/vm_pipeline/train_v20.py`.
 * Supports two linear-recurrence variants via the header `variant` field:
 * - `VARIANT_RG_LRU (1)`: Causal DWConv1d(k=4) + RG-LRU (Griffin/Hawk, De et al. 2024)
 * - `VARIANT_MIN_GRU (2)`: Causal DWConv1d(k=4) + minGRU (Feng et al. 2024)
 *
 * Binary Header Layout (Little-Endian, 24 bytes):
 * - `magic`: byte[4] = "JV10"
 * - `schemaVersion`: uint16 (= 1)
 * - `variant`: uint16 (1 = RG-LRU, 2 = minGRU)
 * - `inChannels`: uint16 (= 24)
 * - `outHeads`: uint16 (= 19)
 * - `numLayers`: uint16 (default 3, range 1..8)
 * - `hiddenDim`: uint16 (default 48, range 8..256)
 * - `featureChannelSha256Prefix`: byte[8]
 */
class LiveCausalJvx10Core(
    private val weights: Jvx10Weights?,
    override val loadStatus: ModelLoadStatus
) : TemporalCore {

    class Jvx10Weights(
        val variant: Int,
        val inChannels: Int,
        val outHeads: Int,
        val numLayers: Int,
        val hiddenDim: Int,
        val normMean: FloatArray,
        val normStd: FloatArray,
        val stemW: FloatArray,
        val stemB: FloatArray,
        val rmsGamma: Array<FloatArray>,
        val convW: Array<FloatArray>,
        val convB: Array<FloatArray>,
        val wrW: Array<FloatArray>,
        val wrB: Array<FloatArray>,
        val wiW: Array<FloatArray>,
        val wiB: Array<FloatArray>,
        val negLogA: Array<FloatArray>,
        val outW: Array<FloatArray>,
        val outB: Array<FloatArray>,
        val finalRmsGamma: FloatArray,
        val headW: FloatArray,
        val headB: FloatArray
    )

    companion object {
        const val EXPECTED_SCHEMA_VERSION = 1
        const val VARIANT_RG_LRU = 1
        const val VARIANT_MIN_GRU = 2
        private const val HEADER_BYTES = 24
        private const val MAX_LAYERS = 8
        private const val MAX_HIDDEN_DIM = 256
        private const val RG_LRU_C_SCALE = 8.0f
        private const val SUBNORMAL_FLUSH = 1e-12f

        fun fromStream(
            stream: InputStream?,
            modelId: String = "live_causal_v22.jvxmodel",
            failLoudOnError: Boolean = true
        ): LiveCausalJvx10Core {
            val t0 = System.nanoTime()
            if (stream == null) {
                return handleLoadError(modelId, t0, "Asset stream is null", failLoudOnError)
            }
            return try {
                val bytes = stream.use { it.readBytes() }
                fromBytes(bytes, modelId, failLoudOnError, t0)
            } catch (e: Exception) {
                if (failLoudOnError) throw e
                handleLoadError(modelId, t0, e.message ?: e.javaClass.simpleName, false)
            }
        }

        fun fromBytes(
            bytes: ByteArray,
            modelId: String = "live_causal_v22.jvxmodel",
            failLoudOnError: Boolean = true,
            startNs: Long = System.nanoTime()
        ): LiveCausalJvx10Core {
            try {
                if (bytes.size < HEADER_BYTES) error("JVX10 payload too small: ${bytes.size} bytes")
                val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                val magic = ByteArray(4).also { bb.get(it) }
                if (String(magic, Charsets.US_ASCII) != "JV10") {
                    error("Invalid JVX10 magic: ${String(magic, Charsets.US_ASCII)}")
                }
                val schemaVersion = bb.short.toInt() and 0xFFFF
                val variant = bb.short.toInt() and 0xFFFF
                val inChannels = bb.short.toInt() and 0xFFFF
                val outHeads = bb.short.toInt() and 0xFFFF
                val numLayers = bb.short.toInt() and 0xFFFF
                val hiddenDim = bb.short.toInt() and 0xFFFF
                val hashPrefix = ByteArray(8).also { bb.get(it) }
                val hashHex = hashPrefix.joinToString("") { "%02x".format(it) }

                if (schemaVersion != EXPECTED_SCHEMA_VERSION) {
                    error("Unsupported JVX10 schemaVersion=$schemaVersion (expected $EXPECTED_SCHEMA_VERSION)")
                }
                if (variant != VARIANT_RG_LRU && variant != VARIANT_MIN_GRU) {
                    error("Unsupported JVX10 variant=$variant (expected $VARIANT_RG_LRU or $VARIANT_MIN_GRU)")
                }
                if (inChannels != FeatureFrame.NUM_CHANNELS) {
                    error("JVX10 inChannels=$inChannels != FeatureFrame.NUM_CHANNELS=${FeatureFrame.NUM_CHANNELS}")
                }
                if (outHeads != TemporalOutput.NUM_OUTPUTS) {
                    error("JVX10 outHeads=$outHeads != TemporalOutput.NUM_OUTPUTS=${TemporalOutput.NUM_OUTPUTS}")
                }
                if (numLayers !in 1..MAX_LAYERS) {
                    error("Unsupported JVX10 numLayers=$numLayers (expected 1..$MAX_LAYERS)")
                }
                if (hiddenDim !in 8..MAX_HIDDEN_DIM) {
                    error("Unsupported JVX10 hiddenDim=$hiddenDim (expected 8..$MAX_HIDDEN_DIM)")
                }
                if (!hashPrefix.contentEquals(FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX)) {
                    val expHex = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }
                    error("JVX10 featureChannelSha256 mismatch: file=$hashHex expected=$expHex")
                }

                val hL = hiddenDim.toLong()
                val perLayerFloats = hL + (hL * 4L + hL) + 3L * (hL * hL + hL) + hL
                val expectedFloats = 2L * inChannels +
                    (hL * inChannels + hL) +
                    numLayers.toLong() * perLayerFloats +
                    hL +
                    (outHeads.toLong() * hL + outHeads.toLong())
                val expectedBytes = expectedFloats * 4L
                if (bb.remaining().toLong() < expectedBytes) {
                    error("JVX10 payload truncated: remaining=${bb.remaining()} < expected=$expectedBytes bytes")
                }

                fun readFloats(n: Int, label: String): FloatArray {
                    val arr = FloatArray(n)
                    for (i in 0 until n) {
                        val v = bb.float
                        if (!v.isFinite()) {
                            error("Non-finite JVX10 parameter in $label[$i]")
                        }
                        arr[i] = v
                    }
                    return arr
                }

                val normMean = readFloats(inChannels, "normMean")
                val normStd = readFloats(inChannels, "normStd")
                for (c in 0 until inChannels) {
                    if (normStd[c] <= 0f) {
                        error("Invalid non-positive JVX10 normStd[$c]=${normStd[c]}")
                    }
                }
                val stemW = readFloats(hiddenDim * inChannels, "stemW")
                val stemB = readFloats(hiddenDim, "stemB")

                val rmsGamma = Array(numLayers) { FloatArray(0) }
                val convW = Array(numLayers) { FloatArray(0) }
                val convB = Array(numLayers) { FloatArray(0) }
                val wrW = Array(numLayers) { FloatArray(0) }
                val wrB = Array(numLayers) { FloatArray(0) }
                val wiW = Array(numLayers) { FloatArray(0) }
                val wiB = Array(numLayers) { FloatArray(0) }
                val negLogA = Array(numLayers) { FloatArray(0) }
                val outW = Array(numLayers) { FloatArray(0) }
                val outB = Array(numLayers) { FloatArray(0) }

                for (l in 0 until numLayers) {
                    rmsGamma[l] = readFloats(hiddenDim, "rmsGamma[$l]")
                    convW[l] = readFloats(hiddenDim * 4, "convW[$l]")
                    convB[l] = readFloats(hiddenDim, "convB[$l]")
                    wrW[l] = readFloats(hiddenDim * hiddenDim, "wrW[$l]")
                    wrB[l] = readFloats(hiddenDim, "wrB[$l]")
                    wiW[l] = readFloats(hiddenDim * hiddenDim, "wiW[$l]")
                    wiB[l] = readFloats(hiddenDim, "wiB[$l]")
                    val rawA = readFloats(hiddenDim, "aParam[$l]")
                    // Precompute softplus(-a_param) once at load time for fast Zero-GC recurrence
                    val nla = FloatArray(hiddenDim)
                    for (d in 0 until hiddenDim) {
                        val negA = -rawA[d].toDouble()
                        val sp = if (negA > 20.0) negA else ln(1.0 + exp(negA))
                        nla[d] = sp.toFloat()
                    }
                    negLogA[l] = nla
                    outW[l] = readFloats(hiddenDim * hiddenDim, "outW[$l]")
                    outB[l] = readFloats(hiddenDim, "outB[$l]")
                }

                val finalRmsGamma = readFloats(hiddenDim, "finalRmsGamma")
                val headW = readFloats(outHeads * hiddenDim, "headW")
                val headB = readFloats(outHeads, "headB")

                val w = Jvx10Weights(
                    variant, inChannels, outHeads, numLayers, hiddenDim,
                    normMean, normStd, stemW, stemB,
                    rmsGamma, convW, convB, wrW, wrB, wiW, wiB, negLogA, outW, outB,
                    finalRmsGamma, headW, headB
                )
                val loadMs = (System.nanoTime() - startNs) / 1_000_000L
                return LiveCausalJvx10Core(
                    weights = w,
                    loadStatus = ModelLoadStatus(modelId, true, hashHex, loadMs, null)
                )
            } catch (e: Exception) {
                if (failLoudOnError) throw IllegalArgumentException("JVX10 load failed ($modelId): ${e.message}", e)
                return handleLoadError(modelId, startNs, e.message ?: "unknown", false)
            }
        }

        private fun handleLoadError(
            modelId: String,
            startNs: Long,
            reason: String,
            failLoud: Boolean
        ): LiveCausalJvx10Core {
            if (failLoud) throw IllegalArgumentException("JVX10 load failed ($modelId): $reason")
            val loadMs = (System.nanoTime() - startNs) / 1_000_000L
            return LiveCausalJvx10Core(
                weights = null,
                loadStatus = ModelLoadStatus(modelId, false, "none", loadMs, reason)
            )
        }
    }

    // Static Zero-GC ring buffers (4 slots per layer for causal Conv1d k=4) and recurrent state
    private val convRings: Array<FloatArray>
    private val recStates: Array<FloatArray>
    private val normBuf = FloatArray(FeatureFrame.NUM_CHANNELS)
    private val curBuf: FloatArray
    private val normTmpBuf: FloatArray
    private val convOutBuf: FloatArray
    private val outBuf = FloatArray(TemporalOutput.NUM_OUTPUTS)
    private val armOutBufs = Array(2) { FloatArray(4) }
    private val legOutBufs = Array(2) { FloatArray(7) }
    private val ropeOutBufs = Array(2) { FloatArray(3) }
    private var outSlot = 0
    private var stepIdx = 0

    init {
        val h = weights?.hiddenDim ?: 1
        val lCount = max(weights?.numLayers ?: 1, 1)
        convRings = Array(lCount) { FloatArray(4 * h) }
        recStates = Array(lCount) { FloatArray(h) }
        curBuf = FloatArray(h)
        normTmpBuf = FloatArray(h)
        convOutBuf = FloatArray(h)
    }

    @Synchronized
    override fun reset() {
        stepIdx = 0
        for (r in convRings) r.fill(0f)
        for (s in recStates) s.fill(0f)
    }

    private fun sigmoidFast(x: Float): Float {
        if (!x.isFinite()) {
            return when {
                x.isNaN() -> 0.5f
                x < 0f -> 0f
                else -> 1f
            }
        }
        val xc = x.coerceIn(-30f, 30f)
        return (1.0 / (1.0 + exp(-xc.toDouble()))).toFloat()
    }

    private fun siluFast(x: Float): Float {
        if (!x.isFinite()) {
            return if (x == Float.POSITIVE_INFINITY) 1e6f else 0f
        }
        val out = x * sigmoidFast(x)
        return if (out.isFinite()) out.coerceIn(-1e6f, 1e6f) else 0f
    }

    private fun rmsNormInto(src: FloatArray, gamma: FloatArray, dst: FloatArray, h: Int) {
        var sumSq = 0.0
        for (d in 0 until h) {
            val v = src[d]
            if (v.isFinite()) {
                val vd = v.toDouble()
                sumSq += vd * vd
            }
        }
        val invRms = (1.0 / sqrt(sumSq / h.toDouble() + 1e-5)).toFloat()
        val safeInvRms = if (invRms.isFinite()) invRms else 0f
        for (d in 0 until h) {
            val v = src[d]
            val outVal = if (v.isFinite()) v * safeInvRms * gamma[d] else 0f
            dst[d] = if (outVal.isFinite()) outVal else 0f
        }
    }

    /** Zero-GC forward kernel writing raw logits into [outBuf]; returns true if degraded fallback ran. */
    private fun computeForwardIntoOutBuf(feature: FeatureFrame): Boolean {
        val w = weights
        if (w == null) {
            fillDeterministicFallbackOutBuf(feature)
            return true
        }
        val h = w.hiddenDim
        val cIn = w.inChannels

        // 1. NaN/Inf-safe standardization of 24-channel input
        val x = feature.channels
        for (c in 0 until cIn) {
            val raw = if (c < x.size) x[c] else 0f
            normBuf[c] = when {
                raw.isNaN() -> 0f
                raw == Float.POSITIVE_INFINITY -> 8f
                raw == Float.NEGATIVE_INFINITY -> -8f
                else -> {
                    val std = max(w.normStd[c], 1e-4f)
                    ((raw - w.normMean[c]) / std).coerceIn(-8f, 8f)
                }
            }
        }

        // 2. Stem linear projection + SiLU
        for (o in 0 until h) {
            var acc = w.stemB[o]
            val rowOff = o * cIn
            for (c in 0 until cIn) acc += w.stemW[rowOff + c] * normBuf[c]
            curBuf[o] = siluFast(acc)
        }

        // 3. Causal Conv1d(k=4) + RG-LRU / minGRU residual layers
        val pos0 = stepIdx and 3
        val pos1 = (stepIdx - 1) and 3
        val pos2 = (stepIdx - 2) and 3
        val pos3 = (stepIdx - 3) and 3
        val off0 = pos0 * h
        val off1 = pos1 * h
        val off2 = pos2 * h
        val off3 = pos3 * h

        for (l in 0 until w.numLayers) {
            rmsNormInto(curBuf, w.rmsGamma[l], normTmpBuf, h)
            val ring = convRings[l]
            System.arraycopy(normTmpBuf, 0, ring, off0, h)

            val cw = w.convW[l]
            val cb = w.convB[l]
            for (d in 0 until h) {
                val wOff = d * 4
                val v = cb[d] +
                    cw[wOff] * ring[off3 + d] +
                    cw[wOff + 1] * ring[off2 + d] +
                    cw[wOff + 2] * ring[off1 + d] +
                    cw[wOff + 3] * ring[off0 + d]
                convOutBuf[d] = siluFast(v)
            }

            val st = recStates[l]
            val wrW = w.wrW[l]
            val wrB = w.wrB[l]
            val wiW = w.wiW[l]
            val wiB = w.wiB[l]

            if (w.variant == VARIANT_RG_LRU) {
                val nla = w.negLogA[l]
                for (o in 0 until h) {
                    val rowOff = o * h
                    var rAcc = wrB[o]
                    var iAcc = wiB[o]
                    for (c in 0 until h) {
                        val cv = convOutBuf[c]
                        rAcc += wrW[rowOff + c] * cv
                        iAcc += wiW[rowOff + c] * cv
                    }
                    val rGate = sigmoidFast(rAcc)
                    val iGate = sigmoidFast(iAcc)
                    val a = exp((-RG_LRU_C_SCALE * nla[o] * rGate).toDouble()).toFloat()
                    val bScale = sqrt(max(1f - a * a, 1e-6f))
                    var nextS = a * st[o] + bScale * (iGate * convOutBuf[o])
                    if (!nextS.isFinite() || abs(nextS) < SUBNORMAL_FLUSH) nextS = 0f
                    st[o] = nextS
                }
            } else {
                for (o in 0 until h) {
                    val rowOff = o * h
                    var zAcc = wrB[o]
                    var hAcc = wiB[o]
                    for (c in 0 until h) {
                        val cv = convOutBuf[c]
                        zAcc += wrW[rowOff + c] * cv
                        hAcc += wiW[rowOff + c] * cv
                    }
                    val zGate = sigmoidFast(zAcc)
                    var nextS = (1f - zGate) * st[o] + zGate * hAcc
                    if (!nextS.isFinite() || abs(nextS) < SUBNORMAL_FLUSH) nextS = 0f
                    st[o] = nextS
                }
            }

            val ow = w.outW[l]
            val ob = w.outB[l]
            for (o in 0 until h) {
                var acc = ob[o]
                val rowOff = o * h
                for (c in 0 until h) acc += ow[rowOff + c] * st[c]
                val updated = curBuf[o] + acc
                curBuf[o] = if (updated.isFinite()) updated else 0f
            }
        }
        stepIdx++

        // 4. Final RMSNorm + Linear multi-task head
        rmsNormInto(curBuf, w.finalRmsGamma, normTmpBuf, h)
        for (o in 0 until w.outHeads) {
            var acc = w.headB[o]
            val rowOff = o * h
            for (c in 0 until h) acc += w.headW[rowOff + c] * normTmpBuf[c]
            outBuf[o] = acc
        }
        return false
    }

    @Synchronized
    override fun step(feature: FeatureFrame): TemporalOutput {
        val isDegraded = computeForwardIntoOutBuf(feature)
        val slot = outSlot
        outSlot = (outSlot + 1) and 1
        return TemporalOutput.fromRawOutputsInto(
            feature.timestampMs, outBuf, armOutBufs[slot], legOutBufs[slot], ropeOutBufs[slot], isDegraded = isDegraded
        )
    }

    @Synchronized
    override fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> {
        reset()
        val out = ArrayList<TemporalOutput>(features.size)
        for (i in 0 until features.size) {
            val f = features[i]
            val isDegraded = computeForwardIntoOutBuf(f)
            out.add(TemporalOutput.fromRawOutputs(f.timestampMs, outBuf, isDegraded = isDegraded))
        }
        return out
    }

    override fun close() {
        // Pure Kotlin -- zero native resources to release
    }

    private fun finiteOrZero(v: Float): Float = if (v.isFinite()) v else 0f

    private fun fillDeterministicFallbackOutBuf(f: FeatureFrame) {
        val ch = f.channels
        val hipLift = if (ch.isNotEmpty()) finiteOrZero(ch[0]) else 0f
        val ankL = if (ch.size > 2) finiteOrZero(ch[2]) else 0f
        val ankR = if (ch.size > 3) finiteOrZero(ch[3]) else 0f
        val audioZ = if (ch.size > 17) finiteOrZero(ch[17]) else 0f
        val optE = if (ch.size > 18) finiteOrZero(ch[18]) else 0f
        outBuf.fill(0f)
        outBuf[0] = hipLift * 4.5f + audioZ * 0.8f - 1.4f
        outBuf[1] = ankL * 3.5f + optE * 0.6f - 1.2f
        outBuf[2] = ankR * 3.5f + optE * 0.6f - 1.2f
        outBuf[3] = (abs(hipLift) + optE * 0.3f + audioZ * 0.3f) * 2.0f - 0.8f
        outBuf[4] = -4f
    }
}
