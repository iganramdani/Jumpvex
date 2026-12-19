package com.jumpropeai.ai.temporal

import com.jumpropeai.ai.signal.FeatureFrame
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max

/**
 * AI Engine v20/v21 — Live Tier Pure-Kotlin `JVX9` Causal Multi-Scale Depthwise TCN (`< 120 us/frame`, Zero-JNI).
 *
 * Mirrors `LiveCausalJvx9` and `export_jvx9()` in `training/vm_pipeline/train_v20.py`.
 *
 * Binary Header Layout (Little-Endian):
 * - `magic`: byte[4] = "JVX9"
 * - `schemaVersion`: uint16 (= 1)
 * - `inChannels`: uint16 (= 24)
 * - `outHeads`: uint16 (= 19)
 * - `numBlocks`: uint16 (default 5)
 * - `hiddenDim`: uint16 (default 32)
 * - `featureChannelSha256Prefix`: byte[8]
 * - `normMean`: float32[inChannels]
 * - `normStd`: float32[inChannels]
 * - `stemW`: float32[hiddenDim * inChannels], `stemB`: float32[hiddenDim]
 * - For each block b in 0..numBlocks-1 (dilation = 1 shl b):
 *   - `dws3W[b]`: float32[hiddenDim * 3], `dws3B[b]`: float32[hiddenDim] (causal depthwise conv k=3)
 * - For each block b in 0..numBlocks-1 (dilation = 1 shl b):
 *   - `dws5W[b]`: float32[hiddenDim * 5], `dws5B[b]`: float32[hiddenDim] (causal depthwise conv k=5)
 * - For each block b in 0..numBlocks-1:
 *   - `pwsW[b]`: float32[hiddenDim * hiddenDim], `pwsB[b]`: float32[hiddenDim] (pointwise conv 1x1)
 * - `headW`: float32[outHeads * hiddenDim], `headB`: float32[outHeads]
 *
 * Fail-Loud vs. Production Fault Handling:
 * - When `failLoudOnError == true` (`BuildConfig.DEBUG` or JVM unit tests), throws `IllegalArgumentException`
 *   on header/schema/truncation mismatch.
 * - When `failLoudOnError == false` (release builds), records `ModelLoadStatus(loaded=false)` and falls back
 *   to deterministic kinematic + audio probabilities (`isDegradedFallback = true`) so workouts stay usable.
 */
class LiveCausalJvx9Core(
    private val weights: Jvx9Weights?,
    override val loadStatus: ModelLoadStatus
) : TemporalCore {

    class Jvx9Weights(
        val inChannels: Int,
        val outHeads: Int,
        val numBlocks: Int,
        val hiddenDim: Int,
        val normMean: FloatArray,
        val normStd: FloatArray,
        val stemW: FloatArray,
        val stemB: FloatArray,
        val dws3W: Array<FloatArray>,
        val dws3B: Array<FloatArray>,
        val dws5W: Array<FloatArray>,
        val dws5B: Array<FloatArray>,
        val pwsW: Array<FloatArray>,
        val pwsB: Array<FloatArray>,
        val headW: FloatArray,
        val headB: FloatArray
    )

    companion object {
        const val EXPECTED_SCHEMA_VERSION = 1
        private const val HEADER_BYTES = 22
        private const val MAX_BLOCKS = 10
        private const val MAX_HIDDEN_DIM = 512

        fun fromStream(
            stream: InputStream?,
            modelId: String = "live_causal_v20.jvxmodel",
            failLoudOnError: Boolean = true
        ): LiveCausalJvx9Core {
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
            modelId: String = "live_causal_v20.jvxmodel",
            failLoudOnError: Boolean = true,
            startNs: Long = System.nanoTime()
        ): LiveCausalJvx9Core {
            try {
                if (bytes.size < HEADER_BYTES) error("JVX9 payload too small: ${bytes.size} bytes")
                val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                val magic = ByteArray(4).also { bb.get(it) }
                if (String(magic, Charsets.US_ASCII) != "JVX9") {
                    error("Invalid JVX9 magic: ${String(magic, Charsets.US_ASCII)}")
                }
                val schemaVersion = bb.short.toInt() and 0xFFFF
                val inChannels = bb.short.toInt() and 0xFFFF
                val outHeads = bb.short.toInt() and 0xFFFF
                val numBlocks = bb.short.toInt() and 0xFFFF
                val hiddenDim = bb.short.toInt() and 0xFFFF
                val hashPrefix = ByteArray(8).also { bb.get(it) }
                val hashHex = hashPrefix.joinToString("") { "%02x".format(it) }

                if (schemaVersion != EXPECTED_SCHEMA_VERSION) {
                    error("Unsupported JVX9 schemaVersion=$schemaVersion (expected $EXPECTED_SCHEMA_VERSION)")
                }
                if (inChannels != FeatureFrame.NUM_CHANNELS) {
                    error("JVX9 inChannels=$inChannels != FeatureFrame.NUM_CHANNELS=${FeatureFrame.NUM_CHANNELS}")
                }
                if (outHeads != TemporalOutput.NUM_OUTPUTS) {
                    error("JVX9 outHeads=$outHeads != TemporalOutput.NUM_OUTPUTS=${TemporalOutput.NUM_OUTPUTS}")
                }
                if (numBlocks !in 1..MAX_BLOCKS) {
                    error("Unsupported JVX9 numBlocks=$numBlocks (expected 1..$MAX_BLOCKS)")
                }
                if (hiddenDim !in 1..MAX_HIDDEN_DIM) {
                    error("Unsupported JVX9 hiddenDim=$hiddenDim (expected 1..$MAX_HIDDEN_DIM)")
                }
                if (!hashPrefix.contentEquals(FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX)) {
                    val expHex = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }
                    error("JVX9 featureChannelSha256 mismatch: file=$hashHex expected=$expHex")
                }

                val expectedFloats = 2L * inChannels +
                    hiddenDim.toLong() * inChannels + hiddenDim.toLong() +
                    numBlocks.toLong() * (
                        hiddenDim.toLong() * 3L + hiddenDim.toLong() +
                            hiddenDim.toLong() * 5L + hiddenDim.toLong() +
                            hiddenDim.toLong() * hiddenDim.toLong() + hiddenDim.toLong()
                        ) +
                    outHeads.toLong() * hiddenDim.toLong() + outHeads.toLong()
                val expectedBytes = expectedFloats * 4L
                if (bb.remaining().toLong() < expectedBytes) {
                    error("JVX9 payload truncated: remaining=${bb.remaining()} < expected=$expectedBytes bytes")
                }

                fun readFloats(n: Int, label: String): FloatArray {
                    val arr = FloatArray(n)
                    for (i in 0 until n) {
                        val v = bb.float
                        if (!v.isFinite()) {
                            error("Non-finite JVX9 parameter in $label[$i]")
                        }
                        arr[i] = v
                    }
                    return arr
                }

                val normMean = readFloats(inChannels, "normMean")
                val normStd = readFloats(inChannels, "normStd")
                for (c in 0 until inChannels) {
                    if (normStd[c] <= 0f) {
                        error("Invalid non-positive JVX9 normStd[$c]=${normStd[c]}")
                    }
                }
                val stemW = readFloats(hiddenDim * inChannels, "stemW")
                val stemB = readFloats(hiddenDim, "stemB")

                val dws3W = Array(numBlocks) { FloatArray(0) }
                val dws3B = Array(numBlocks) { FloatArray(0) }
                for (b in 0 until numBlocks) {
                    dws3W[b] = readFloats(hiddenDim * 3, "dws3W[$b]")
                    dws3B[b] = readFloats(hiddenDim, "dws3B[$b]")
                }

                val dws5W = Array(numBlocks) { FloatArray(0) }
                val dws5B = Array(numBlocks) { FloatArray(0) }
                for (b in 0 until numBlocks) {
                    dws5W[b] = readFloats(hiddenDim * 5, "dws5W[$b]")
                    dws5B[b] = readFloats(hiddenDim, "dws5B[$b]")
                }

                val pwsW = Array(numBlocks) { FloatArray(0) }
                val pwsB = Array(numBlocks) { FloatArray(0) }
                for (b in 0 until numBlocks) {
                    pwsW[b] = readFloats(hiddenDim * hiddenDim, "pwsW[$b]")
                    pwsB[b] = readFloats(hiddenDim, "pwsB[$b]")
                }

                val headW = readFloats(outHeads * hiddenDim, "headW")
                val headB = readFloats(outHeads, "headB")

                val w = Jvx9Weights(
                    inChannels, outHeads, numBlocks, hiddenDim,
                    normMean, normStd, stemW, stemB,
                    dws3W, dws3B, dws5W, dws5B, pwsW, pwsB,
                    headW, headB
                )
                val loadMs = (System.nanoTime() - startNs) / 1_000_000L
                return LiveCausalJvx9Core(
                    weights = w,
                    loadStatus = ModelLoadStatus(modelId, true, hashHex, loadMs, null)
                )
            } catch (e: Exception) {
                if (failLoudOnError) throw IllegalArgumentException("JVX9 load failed ($modelId): ${e.message}", e)
                return handleLoadError(modelId, startNs, e.message ?: "unknown", false)
            }
        }

        private fun handleLoadError(
            modelId: String,
            startNs: Long,
            reason: String,
            failLoud: Boolean
        ): LiveCausalJvx9Core {
            if (failLoud) throw IllegalArgumentException("JVX9 load failed ($modelId): $reason")
            val loadMs = (System.nanoTime() - startNs) / 1_000_000L
            return LiveCausalJvx9Core(
                weights = null,
                loadStatus = ModelLoadStatus(modelId, false, "none", loadMs, reason)
            )
        }
    }

    private val ringLen: Int
    private val ringMask: Int
    private val rings: Array<FloatArray>
    private val normBuf = FloatArray(FeatureFrame.NUM_CHANNELS)
    private val curBuf: FloatArray
    private val tmpBuf: FloatArray
    private val outBuf = FloatArray(TemporalOutput.NUM_OUTPUTS)
    private val armOutBuf = FloatArray(4)
    private val legOutBuf = FloatArray(7)
    private val ropeOutBuf = FloatArray(3)
    private var stepIdx = 0

    init {
        val h = weights?.hiddenDim ?: 1
        val b = weights?.numBlocks ?: 0
        // Kernel-5 causal padding needs up to 4 * dilation past steps per block
        val maxPast = if (b > 0) (1 shl (b - 1)) * 4 else 4
        var rl = 8
        while (rl <= maxPast) rl = rl shl 1
        ringLen = rl
        ringMask = rl - 1
        rings = Array(max(b, 1)) { FloatArray(ringLen * h) }
        curBuf = FloatArray(h)
        tmpBuf = FloatArray(h)
    }

    @Synchronized
    override fun reset() {
        stepIdx = 0
        for (r in rings) r.fill(0f)
    }

    private fun safeRelu(x: Float): Float = if (x.isFinite() && x > 0f) x.coerceAtMost(1e6f) else 0f

    /** Zero-GC forward kernel writing raw logits into [outBuf]; returns true if degraded fallback ran. */
    private fun computeForwardIntoOutBuf(feature: FeatureFrame): Boolean {
        val w = weights
        if (w == null) {
            fillDeterministicFallbackOutBuf(feature)
            return true
        }
        val h = w.hiddenDim
        val cIn = w.inChannels

        // 1. NaN/Inf-safe standardization of 24-channel input (matches train_v20.py)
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

        // 2. Stem 1x1 projection + ReLU
        for (o in 0 until h) {
            var acc = w.stemB[o]
            val rowOff = o * cIn
            for (c in 0 until cIn) acc += w.stemW[rowOff + c] * normBuf[c]
            curBuf[o] = safeRelu(acc)
        }

        // 3. Causal Multi-Scale Depthwise (k=3 + k=5) Residual TCN Blocks
        val pos0 = stepIdx and ringMask
        for (b in 0 until w.numBlocks) {
            val ring = rings[b]
            val dil = 1 shl b
            val pos1 = (stepIdx - dil) and ringMask
            val pos2 = (stepIdx - 2 * dil) and ringMask
            val pos3 = (stepIdx - 3 * dil) and ringMask
            val pos4 = (stepIdx - 4 * dil) and ringMask

            val off0 = pos0 * h
            val off1 = pos1 * h
            val off2 = pos2 * h
            val off3 = pos3 * h
            val off4 = pos4 * h
            System.arraycopy(curBuf, 0, ring, off0, h)

            val dw3 = w.dws3W[b]
            val db3 = w.dws3B[b]
            val dw5 = w.dws5W[b]
            val db5 = w.dws5B[b]
            for (c in 0 until h) {
                val r0 = ring[off0 + c]
                val r1 = ring[off1 + c]
                val r2 = ring[off2 + c]
                val r3 = ring[off3 + c]
                val r4 = ring[off4 + c]

                val w3Off = c * 3
                val v3Raw = db3[c] +
                    dw3[w3Off] * r2 +
                    dw3[w3Off + 1] * r1 +
                    dw3[w3Off + 2] * r0
                val v3 = safeRelu(v3Raw)

                val w5Off = c * 5
                val v5Raw = db5[c] +
                    dw5[w5Off] * r4 +
                    dw5[w5Off + 1] * r3 +
                    dw5[w5Off + 2] * r2 +
                    dw5[w5Off + 3] * r1 +
                    dw5[w5Off + 4] * r0
                val v5 = safeRelu(v5Raw)

                tmpBuf[c] = (v3 + v5) * 0.5f
            }

            val pw = w.pwsW[b]
            val pb = w.pwsB[b]
            for (o in 0 until h) {
                var acc = pb[o]
                val rowOff = o * h
                for (c in 0 until h) acc += pw[rowOff + c] * tmpBuf[c]
                val res = curBuf[o] + acc
                curBuf[o] = safeRelu(res)
            }
        }
        stepIdx++

        // 4. Linear multi-task head
        for (o in 0 until w.outHeads) {
            var acc = w.headB[o]
            val rowOff = o * h
            for (c in 0 until h) acc += w.headW[rowOff + c] * curBuf[c]
            outBuf[o] = acc
        }
        return false
    }

    @Synchronized
    override fun step(feature: FeatureFrame): TemporalOutput {
        val isDegraded = computeForwardIntoOutBuf(feature)
        return TemporalOutput.fromRawOutputsInto(
            feature.timestampMs, outBuf, armOutBuf, legOutBuf, ropeOutBuf, isDegraded = isDegraded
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
