package com.jumpropeai.ai.temporal

import com.jumpropeai.ai.signal.FeatureFrame
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/**
 * AI Engine v18 — Live Tier Pure-Kotlin `JVX8` Causal Dilated MS-TCN (`< 100 µs/frame`, Zero-JNI).
 *
 * Binary Header Layout (Little-Endian):
 * - `magic`: byte[4] = "JVX8"
 * - `schemaVersion`: uint16 (= 2)
 * - `inChannels`: uint16 (= 20)
 * - `outHeads`: uint16 (= 19)
 * - `numBlocks`: uint16
 * - `hiddenDim`: uint16
 * - `featureChannelSha256Prefix`: byte[8]
 * - `normMean`: float32[inChannels]
 * - `normStd`: float32[inChannels]
 * - `stemW`: float32[hiddenDim * inChannels], `stemB`: float32[hiddenDim]
 * - For each block b in 0..numBlocks-1 (dilation = 1 shl b):
 *   - `dw1`: float32[hiddenDim * 3], `db1`: float32[hiddenDim] (causal depthwise conv k=3)
 *   - `pw1`: float32[hiddenDim * hiddenDim], `pb1`: float32[hiddenDim] (pointwise conv 1x1)
 * - `headW`: float32[outHeads * hiddenDim], `headB`: float32[outHeads]
 *
 * Fail-Loud vs. Production Fault Handling:
 * - When `failLoudOnError == true` (`BuildConfig.DEBUG` or JVM unit tests), throws `IllegalArgumentException`
 *   on header/schema mismatch.
 * - When `failLoudOnError == false` (release builds), records `ModelLoadStatus(loaded=false)` and falls back
 *   to deterministic kinematic + audio probabilities (`isDegradedFallback = true`) so workouts stay usable.
 */
class LiveCausalJvx8Core(
    private val weights: Jvx8Weights?,
    override val loadStatus: ModelLoadStatus
) : TemporalCore {

    class Jvx8Weights(
        val inChannels: Int,
        val outHeads: Int,
        val numBlocks: Int,
        val hiddenDim: Int,
        val normMean: FloatArray,
        val normStd: FloatArray,
        val stemW: FloatArray,
        val stemB: FloatArray,
        val dw1: Array<FloatArray>,
        val db1: Array<FloatArray>,
        val pw1: Array<FloatArray>,
        val pb1: Array<FloatArray>,
        val headW: FloatArray,
        val headB: FloatArray
    )

    companion object {
        const val EXPECTED_SCHEMA_VERSION = 2
        private const val MIN_BLOCKS = 1
        private const val MAX_BLOCKS = 16
        private const val MIN_HIDDEN_DIM = 4
        private const val MAX_HIDDEN_DIM = 256

        fun fromStream(
            stream: InputStream?,
            modelId: String = "live_causal_v18.jvxmodel",
            failLoudOnError: Boolean = true
        ): LiveCausalJvx8Core {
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
            modelId: String = "live_causal_v18.jvxmodel",
            failLoudOnError: Boolean = true,
            startNs: Long = System.nanoTime()
        ): LiveCausalJvx8Core {
            try {
                if (bytes.size < 22) error("JVX8 payload too small: ${bytes.size} bytes")
                val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                val magic = ByteArray(4).also { bb.get(it) }
                if (String(magic, Charsets.US_ASCII) != "JVX8") {
                    error("Invalid JVX8 magic: ${String(magic, Charsets.US_ASCII)}")
                }
                val schemaVersion = bb.short.toInt() and 0xFFFF
                val inChannels = bb.short.toInt() and 0xFFFF
                val outHeads = bb.short.toInt() and 0xFFFF
                val numBlocks = bb.short.toInt() and 0xFFFF
                val hiddenDim = bb.short.toInt() and 0xFFFF
                val hashPrefix = ByteArray(8).also { bb.get(it) }
                val hashHex = hashPrefix.joinToString("") { "%02x".format(it) }

                if (schemaVersion != EXPECTED_SCHEMA_VERSION) {
                    error("Unsupported JVX8 schemaVersion=$schemaVersion (expected $EXPECTED_SCHEMA_VERSION)")
                }
                val isCurrentSchema = inChannels == FeatureFrame.NUM_CHANNELS &&
                    hashPrefix.contentEquals(FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX)
                val isLegacyV18Schema = inChannels == FeatureFrame.LEGACY_V18_NUM_CHANNELS &&
                    hashPrefix.contentEquals(FeatureFrame.LEGACY_V18_CHANNEL_SCHEMA_SHA256_PREFIX)
                if (!isCurrentSchema && !isLegacyV18Schema) {
                    val expHex = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }
                    error("JVX8 schema mismatch: inChannels=$inChannels hash=$hashHex expectedCh=${FeatureFrame.NUM_CHANNELS} expectedHash=$expHex")
                }
                if (outHeads != TemporalOutput.NUM_OUTPUTS) {
                    error("JVX8 outHeads=$outHeads != TemporalOutput.NUM_OUTPUTS=${TemporalOutput.NUM_OUTPUTS}")
                }
                if (numBlocks !in MIN_BLOCKS..MAX_BLOCKS) {
                    error("Unsupported JVX8 numBlocks=$numBlocks (expected $MIN_BLOCKS..$MAX_BLOCKS)")
                }
                if (hiddenDim !in MIN_HIDDEN_DIM..MAX_HIDDEN_DIM) {
                    error("Unsupported JVX8 hiddenDim=$hiddenDim (expected $MIN_HIDDEN_DIM..$MAX_HIDDEN_DIM)")
                }

                val hL = hiddenDim.toLong()
                val expectedFloats = 2L * inChannels.toLong() +
                    hL * inChannels.toLong() + hL +
                    numBlocks.toLong() * (hL * 3L + hL + hL * hL + hL) +
                    outHeads.toLong() * hL + outHeads.toLong()
                val expectedBytes = expectedFloats * 4L
                if (bb.remaining().toLong() < expectedBytes) {
                    error("JVX8 payload truncated: remaining=${bb.remaining()} < expected=$expectedBytes bytes")
                }

                fun readFloats(n: Int, label: String): FloatArray {
                    val arr = FloatArray(n)
                    for (i in 0 until n) {
                        val v = bb.float
                        if (!v.isFinite()) {
                            error("Non-finite JVX8 parameter in $label[$i]")
                        }
                        arr[i] = v
                    }
                    return arr
                }

                val normMean = readFloats(inChannels, "normMean")
                val normStd = readFloats(inChannels, "normStd")
                for (c in 0 until inChannels) {
                    if (normStd[c] <= 0f) {
                        error("Invalid non-positive JVX8 normStd[$c]=${normStd[c]}")
                    }
                }
                val stemW = readFloats(hiddenDim * inChannels, "stemW")
                val stemB = readFloats(hiddenDim, "stemB")
                val dw1 = Array(numBlocks) { b -> readFloats(hiddenDim * 3, "dw1[$b]") }
                val db1 = Array(numBlocks) { b -> readFloats(hiddenDim, "db1[$b]") }
                val pw1 = Array(numBlocks) { b -> readFloats(hiddenDim * hiddenDim, "pw1[$b]") }
                val pb1 = Array(numBlocks) { b -> readFloats(hiddenDim, "pb1[$b]") }
                val headW = readFloats(outHeads * hiddenDim, "headW")
                val headB = readFloats(outHeads, "headB")

                val w = Jvx8Weights(
                    inChannels, outHeads, numBlocks, hiddenDim,
                    normMean, normStd, stemW, stemB, dw1, db1, pw1, pb1, headW, headB
                )
                val loadMs = (System.nanoTime() - startNs) / 1_000_000L
                return LiveCausalJvx8Core(
                    weights = w,
                    loadStatus = ModelLoadStatus(modelId, true, hashHex, loadMs, null)
                )
            } catch (e: Exception) {
                if (failLoudOnError) throw IllegalArgumentException("JVX8 load failed ($modelId): ${e.message}", e)
                return handleLoadError(modelId, startNs, e.message ?: "unknown", false)
            }
        }

        private fun handleLoadError(
            modelId: String,
            startNs: Long,
            reason: String,
            failLoud: Boolean
        ): LiveCausalJvx8Core {
            if (failLoud) throw IllegalArgumentException("JVX8 load failed ($modelId): $reason")
            val loadMs = (System.nanoTime() - startNs) / 1_000_000L
            return LiveCausalJvx8Core(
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
        val maxDil = if (b > 0) (1 shl (b - 1)) * 2 else 2
        var rl = 4
        while (rl <= maxDil) rl = rl shl 1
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

    @Synchronized
    override fun step(feature: FeatureFrame): TemporalOutput {
        val w = weights ?: return deterministicFallback(feature)
        val h = w.hiddenDim
        val cIn = w.inChannels

        // 1. NaN/Inf-safe standardization of input channels (matches LiveCausalJvx9Core)
        val x = feature.channels
        val maskLegacyCh19 = cIn == FeatureFrame.LEGACY_V18_NUM_CHANNELS && x.size >= FeatureFrame.NUM_CHANNELS
        for (c in 0 until cIn) {
            // Do not leak 24-ch JVF8 ch[19] (ankleStanceWidthNorm) into legacy 20-ch opticalSubFootRopeEnergy slot.
            val raw = if (maskLegacyCh19 && c == 19) 0f else if (c < x.size) x[c] else 0f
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

        // 2. Stem 1x1 projection + SiLU/ReLU
        for (o in 0 until h) {
            var acc = w.stemB[o]
            val rowOff = o * cIn
            for (c in 0 until cIn) acc += w.stemW[rowOff + c] * normBuf[c]
            curBuf[o] = safeRelu(acc)
        }

        // 3. Causal Dilated Depthwise-Separable Residual TCN Blocks
        val pos0 = stepIdx and ringMask
        for (b in 0 until w.numBlocks) {
            val ring = rings[b]
            val dil = 1 shl b
            val pos1 = (stepIdx - dil) and ringMask
            val pos2 = (stepIdx - 2 * dil) and ringMask
            val off0 = pos0 * h
            val off1 = pos1 * h
            val off2 = pos2 * h
            // Store current block input into ring slot pos0
            System.arraycopy(curBuf, 0, ring, off0, h)

            val dw = w.dw1[b]
            val db = w.db1[b]
            for (c in 0 until h) {
                val wOff = c * 3
                val v = db[c] +
                    dw[wOff] * ring[off2 + c] +
                    dw[wOff + 1] * ring[off1 + c] +
                    dw[wOff + 2] * ring[off0 + c]
                tmpBuf[c] = safeRelu(v)
            }

            val pw = w.pw1[b]
            val pb = w.pb1[b]
            for (o in 0 until h) {
                var acc = pb[o]
                val rowOff = o * h
                for (c in 0 until h) acc += pw[rowOff + c] * tmpBuf[c]
                // Residual connection + ReLU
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
        return TemporalOutput.fromRawOutputsInto(
            feature.timestampMs, outBuf, armOutBuf, legOutBuf, ropeOutBuf, isDegraded = false
        )
    }

    @Synchronized
    override fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> {
        reset()
        val out = ArrayList<TemporalOutput>(features.size)
        for (f in features) {
            val s = step(f)
            out.add(TemporalOutput.fromRawOutputs(f.timestampMs, outBuf, isDegraded = s.isDegradedFallback))
        }
        return out
    }

    override fun close() {
        // Pure Kotlin — zero native resources to release
    }

    private fun finiteOrZero(v: Float): Float = if (v.isFinite()) v else 0f

    private fun deterministicFallback(f: FeatureFrame): TemporalOutput {
        val ch = f.channels
        val hipLift = if (ch.isNotEmpty()) finiteOrZero(ch[0]) else 0f
        val ankL = if (ch.size > 2) finiteOrZero(ch[2]) else 0f
        val ankR = if (ch.size > 3) finiteOrZero(ch[3]) else 0f
        val audioZ = if (ch.size > 17) finiteOrZero(ch[17]) else 0f
        val optE = if (ch.size > 18) finiteOrZero(ch[18]) else 0f
        val jumpLogit = (hipLift * 4.5f + audioZ * 0.8f - 1.4f)
        val leftLogit = (ankL * 3.5f + optE * 0.6f - 1.2f)
        val rightLogit = (ankR * 3.5f + optE * 0.6f - 1.2f)
        val activeLogit = ((kotlin.math.abs(hipLift) + optE * 0.3f + audioZ * 0.3f) * 2.0f - 0.8f)
        outBuf.fill(0f)
        outBuf[0] = jumpLogit
        outBuf[1] = leftLogit
        outBuf[2] = rightLogit
        outBuf[3] = activeLogit
        outBuf[4] = -4f
        return TemporalOutput.fromRawOutputs(f.timestampMs, outBuf, isDegraded = true)
    }
}
