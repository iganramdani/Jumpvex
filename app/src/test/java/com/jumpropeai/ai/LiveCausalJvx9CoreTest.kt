package com.jumpropeai.ai

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.LiveCausalJvx9Core
import com.jumpropeai.ai.temporal.TemporalOutput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp

/**
 * Verifies AI Engine v20 `LiveCausalJvx9Core` binary decoding, exact causal multi-scale
 * (k=3 + k=5) forward-pass parity, NaN/Inf resilience, strict causality, reset determinism,
 * and fail-loud vs. release fallback behavior.
 */
class LiveCausalJvx9CoreTest {

    private fun buildSyntheticJvx9(
        numBlocks: Int = 2,
        hiddenDim: Int = 4,
        schemaVersion: Int = LiveCausalJvx9Core.EXPECTED_SCHEMA_VERSION,
        magic: String = "JVX9",
        hashPrefix: ByteArray = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX
    ): Pair<ByteArray, SyntheticWeights> {
        val inCh = FeatureFrame.NUM_CHANNELS
        val outCh = TemporalOutput.NUM_OUTPUTS
        val normMean = FloatArray(inCh) { (it % 5) * 0.05f }
        val normStd = FloatArray(inCh) { 1.0f + (it % 3) * 0.25f }
        val stemW = FloatArray(hiddenDim * inCh) { ((it % 7) - 3) * 0.1f }
        val stemB = FloatArray(hiddenDim) { 0.05f * (it + 1) }

        val dws3W = Array(numBlocks) { b -> FloatArray(hiddenDim * 3) { (((it + b) % 5) - 2) * 0.15f } }
        val dws3B = Array(numBlocks) { b -> FloatArray(hiddenDim) { 0.02f * (b + 1) } }
        val dws5W = Array(numBlocks) { b -> FloatArray(hiddenDim * 5) { (((it + b * 2) % 7) - 3) * 0.12f } }
        val dws5B = Array(numBlocks) { b -> FloatArray(hiddenDim) { -0.01f * (b + 1) } }
        val pwsW = Array(numBlocks) { b -> FloatArray(hiddenDim * hiddenDim) { (((it + b) % 5) - 2) * 0.1f } }
        val pwsB = Array(numBlocks) { b -> FloatArray(hiddenDim) { 0.03f * (b + 1) } }

        val headW = FloatArray(outCh * hiddenDim) { ((it % 9) - 4) * 0.08f }
        val headB = FloatArray(outCh) { (it - 9) * 0.04f }

        val out = ByteArrayOutputStream()
        fun writeU16(v: Int) {
            val b = ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort(v.toShort()).array()
            out.write(b)
        }
        fun writeFloats(arr: FloatArray) {
            val b = ByteBuffer.allocate(arr.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (v in arr) b.putFloat(v)
            out.write(b.array())
        }

        out.write(magic.toByteArray(Charsets.US_ASCII))
        writeU16(schemaVersion)
        writeU16(inCh)
        writeU16(outCh)
        writeU16(numBlocks)
        writeU16(hiddenDim)
        out.write(hashPrefix)
        writeFloats(normMean)
        writeFloats(normStd)
        writeFloats(stemW)
        writeFloats(stemB)
        for (b in 0 until numBlocks) {
            writeFloats(dws3W[b])
            writeFloats(dws3B[b])
        }
        for (b in 0 until numBlocks) {
            writeFloats(dws5W[b])
            writeFloats(dws5B[b])
        }
        for (b in 0 until numBlocks) {
            writeFloats(pwsW[b])
            writeFloats(pwsB[b])
        }
        writeFloats(headW)
        writeFloats(headB)

        val sw = SyntheticWeights(
            inCh, outCh, numBlocks, hiddenDim,
            normMean, normStd, stemW, stemB,
            dws3W, dws3B, dws5W, dws5B, pwsW, pwsB,
            headW, headB
        )
        return out.toByteArray() to sw
    }

    private class SyntheticWeights(
        val inCh: Int,
        val outCh: Int,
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

    private fun referenceForward(seq: List<FloatArray>, w: SyntheticWeights): List<FloatArray> {
        val tLen = seq.size
        val hDim = w.hiddenDim
        var h = Array(tLen) { FloatArray(hDim) }
        for (t in 0 until tLen) {
            val norm = FloatArray(w.inCh) { c ->
                val raw = seq[t][c]
                when {
                    raw.isNaN() -> 0f
                    raw == Float.POSITIVE_INFINITY -> 8f
                    raw == Float.NEGATIVE_INFINITY -> -8f
                    else -> ((raw - w.normMean[c]) / maxOf(w.normStd[c], 1e-4f)).coerceIn(-8f, 8f)
                }
            }
            for (o in 0 until hDim) {
                var acc = w.stemB[o]
                for (c in 0 until w.inCh) acc += w.stemW[o * w.inCh + c] * norm[c]
                h[t][o] = maxOf(acc, 0f)
            }
        }
        for (b in 0 until w.numBlocks) {
            val d = 1 shl b
            val nextH = Array(tLen) { FloatArray(hDim) }
            for (t in 0 until tLen) {
                val branch = FloatArray(hDim)
                for (c in 0 until hDim) {
                    var v3 = w.dws3B[b][c]
                    for (k in 0 until 3) {
                        val srcT = t - (2 - k) * d
                        if (srcT >= 0) v3 += w.dws3W[b][c * 3 + k] * h[srcT][c]
                    }
                    var v5 = w.dws5B[b][c]
                    for (k in 0 until 5) {
                        val srcT = t - (4 - k) * d
                        if (srcT >= 0) v5 += w.dws5W[b][c * 5 + k] * h[srcT][c]
                    }
                    branch[c] = (maxOf(v3, 0f) + maxOf(v5, 0f)) * 0.5f
                }
                for (o in 0 until hDim) {
                    var acc = w.pwsB[b][o]
                    for (c in 0 until hDim) acc += w.pwsW[b][o * hDim + c] * branch[c]
                    nextH[t][o] = maxOf(h[t][o] + acc, 0f)
                }
            }
            h = nextH
        }
        return List(tLen) { t ->
            FloatArray(w.outCh) { o ->
                var acc = w.headB[o]
                for (c in 0 until hDim) acc += w.headW[o * hDim + c] * h[t][c]
                acc
            }
        }
    }

    private fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp(-x.coerceIn(-16f, 16f).toDouble()))).toFloat()

    @Test
    fun jvx9MatchesReferenceForwardPassWithin1e5() {
        val (bytes, sw) = buildSyntheticJvx9(numBlocks = 3, hiddenDim = 6)
        val core = LiveCausalJvx9Core.fromBytes(bytes, failLoudOnError = true)
        assertTrue("JVX9 should load cleanly", core.loadStatus.loaded)

        val rawSeq = List(24) { t ->
            FloatArray(FeatureFrame.NUM_CHANNELS) { c -> ((t * 7 + c * 3) % 19 - 9) * 0.11f }
        }
        val frames = rawSeq.mapIndexed { t, ch -> FeatureFrame(t * 33L, ch, 120f, 140f, 0.9f, true, true) }
        val actual = core.analyzeSequence(frames)
        val expectedLogits = referenceForward(rawSeq, sw)

        assertEquals(expectedLogits.size, actual.size)
        var maxDiff = 0f
        for (t in actual.indices) {
            val a = actual[t]
            val e = expectedLogits[t]
            assertFalse(a.isDegradedFallback)
            maxDiff = maxOf(
                maxDiff,
                abs(a.pJump - sigmoid(e[0])),
                abs(a.pLeftStep - sigmoid(e[1])),
                abs(a.pRightStep - sigmoid(e[2])),
                abs(a.pActive - sigmoid(e[3])),
                abs(a.pTrip - sigmoid(e[4]))
            )
            for (i in 0 until 4) maxDiff = maxOf(maxDiff, abs(a.armLogits[i] - e[5 + i]))
            for (i in 0 until 7) maxDiff = maxOf(maxDiff, abs(a.legLogits[i] - e[9 + i]))
            for (i in 0 until 3) maxDiff = maxOf(maxDiff, abs(a.ropeMultLogits[i] - e[16 + i]))
        }
        assertTrue("JVX9 max abs diff=$maxDiff exceeded 1e-5", maxDiff <= 1e-5f)
    }

    @Test
    fun jvx9EnforcesStrictCausalityAndResetDeterminism() {
        val (bytes, _) = buildSyntheticJvx9(numBlocks = 3, hiddenDim = 4)
        val core = LiveCausalJvx9Core.fromBytes(bytes, failLoudOnError = true)

        val baseFrames = List(16) { t ->
            val ch = FloatArray(FeatureFrame.NUM_CHANNELS) { c -> ((t + c) % 11) * 0.1f }
            FeatureFrame(t * 33L, ch, 120f, 140f, 0.9f, true, true)
        }
        val futurePerturbed = baseFrames.mapIndexed { t, f ->
            if (t < 7) f else {
                val ch = FloatArray(FeatureFrame.NUM_CHANNELS) { c -> f.channels[c] + 100f }
                FeatureFrame(f.timestampMs, ch, 120f, 140f, 0.9f, true, true)
            }
        }

        val outA = core.analyzeSequence(baseFrames)
        val outB = core.analyzeSequence(futurePerturbed)
        val outA2 = core.analyzeSequence(baseFrames)

        for (t in 0 until 7) {
            assertEquals("Future leak at t=$t", outA[t].pJump, outB[t].pJump, 0f)
            assertEquals("Future leak active at t=$t", outA[t].pActive, outB[t].pActive, 0f)
        }
        for (t in outA.indices) {
            assertEquals("Reset determinism mismatch at t=$t", outA[t].pJump, outA2[t].pJump, 0f)
        }
    }

    @Test
    fun jvx9SanitizesNanAndInfAndHandlesCorruptHeaders() {
        val (bytes, _) = buildSyntheticJvx9(numBlocks = 2, hiddenDim = 4)
        val core = LiveCausalJvx9Core.fromBytes(bytes, failLoudOnError = true)
        val badCh = FloatArray(FeatureFrame.NUM_CHANNELS) { 0f }.apply {
            this[0] = Float.NaN
            this[1] = Float.POSITIVE_INFINITY
            this[2] = Float.NEGATIVE_INFINITY
        }
        val out = core.step(FeatureFrame(33L, badCh, 120f, 140f, 0.9f, true, true))
        assertTrue(out.pJump.isFinite() && out.pActive.isFinite() && out.pTrip.isFinite())

        // Truncated payload must throw in failLoudOnError=true and fall back safely in release
        val truncated = bytes.copyOf(bytes.size - 16)
        var threwTrunc = false
        try {
            LiveCausalJvx9Core.fromBytes(truncated, failLoudOnError = true)
        } catch (_: IllegalArgumentException) {
            threwTrunc = true
        }
        assertTrue("Expected fail-loud on truncated JVX9", threwTrunc)

        val fallbackCore = LiveCausalJvx9Core.fromBytes(truncated, failLoudOnError = false)
        assertFalse(fallbackCore.loadStatus.loaded)
        val fbOut = fallbackCore.step(FeatureFrame(66L, badCh, 120f, 140f, 0.9f, true, true))
        assertTrue(fbOut.isDegradedFallback)
        assertTrue(fbOut.pJump.isFinite() && fbOut.pActive.isFinite())
    }
}
