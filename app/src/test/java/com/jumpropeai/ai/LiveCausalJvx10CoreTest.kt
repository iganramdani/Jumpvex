package com.jumpropeai.ai

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.LiveCausalJvx10Core
import com.jumpropeai.ai.temporal.LiveTemporalLoader
import com.jumpropeai.ai.temporal.TemporalOutput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Verifies AI Engine v22 `LiveCausalJvx10Core` binary decoding, RG-LRU & minGRU streaming,
 * reset determinism, NaN/Inf resilience, fail-loud validation, and LiveTemporalLoader priority.
 */
class LiveCausalJvx10CoreTest {

    private fun buildSyntheticJvx10Bytes(
        variant: Int = LiveCausalJvx10Core.VARIANT_RG_LRU,
        schemaVersion: Int = LiveCausalJvx10Core.EXPECTED_SCHEMA_VERSION,
        inChannels: Int = FeatureFrame.NUM_CHANNELS,
        outHeads: Int = TemporalOutput.NUM_OUTPUTS,
        numLayers: Int = 2,
        hiddenDim: Int = 8,
        hashPrefix: ByteArray = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX
    ): ByteArray {
        val perLayer = hiddenDim + (hiddenDim * 4 + hiddenDim) + 3 * (hiddenDim * hiddenDim + hiddenDim) + hiddenDim
        val totalFloats = 2 * inChannels +
            (hiddenDim * inChannels + hiddenDim) +
            numLayers * perLayer +
            hiddenDim +
            (outHeads * hiddenDim + outHeads)
        val bb = ByteBuffer.allocate(24 + totalFloats * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.put("JV10".toByteArray(Charsets.US_ASCII))
        bb.putShort(schemaVersion.toShort())
        bb.putShort(variant.toShort())
        bb.putShort(inChannels.toShort())
        bb.putShort(outHeads.toShort())
        bb.putShort(numLayers.toShort())
        bb.putShort(hiddenDim.toShort())
        bb.put(hashPrefix)

        // normMean = 0, normStd = 1
        repeat(inChannels) { bb.putFloat(0f) }
        repeat(inChannels) { bb.putFloat(1f) }
        // stemW, stemB
        for (i in 0 until hiddenDim * inChannels) bb.putFloat(if (i % 7 == 0) 0.15f else 0.02f)
        repeat(hiddenDim) { bb.putFloat(0.05f) }
        // per-layer parameters
        repeat(numLayers) {
            repeat(hiddenDim) { bb.putFloat(1.0f) } // rmsGamma
            repeat(hiddenDim * 4) { bb.putFloat(0.25f) } // convW
            repeat(hiddenDim) { bb.putFloat(0.0f) } // convB
            repeat(hiddenDim * hiddenDim) { bb.putFloat(0.05f) } // wrW
            repeat(hiddenDim) { bb.putFloat(0.1f) } // wrB
            repeat(hiddenDim * hiddenDim) { bb.putFloat(0.05f) } // wiW
            repeat(hiddenDim) { bb.putFloat(0.0f) } // wiB
            repeat(hiddenDim) { bb.putFloat(4.0f) } // aParam (~0.98 decay)
            repeat(hiddenDim * hiddenDim) { bb.putFloat(0.04f) } // outW
            repeat(hiddenDim) { bb.putFloat(0.0f) } // outB
        }
        repeat(hiddenDim) { bb.putFloat(1.0f) } // finalRmsGamma
        repeat(outHeads * hiddenDim) { bb.putFloat(0.08f) } // headW
        repeat(outHeads) { bb.putFloat(-0.2f) } // headB
        return bb.array()
    }

    @Test
    fun rgLruAndMinGruStepDeterminismAndReset() {
        for (variant in intArrayOf(LiveCausalJvx10Core.VARIANT_RG_LRU, LiveCausalJvx10Core.VARIANT_MIN_GRU)) {
            val bytes = buildSyntheticJvx10Bytes(variant = variant)
            val core = LiveCausalJvx10Core.fromBytes(bytes, failLoudOnError = true)
            assertTrue(core.loadStatus.loaded)

            val frames = List(6) { idx ->
                val ch = FloatArray(FeatureFrame.NUM_CHANNELS) { c ->
                    if (c == 0) idx * 0.25f else 0.1f
                }
                FeatureFrame(
                    timestampMs = idx * 33L,
                    channels = ch,
                    torsoScalePx = 120f,
                    legScalePx = 140f,
                    meanDistalConf = 0.9f,
                    hasWorld3D = true,
                    isFrontFacing = true
                )
            }
            val run1 = frames.map { core.step(it) }
            core.reset()
            val run2 = frames.map { core.step(it) }

            for (i in run1.indices) {
                assertFalse(run1[i].isDegradedFallback)
                assertTrue(run1[i].pJump.isFinite())
                assertEquals(run1[i].pJump, run2[i].pJump, 1e-6f)
                assertEquals(run1[i].pActive, run2[i].pActive, 1e-6f)
            }
        }
    }

    @Test
    fun nanAndInfInputsStayFinite() {
        val core = LiveCausalJvx10Core.fromBytes(buildSyntheticJvx10Bytes(), failLoudOnError = true)
        val bad = FloatArray(FeatureFrame.NUM_CHANNELS) { Float.NaN }
        bad[0] = Float.POSITIVE_INFINITY
        bad[1] = Float.NEGATIVE_INFINITY
        val out = core.step(
            FeatureFrame(
                timestampMs = 33L,
                channels = bad,
                torsoScalePx = 120f,
                legScalePx = 140f,
                meanDistalConf = 0.9f,
                hasWorld3D = true,
                isFrontFacing = true
            )
        )
        assertTrue(out.pJump.isFinite())
        assertTrue(out.pActive.isFinite())
    }

    @Test
    fun truncatedPayloadFailsLoudOrFallsBackCleanly() {
        val truncated = buildSyntheticJvx10Bytes().copyOf(40)
        var threw = false
        try {
            LiveCausalJvx10Core.fromBytes(truncated, failLoudOnError = true)
        } catch (_: IllegalArgumentException) {
            threw = true
        }
        assertTrue("Expected IllegalArgumentException on truncated JVX10 payload", threw)

        val fallback = LiveCausalJvx10Core.fromBytes(truncated, failLoudOnError = false)
        assertFalse(fallback.loadStatus.loaded)
        val out = fallback.step(
            FeatureFrame(
                timestampMs = 33L,
                channels = FloatArray(FeatureFrame.NUM_CHANNELS),
                torsoScalePx = 120f,
                legScalePx = 140f,
                meanDistalConf = 0.9f,
                hasWorld3D = true,
                isFrontFacing = true
            )
        )
        assertTrue(out.isDegradedFallback)
        assertTrue(out.pJump.isFinite())
    }

    @Test
    fun loaderPrefersJvx10WhenAssetPresent() {
        val jvx10Bytes = buildSyntheticJvx10Bytes(variant = LiveCausalJvx10Core.VARIANT_RG_LRU)
        val loaded = LiveTemporalLoader.loadBestLiveCore(
            openAsset = { path ->
                if (path == "models/live_causal_v22.jvxmodel") ByteArrayInputStream(jvx10Bytes) else null
            },
            failLoudOnError = true
        )
        assertTrue(loaded is LiveCausalJvx10Core)
        assertTrue(loaded.loadStatus.loaded)
    }
}
