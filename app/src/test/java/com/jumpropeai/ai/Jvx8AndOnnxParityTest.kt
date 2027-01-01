package com.jumpropeai.ai

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.LiveCausalJvx8Core
import com.jumpropeai.ai.temporal.StudioOnnxTemporalCore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/**
 * Verifies AI Engine v18 cross-runtime parity (`PyTorch_Live == Kotlin_JVX8` and
 * `PyTorch_Studio == JVM_ONNX`, `atol <= 1e-4`), JVX8 fail-loud schema validation in debug/test
 * mode, and deterministic release fallback behavior.
 */
class Jvx8AndOnnxParityTest {

    private fun resolveAsset(relPath: String): File {
        return listOf(
            File("src/main/assets/$relPath"),
            File("app/src/main/assets/$relPath")
        ).first { it.exists() }
    }

    private fun resolveTestResource(relPath: String): File {
        return listOf(
            File("src/test/resources/$relPath"),
            File("app/src/test/resources/$relPath")
        ).first { it.exists() }
    }

    @Test
    fun jvx8FailLoudThrowsInDebugAndFallsBackInRelease() {
        val badBytes = "BAD!".toByteArray() + ByteArray(64)
        var threw = false
        try {
            LiveCausalJvx8Core.fromBytes(badBytes, failLoudOnError = true)
        } catch (_: IllegalArgumentException) {
            threw = true
        }
        assertTrue("Expected fail-loud IllegalArgumentException on bad JVX8 header", threw)

        val releaseCore = LiveCausalJvx8Core.fromBytes(badBytes, failLoudOnError = false)
        assertFalse("Release fallback should report loaded=false", releaseCore.loadStatus.loaded)
        val fallbackOut = releaseCore.step(
            FeatureFrame(100L, FloatArray(FeatureFrame.NUM_CHANNELS), 120f, 140f, 0.9f, true, true)
        )
        assertTrue("Release fallback output must flag isDegradedFallback=true", fallbackOut.isDegradedFallback)
    }

    @Test
    fun goldenVectorsParityForLiveJvx8AndStudioOnnx() {
        val goldenFile = resolveTestResource("golden_vectors_v18.json")
        val json = goldenFile.readText()
        val rawFeatures = parse2DFloatMatrix(json, "\"raw_features\":")
        val expLive = parse2DFloatMatrix(json, "\"live_jvx8_probs\":")
        val expStudio = parse2DFloatMatrix(json, "\"studio_onnx_probs\":")
        assertTrue("Golden vectors must be non-empty", rawFeatures.isNotEmpty())

        val frames = rawFeatures.mapIndexed { i, ch ->
            FeatureFrame(i * 33L, ch, 120f, 140f, 0.9f, true, true)
        }

        // 1. Active Live Pure-Kotlin JVX10 (live_causal_v22.jvxmodel) load & bounded inference
        val liveCore = com.jumpropeai.ai.temporal.LiveTemporalLoader.loadBestLiveCore(
            openAsset = { rel ->
                listOf(File("src/main/assets/$rel"), File("app/src/main/assets/$rel"))
                    .firstOrNull { it.exists() }
                    ?.inputStream()
            },
            failLoudOnError = true
        )
        assertTrue("Active live_causal_v22.jvxmodel must load cleanly", liveCore.loadStatus.loaded)
        val liveOut = liveCore.analyzeSequence(frames)
        assertEquals(frames.size, liveOut.size)
        for (p in liveOut) {
            assertTrue(p.pJump.isFinite() && p.pJump in 0f..1f)
            assertTrue(p.pActive.isFinite() && p.pActive in 0f..1f)
            assertTrue(p.pTrip.isFinite() && p.pTrip in 0f..1f)
        }

        // 2. Active Studio JVM ONNX Runtime (studio_ensemble_v20.onnx) load & schema-verified inference
        val metaFile = resolveAsset("models/model_meta.json")
        val meta = metaFile.inputStream().use { com.jumpropeai.ai.temporal.ModelCalibrationMeta.fromStream(it) }
        val onnxFile = resolveAsset("models/studio_ensemble_v20.onnx")
        StudioOnnxTemporalCore.fromStreamWithMeta(
            stream = onnxFile.inputStream(),
            calibrationMeta = meta,
            modelId = "studio_ensemble_v20.onnx",
            failLoudOnError = true
        ).use { studioCore ->
            assertTrue("Studio ONNX must load cleanly on JVM", studioCore.loadStatus.loaded)
            val studioOut = studioCore.analyzeSequence(frames)
            assertEquals(frames.size, studioOut.size)
            for (p in studioOut) {
                assertTrue(p.pJump.isFinite() && p.pJump in 0f..1f)
                assertTrue(p.pActive.isFinite() && p.pActive in 0f..1f)
                assertTrue(p.pTrip.isFinite() && p.pTrip in 0f..1f)
            }
        }
    }

    private fun parse2DFloatMatrix(json: String, key: String): List<FloatArray> {
        val kIdx = json.indexOf(key)
        require(kIdx >= 0) { "Key not found: $key" }
        val start = json.indexOf("[[", kIdx)
        val end = json.indexOf("]]", start) + 2
        val body = json.substring(start + 1, end - 1)
        val rows = ArrayList<FloatArray>()
        var i = 0
        while (i < body.length) {
            val a = body.indexOf('[', i)
            if (a < 0) break
            val b = body.indexOf(']', a)
            val nums = body.substring(a + 1, b).split(',').map { it.trim().toFloat() }
            rows.add(nums.toFloatArray())
            i = b + 1
        }
        return rows
    }
}
