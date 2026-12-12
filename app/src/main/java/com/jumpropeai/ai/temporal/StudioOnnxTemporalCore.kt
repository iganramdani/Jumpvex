package com.jumpropeai.ai.temporal

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.jumpropeai.ai.signal.FeatureFrame
import java.io.InputStream
import java.nio.FloatBuffer
import kotlin.math.min

/**
 * AI Engine v18 — Ephemeral Video Studio Bidirectional `ONNX Runtime` Temporal Core.
 *
 * Lifecycle & Memory Invariants:
 * - Instantiated strictly AFTER `StudioPoseProvider.close()` so MediaPipe and ONNX Runtime native
 *   buffers never coexist in RAM on 3–4 GB Helio G85 devices.
 * - Executes `studio_temporal_v18.onnx` in fixed 30-second chunked overlap-add windows (`2s` overlap)
 *   keeping peak activation RAM `O(1)` regardless of 180s+ Endurance Sprint length.
 * - Runs the exact same ONNX graph on Android (`onnxruntime-android`) and desktop JVM CI (`onnxruntime`).
 */
class StudioOnnxTemporalCore private constructor(
    private val env: OrtEnvironment?,
    private val session: OrtSession?,
    override val loadStatus: ModelLoadStatus
) : TemporalCore {

    companion object {
        const val DEFAULT_CHUNK_FRAMES = 900  // ~30s @ 30 FPS (or 15s @ 60 FPS)
        const val DEFAULT_OVERLAP_FRAMES = 60 // ~2s overlap on each side
        const val INTRA_OP_THREADS = 4

        fun fromStream(
            stream: InputStream?,
            modelId: String = "studio_temporal_v18.onnx",
            failLoudOnError: Boolean = true
        ): StudioOnnxTemporalCore {
            val t0 = System.nanoTime()
            if (stream == null) {
                if (failLoudOnError) throw IllegalArgumentException("ONNX asset stream is null ($modelId)")
                return StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", 0L, "null stream"))
            }
            return try {
                val bytes = stream.use { it.readBytes() }
                fromBytes(bytes, modelId, failLoudOnError, t0)
            } catch (e: Exception) {
                if (failLoudOnError) throw e
                val ms = (System.nanoTime() - t0) / 1_000_000L
                StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", ms, e.message))
            }
        }

        fun fromBytes(
            bytes: ByteArray,
            modelId: String = "studio_temporal_v18.onnx",
            failLoudOnError: Boolean = true,
            startNs: Long = System.nanoTime()
        ): StudioOnnxTemporalCore {
            return try {
                val env = OrtEnvironment.getEnvironment()
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(INTRA_OP_THREADS)
                    setInterOpNumThreads(1)
                    setMemoryPatternOptimization(true)
                    setCPUArenaAllocator(false) // Minimize retained native arena RAM on 3-4 GB devices
                }
                val session = env.createSession(bytes, opts)
                val ms = (System.nanoTime() - startNs) / 1_000_000L
                val hashHex = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }
                StudioOnnxTemporalCore(env, session, ModelLoadStatus(modelId, true, hashHex, ms, null))
            } catch (e: Exception) {
                if (failLoudOnError) throw IllegalStateException("ONNX session init failed ($modelId): ${e.message}", e)
                val ms = (System.nanoTime() - startNs) / 1_000_000L
                StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", ms, e.message))
            }
        }
    }

    override fun reset() {
        // Stateless batch sequence inference
    }

    override fun step(feature: FeatureFrame): TemporalOutput? {
        throw UnsupportedOperationException("StudioOnnxTemporalCore is batch-only; call analyzeSequence()")
    }

    /**
     * Runs bidirectional ONNX sequence inference in bounded 30s chunked overlap-add windows (`O(1)` RAM).
     */
    @Volatile
    var isClosed: Boolean = false
        private set

    /** Verifies optional 8-byte hex schema prefix from `model_meta.json` against active 24-ch contract. */
    fun matchesSchemaHash(expectedSchemaHex: String?): Boolean {
        if (expectedSchemaHex.isNullOrBlank()) return true
        return loadStatus.schemaHashHex.equals(expectedSchemaHex, ignoreCase = true)
    }

    override fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> {
        val n = features.size
        if (n == 0) return emptyList()
        val ortEnv = env
        val ortSession = session
        if (isClosed || ortEnv == null || ortSession == null) {
            // Production fallback: delegate to deterministic fallback via LiveCausalJvx8Core(null)
            return LiveCausalJvx8Core(null, loadStatus).analyzeSequence(features)
        }

        val modelInCh = ((ortSession.inputInfo["features"]?.info as? TensorInfo)?.shape?.getOrNull(2)?.toInt())
            ?.takeIf { it > 0 } ?: FeatureFrame.NUM_CHANNELS
        val cIn = modelInCh
        val cOut = TemporalOutput.NUM_OUTPUTS
        val accum = Array(n) { FloatArray(cOut) }
        val weights = FloatArray(n)
        val maxChunkLen = min(n, DEFAULT_CHUNK_FRAMES)
        val flat = FloatArray(maxChunkLen * cIn)

        val step = DEFAULT_CHUNK_FRAMES - 2 * DEFAULT_OVERLAP_FRAMES
        var start = 0
        while (start < n) {
            val end = min(n, start + DEFAULT_CHUNK_FRAMES)
            val len = end - start
            for (i in 0 until len) {
                val src = features[start + i].channels
                val copyLen = min(src.size, cIn)
                System.arraycopy(src, 0, flat, i * cIn, copyLen)
                if (copyLen < cIn) {
                    java.util.Arrays.fill(flat, i * cIn + copyLen, (i + 1) * cIn, 0f)
                }
            }

            val shape = longArrayOf(1L, len.toLong(), cIn.toLong())
            OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(flat, 0, len * cIn), shape).use { tensor ->
                ortSession.run(mapOf("features" to tensor)).use { results ->
                    val outTensor = results[0] as OnnxTensor
                    val outBuf = outTensor.floatBuffer
                    for (i in 0 until len) {
                        val globalIdx = start + i
                        // Triangular taper inside overlap margins to eliminate boundary seams
                        val wLeft = if (start > 0 && i < DEFAULT_OVERLAP_FRAMES) {
                            (i + 1).toFloat() / (DEFAULT_OVERLAP_FRAMES + 1).toFloat()
                        } else 1f
                        val wRight = if (end < n && i >= len - DEFAULT_OVERLAP_FRAMES) {
                            (len - i).toFloat() / (DEFAULT_OVERLAP_FRAMES + 1).toFloat()
                        } else 1f
                        val w = min(wLeft, wRight)
                        val dst = accum[globalIdx]
                        val base = i * cOut
                        for (k in 0 until cOut) dst[k] += outBuf.get(base + k) * w
                        weights[globalIdx] += w
                    }
                }
            }
            if (end == n) break
            start += step
        }

        val outputs = ArrayList<TemporalOutput>(n)
        for (i in 0 until n) {
            val invW = if (weights[i] > 1e-6f) 1f / weights[i] else 1f
            val row = accum[i]
            for (k in 0 until cOut) row[k] *= invW
            outputs.add(TemporalOutput.fromRawOutputs(features[i].timestampMs, row, isDegraded = false))
        }
        return outputs
    }

    override fun close() {
        isClosed = true
        runCatching { session?.close() }
    }
}
