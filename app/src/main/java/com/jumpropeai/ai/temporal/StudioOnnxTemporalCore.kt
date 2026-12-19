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
 * AI Engine v20/v21 — Ephemeral Video Studio Bidirectional `ONNX Runtime` Temporal Core.
 *
 * Lifecycle & Memory Invariants:
 * - Instantiated strictly AFTER `StudioPoseProvider.close()` so MediaPipe and ONNX Runtime native
 *   buffers never coexist in RAM on 3–4 GB Helio G85 devices.
 * - Executes `studio_temporal_v20.onnx` (24-ch JVF8) or legacy `studio_temporal_v18.onnx` (20-ch)
 *   in fixed 30-second chunked overlap-add windows (`2s` overlap), keeping peak activation RAM `O(1)`
 *   regardless of 180s+ Endurance Sprint length.
 * - Enforces `[AI-12]` 8-byte `channel_schema_sha256` prefix guard from `model_meta.json` for
 *   24-ch v20/v21 models while remaining backward-compatible with legacy 20-ch `studio_temporal_v18.onnx`.
 * - Runs the exact same ONNX graph on Android (`onnxruntime-android`) and desktop JVM CI (`onnxruntime`).
 */
class StudioOnnxTemporalCore private constructor(
    private val env: OrtEnvironment?,
    private val session: OrtSession?,
    override val loadStatus: ModelLoadStatus,
    val inputChannels: Int = 0
) : TemporalCore {

    companion object {
        const val DEFAULT_CHUNK_FRAMES = 900  // ~30s @ 30 FPS (or 15s @ 60 FPS)
        const val DEFAULT_OVERLAP_FRAMES = 60 // ~2s overlap on each side
        fun defaultIntraOpThreads(): Int =
            if (Runtime.getRuntime().availableProcessors() <= 8) 2 else 4

        val INTRA_OP_THREADS: Int
            get() = defaultIntraOpThreads()
        const val SCHEMA_HASH_HEX_LENGTH = 16 // 8-byte SHA-256 prefix in hex

        private val HEX_16_REGEX = Regex("^[0-9a-fA-F]{16}$")

        /** Canonical 8-byte (16-hex-char) SHA-256 prefix for the 24-channel JVF8 schema. */
        val CANONICAL_SCHEMA_HASH_HEX: String by lazy {
            FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }
        }

        /** Legacy 8-byte (16-hex-char) SHA-256 prefix for bundled 20-channel v18 compatibility. */
        val LEGACY_V18_SCHEMA_HASH_HEX: String by lazy {
            FeatureFrame.LEGACY_V18_CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }
        }

        /**
         * Aggregates chunk-level `clip_gate_prob` via frame-length weighting so short trailing
         * chunks on >30s videos cannot overwhelm the dominant clip body while remaining identical
         * to the single chunk output on <=30s clips.
         */
        internal fun aggregateChunkGateProb(weightedSum: Double, weightTotal: Long): Float? {
            if (weightTotal <= 0L) return null
            val avg = (weightedSum / weightTotal.toDouble()).toFloat()
            return if (avg.isFinite()) avg.coerceIn(0f, 1f) else null
        }

        /**
         * [AI-12] Validates the 8-byte `channel_schema_sha256` prefix from `model_meta.json`
         * against the ONNX graph's input channel count (`24` for v20/v21 JVF8, `20` for legacy v18).
         *
         * Returns `null` when valid, or a descriptive error message when rejected.
         */
        internal fun validateSchemaHash(
            modelInChannels: Int,
            expectedSchemaHex: String?,
            requireHashFor24Ch: Boolean = true
        ): String? {
            val normalized = expectedSchemaHex?.trim()
            return when (modelInChannels) {
                FeatureFrame.NUM_CHANNELS -> {
                    if (normalized.isNullOrEmpty()) {
                        if (requireHashFor24Ch) {
                            "Missing 8-byte channel_schema_sha256 in model_meta.json for ${FeatureFrame.NUM_CHANNELS}-ch model (expected=$CANONICAL_SCHEMA_HASH_HEX)"
                        } else {
                            null
                        }
                    } else if (!HEX_16_REGEX.matches(normalized)) {
                        "Malformed channel_schema_sha256='$normalized' (expected $SCHEMA_HASH_HEX_LENGTH hex chars, canonical=$CANONICAL_SCHEMA_HASH_HEX)"
                    } else if (!normalized.equals(CANONICAL_SCHEMA_HASH_HEX, ignoreCase = true)) {
                        "ONNX 24-ch channel_schema_sha256 mismatch: meta=$normalized expected=$CANONICAL_SCHEMA_HASH_HEX"
                    } else {
                        null
                    }
                }
                FeatureFrame.LEGACY_V18_NUM_CHANNELS -> {
                    // Backward-compatible with legacy studio_temporal_v18.onnx (no model_meta.json / hash)
                    if (normalized.isNullOrEmpty()) {
                        null
                    } else if (!HEX_16_REGEX.matches(normalized)) {
                        "Malformed channel_schema_sha256='$normalized' for legacy 20-ch model"
                    } else if (!normalized.equals(LEGACY_V18_SCHEMA_HASH_HEX, ignoreCase = true)) {
                        "ONNX legacy 20-ch channel_schema_sha256 mismatch: meta=$normalized expected=$LEGACY_V18_SCHEMA_HASH_HEX"
                    } else {
                        null
                    }
                }
                else -> "Unsupported ONNX input channel count=$modelInChannels (expected ${FeatureFrame.NUM_CHANNELS} or ${FeatureFrame.LEGACY_V18_NUM_CHANNELS})"
            }
        }

        fun fromStream(
            stream: InputStream?,
            modelId: String = "studio_temporal_v18.onnx",
            failLoudOnError: Boolean = true,
            expectedSchemaHex: String? = null,
            requireSchemaHashForV20: Boolean = false
        ): StudioOnnxTemporalCore {
            val t0 = System.nanoTime()
            if (stream == null) {
                if (failLoudOnError) throw IllegalArgumentException("ONNX asset stream is null ($modelId)")
                return StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", 0L, "null stream"), 0)
            }
            return try {
                val bytes = stream.use { it.readBytes() }
                fromBytes(bytes, modelId, failLoudOnError, t0, expectedSchemaHex, requireSchemaHashForV20)
            } catch (e: Exception) {
                if (failLoudOnError) throw e
                val ms = (System.nanoTime() - t0) / 1_000_000L
                StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", ms, e.message), 0)
            }
        }

        /**
         * Convenience overload binding `model_meta.json` calibration metadata directly to ONNX loading.
         * Enforces 8-byte `channel_schema_sha256` verification for 24-ch v20/v21 models while keeping
         * legacy 20-ch `studio_temporal_v18.onnx` backward-compatible when no hash is present.
         */
        fun fromStreamWithMeta(
            stream: InputStream?,
            calibrationMeta: ModelCalibrationMeta?,
            modelId: String = "studio_temporal_v18.onnx",
            failLoudOnError: Boolean = true
        ): StudioOnnxTemporalCore = fromStream(
            stream = stream,
            modelId = modelId,
            failLoudOnError = failLoudOnError,
            expectedSchemaHex = calibrationMeta?.channelSchemaSha256,
            requireSchemaHashForV20 = true
        )

        fun fromBytes(
            bytes: ByteArray,
            modelId: String = "studio_temporal_v18.onnx",
            failLoudOnError: Boolean = true,
            startNs: Long = System.nanoTime(),
            expectedSchemaHex: String? = null,
            requireSchemaHashForV20: Boolean = false
        ): StudioOnnxTemporalCore {
            var session: OrtSession? = null
            return try {
                val env = OrtEnvironment.getEnvironment()
                session = OrtSession.SessionOptions().use { opts ->
                    opts.setIntraOpNumThreads(defaultIntraOpThreads())
                    opts.setInterOpNumThreads(1)
                    opts.setMemoryPatternOptimization(true)
                    opts.setCPUArenaAllocator(false) // Minimize retained native arena RAM on 3-4 GB devices
                    env.createSession(bytes, opts)
                }
                val modelInCh = (session.inputInfo["features"]?.info as? TensorInfo)?.shape?.getOrNull(2)?.toInt() ?: -1
                if (modelInCh <= 0) {
                    val err = "Missing or dynamic ONNX 'features' channel dimension ($modelInCh)"
                    runCatching { session.close() }
                    if (failLoudOnError) {
                        throw IllegalArgumentException("ONNX schema guard rejected ($modelId): $err")
                    }
                    val ms = (System.nanoTime() - startNs) / 1_000_000L
                    return StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", ms, err), 0)
                }
                val schemaErr = validateSchemaHash(
                    modelInChannels = modelInCh,
                    expectedSchemaHex = expectedSchemaHex,
                    requireHashFor24Ch = requireSchemaHashForV20 || expectedSchemaHex != null
                )
                if (schemaErr != null) {
                    runCatching { session.close() }
                    if (failLoudOnError) {
                        throw IllegalArgumentException("ONNX schema guard rejected ($modelId): $schemaErr")
                    }
                    val ms = (System.nanoTime() - startNs) / 1_000_000L
                    return StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", ms, schemaErr), 0)
                }
                val ms = (System.nanoTime() - startNs) / 1_000_000L
                val hashHex = if (modelInCh == FeatureFrame.LEGACY_V18_NUM_CHANNELS) {
                    LEGACY_V18_SCHEMA_HASH_HEX
                } else {
                    CANONICAL_SCHEMA_HASH_HEX
                }
                StudioOnnxTemporalCore(env, session, ModelLoadStatus(modelId, true, hashHex, ms, null), modelInCh)
            } catch (e: IllegalArgumentException) {
                runCatching { session?.close() }
                if (failLoudOnError) throw e
                val ms = (System.nanoTime() - startNs) / 1_000_000L
                StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", ms, e.message), 0)
            } catch (e: Exception) {
                runCatching { session?.close() }
                if (failLoudOnError) throw IllegalStateException("ONNX session init failed ($modelId): ${e.message}", e)
                val ms = (System.nanoTime() - startNs) / 1_000_000L
                StudioOnnxTemporalCore(null, null, ModelLoadStatus(modelId, false, "none", ms, e.message), 0)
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
    private val sessionLock = Any()

    @Volatile
    var isClosed: Boolean = false
        private set

    /**
     * Optional clip-level sigmoid probability emitted by 2-output Studio ONNX ensembles
     * (`clip_gate_prob`). Null when running legacy 1-output ONNX models or fallback paths.
     */
    @Volatile
    var lastGlobalGateProb: Float? = null
        private set

    /**
     * [AI-12] Verifies the 8-byte `channel_schema_sha256` hex prefix from `model_meta.json`:
     * - For 24-ch v20/v21 models: requires a valid 16-hex-char prefix matching `CANONICAL_SCHEMA_HASH_HEX`.
     * - For legacy 20-ch `studio_temporal_v18.onnx`: backward-compatible when `expectedSchemaHex` is null/blank,
     *   and otherwise requires matching `LEGACY_V18_SCHEMA_HASH_HEX`.
     */
    fun matchesSchemaHash(expectedSchemaHex: String?): Boolean {
        if (!loadStatus.loaded || isClosed) return false
        return validateSchemaHash(
            modelInChannels = inputChannels,
            expectedSchemaHex = expectedSchemaHex,
            requireHashFor24Ch = true
        ) == null
    }

    override fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> {
        lastGlobalGateProb = null
        val n = features.size
        if (n == 0) return emptyList()
        val ortEnv = env
        val ortSession = session
        if (isClosed || ortEnv == null || ortSession == null) {
            // Production fallback: delegate to deterministic fallback via LiveCausalJvx8Core(null)
            return LiveCausalJvx8Core(null, loadStatus).analyzeSequence(features)
        }

        val cIn = if (inputChannels > 0) inputChannels else FeatureFrame.NUM_CHANNELS
        val cOut = TemporalOutput.NUM_OUTPUTS
        val accum = Array(n) { FloatArray(cOut) }
        val weights = FloatArray(n)
        val maxChunkLen = min(n, DEFAULT_CHUNK_FRAMES)
        val flat = FloatArray(maxChunkLen * cIn)

        val step = DEFAULT_CHUNK_FRAMES - 2 * DEFAULT_OVERLAP_FRAMES
        var gateProbWeightedSum = 0.0
        var gateProbWeightTotal = 0L
        var start = 0
        while (start < n) {
            val end = min(n, start + DEFAULT_CHUNK_FRAMES)
            val len = end - start
            for (i in 0 until len) {
                val src = features[start + i].channels
                val copyLen = min(src.size, cIn)
                val maskLegacyCh19 = cIn == FeatureFrame.LEGACY_V18_NUM_CHANNELS && src.size >= FeatureFrame.NUM_CHANNELS
                val rowOff = i * cIn
                for (c in 0 until copyLen) {
                    // Do not leak 24-ch JVF8 ch[19] (ankleStanceWidthNorm) into legacy 20-ch opticalSubFootRopeEnergy slot.
                    val v = if (maskLegacyCh19 && c == 19) 0f else src[c]
                    flat[rowOff + c] = if (v.isFinite()) v else 0f
                }
                if (copyLen < cIn) {
                    java.util.Arrays.fill(flat, rowOff + copyLen, rowOff + cIn, 0f)
                }
            }

            val shape = longArrayOf(1L, len.toLong(), cIn.toLong())
            val closedMidRun = synchronized(sessionLock) {
                if (isClosed) {
                    true
                } else {
                    OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(flat, 0, len * cIn), shape).use { tensor ->
                        ortSession.run(mapOf("features" to tensor)).use { results ->
                            val outTensor = results[0] as OnnxTensor
                            val outShape = outTensor.info?.shape
                            require(
                                outShape != null &&
                                    outShape.size == 3 &&
                                    outShape[0] == 1L &&
                                    outShape[1] == len.toLong() &&
                                    outShape[2] == cOut.toLong()
                            ) {
                                "Unexpected ONNX output tensor shape: ${outShape?.contentToString()} (expected [1, $len, $cOut])"
                            }
                            val outBuf = outTensor.floatBuffer
                            require(outBuf != null && outBuf.remaining() >= len * cOut) {
                                "ONNX output buffer underflow: remaining=${outBuf?.remaining() ?: -1}, expected>=${len * cOut}"
                            }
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
                                var allFinite = true
                                for (k in 0 until cOut) {
                                    if (!outBuf.get(base + k).isFinite()) {
                                        allFinite = false
                                        break
                                    }
                                }
                                if (allFinite) {
                                    for (k in 0 until cOut) dst[k] += outBuf.get(base + k) * w
                                    weights[globalIdx] += w
                                }
                            }
                            if (results.size() >= 2) {
                                val gateTensor = results[1] as? OnnxTensor
                                val gateBuf = gateTensor?.floatBuffer
                                if (gateBuf != null && gateBuf.remaining() >= 1) {
                                    val gp = gateBuf.get(0)
                                    if (gp.isFinite()) {
                                        val clamped = gp.coerceIn(0f, 1f)
                                        gateProbWeightedSum += clamped.toDouble() * len.toDouble()
                                        gateProbWeightTotal += len.toLong()
                                    }
                                }
                            }
                        }
                    }
                    false
                }
            }
            if (closedMidRun) {
                return LiveCausalJvx8Core(null, loadStatus).analyzeSequence(features)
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
        lastGlobalGateProb = aggregateChunkGateProb(gateProbWeightedSum, gateProbWeightTotal)
        return outputs
    }

    override fun close() {
        synchronized(sessionLock) {
            if (isClosed) return
            isClosed = true
            runCatching { session?.close() }
        }
    }
}
