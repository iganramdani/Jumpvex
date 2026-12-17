package com.jumpropeai.ai.temporal

import com.jumpropeai.ai.signal.FeatureFrame
import java.io.InputStream

/**
 * Unified per-frame neural output emitted by both Live (`JVX9`/`JVX8`) and Studio (`ONNX`) temporal cores.
 *
 * Total 19 outputs:
 * - 5 event probabilities: `pJump`, `pLeftStep`, `pRightStep`, `pActive`, `pTrip`
 * - 4 arm topology logits: `[OPEN, CRISS_CROSS, RESERVED, SIDE_SWING]` (index 2 folded into `CRISS_CROSS`)
 * - 7 leg/foot pattern logits: `[REGULAR, BOXER, HIGH_KNEES, HEEL_TOE, SKIERS, TOAD, SHUFFLE]`
 * - 3 rope multiplicity logits: `[SINGLE, DOUBLE, TRIPLE]`
 */
data class TemporalOutput(
    val timestampMs: Long,
    val pJump: Float,
    val pLeftStep: Float,
    val pRightStep: Float,
    val pActive: Float,
    val pTrip: Float,
    val armLogits: FloatArray,
    val legLogits: FloatArray,
    val ropeMultLogits: FloatArray,
    val isDegradedFallback: Boolean = false
) {
    companion object {
        const val NUM_OUTPUTS = 19

        fun fromRawOutputs(timestampMs: Long, raw: FloatArray, isDegraded: Boolean = false): TemporalOutput {
            return fromRawOutputsInto(
                timestampMs, raw, FloatArray(4), FloatArray(7), FloatArray(3), isDegraded
            )
        }

        /** Zero-GC hot-path variant writing logits into caller-owned pre-allocated arrays. */
        fun fromRawOutputsInto(
            timestampMs: Long,
            raw: FloatArray,
            outArm: FloatArray,
            outLeg: FloatArray,
            outRope: FloatArray,
            isDegraded: Boolean = false
        ): TemporalOutput {
            for (i in 0 until minOf(4, outArm.size)) outArm[i] = if (5 + i < raw.size) raw[5 + i] else 0f
            for (i in 0 until minOf(7, outLeg.size)) outLeg[i] = if (9 + i < raw.size) raw[9 + i] else 0f
            for (i in 0 until minOf(3, outRope.size)) outRope[i] = if (16 + i < raw.size) raw[16 + i] else 0f
            return TemporalOutput(
                timestampMs = timestampMs,
                pJump = sigmoid(if (raw.isNotEmpty()) raw[0] else 0f),
                pLeftStep = sigmoid(if (raw.size > 1) raw[1] else 0f),
                pRightStep = sigmoid(if (raw.size > 2) raw[2] else 0f),
                pActive = sigmoid(if (raw.size > 3) raw[3] else 0f),
                pTrip = sigmoid(if (raw.size > 4) raw[4] else 0f),
                armLogits = outArm,
                legLogits = outLeg,
                ropeMultLogits = outRope,
                isDegradedFallback = isDegraded
            )
        }

        private fun sigmoid(x: Float): Float {
            if (!x.isFinite()) {
                return when {
                    x.isNaN() -> 0.5f
                    x < 0f -> 0f
                    else -> 1f
                }
            }
            val c = x.coerceIn(-16f, 16f)
            return (1.0 / (1.0 + kotlin.math.exp(-c.toDouble()))).toFloat()
        }
    }
}

data class ModelLoadStatus(
    val modelId: String,
    val loaded: Boolean,
    val schemaHashHex: String,
    val loadMs: Long,
    val errorReason: String? = null
)

/**
 * Split streaming/batch temporal inference contract.
 * - Live Camera calls `step(feature)` causally frame-by-frame (`< 100 µs/frame`).
 * - Video Studio calls `analyzeSequence(features)` in 30s chunked bidirectional windows.
 */
interface TemporalCore : AutoCloseable {
    val loadStatus: ModelLoadStatus
    fun reset()
    fun step(feature: FeatureFrame): TemporalOutput?
    fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput>
}

/**
 * Dynamic calibration metadata exported by `calibrate_ai08.py` (`models/model_meta.json`).
 * Keeps threshold, active-session weight, and physical refractory floor decoupled from Kotlin builds.
 */
data class ModelCalibrationMeta(
    val threshold: Float = 0.54f,
    val activeWeight: Float = 0.65f,
    val minRefractoryMs: Long = 100L,
    val modelVersion: String = "v18",
    val channelSchemaSha256: String? = null
) {
    companion object {
        private val FLOAT_REGEX = Regex("\"([a-zA-Z0-9_]+)\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)")
        private val STRING_REGEX = Regex("\"([a-zA-Z0-9_]+)\"\\s*:\\s*\"([^\"]*)\"")

        fun fromStream(stream: InputStream?): ModelCalibrationMeta {
            if (stream == null) return ModelCalibrationMeta()
            val text = runCatching { stream.bufferedReader(Charsets.UTF_8).use { it.readText() } }
                .getOrNull() ?: return ModelCalibrationMeta()
            return fromJson(text)
        }

        fun fromJson(json: String): ModelCalibrationMeta {
            val floats = HashMap<String, Float>()
            for (m in FLOAT_REGEX.findAll(json)) {
                val v = m.groupValues[2].toFloatOrNull()
                if (v != null && v.isFinite()) floats[m.groupValues[1]] = v
            }
            val strings = HashMap<String, String>()
            for (m in STRING_REGEX.findAll(json)) {
                strings[m.groupValues[1]] = m.groupValues[2]
            }
            val thresh = (floats["threshold"] ?: floats["best_threshold"] ?: 0.54f).coerceIn(0.20f, 0.85f)
            val actW = (floats["active_weight"] ?: floats["p_active_weight"] ?: 0.65f).coerceIn(0.0f, 1.0f)
            val refrac = (floats["min_refractory_ms"] ?: 100f).toLong().coerceIn(100L, 400L)
            val ver = strings["model_version"] ?: strings["version"] ?: "v20"
            val schemaHash = strings["channel_schema_sha256"]?.trim()?.takeIf { it.isNotBlank() }
            return ModelCalibrationMeta(
                threshold = thresh,
                activeWeight = actW,
                minRefractoryMs = refrac,
                modelVersion = ver,
                channelSchemaSha256 = schemaHash
            )
        }
    }
}

/**
 * Unified Live temporal model loader: prefers JVX9 (`live_causal_v20.jvxmodel`) with clean
 * fallback to JVX8 (`live_causal_v18.jvxmodel`) and deterministic degraded fallback.
 */
object LiveTemporalLoader {
    fun loadBestLiveCore(
        openAsset: (String) -> InputStream?,
        failLoudOnError: Boolean = false
    ): TemporalCore {
        val jvx10 = try {
            openAsset("models/live_causal_v22.jvxmodel")?.use { stream ->
                LiveCausalJvx10Core.fromStream(
                    stream = stream,
                    modelId = "live_causal_v22.jvxmodel",
                    failLoudOnError = failLoudOnError
                )
            }
        } catch (e: IllegalArgumentException) {
            if (failLoudOnError) throw e
            null
        } catch (_: Exception) {
            null
        }
        if (jvx10 != null && jvx10.loadStatus.loaded) return jvx10

        val jvx9 = try {
            openAsset("models/live_causal_v20.jvxmodel")?.use { stream ->
                LiveCausalJvx9Core.fromStream(
                    stream = stream,
                    modelId = "live_causal_v20.jvxmodel",
                    failLoudOnError = failLoudOnError
                )
            }
        } catch (e: IllegalArgumentException) {
            if (failLoudOnError) throw e
            null
        } catch (_: Exception) {
            null
        }
        if (jvx9 != null && jvx9.loadStatus.loaded) return jvx9

        val jvx8 = try {
            openAsset("models/live_causal_v18.jvxmodel")?.use { stream ->
                LiveCausalJvx8Core.fromStream(
                    stream = stream,
                    modelId = "live_causal_v18.jvxmodel",
                    failLoudOnError = failLoudOnError
                )
            }
        } catch (e: IllegalArgumentException) {
            if (failLoudOnError) throw e
            null
        } catch (_: Exception) {
            null
        }
        if (jvx8 != null && jvx8.loadStatus.loaded) return jvx8

        return LiveCausalJvx9Core.fromBytes(ByteArray(0), failLoudOnError = false)
    }
}
