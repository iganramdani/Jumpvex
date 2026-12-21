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
    val channelSchemaSha256: String? = null,
    val minWristActivity: Float = 0.0f,
    val shuffleVetoScoreThreshold: Float = 5.5f,
    val shuffleVetoMinRatio: Float = 0.35f,
    val miniVarEnabled: Boolean = true,
    val miniVarRopelessVetoThreshold: Float = 0.18f,
    val miniVarMinEyeScaleConfidence: Float = 0.35f,
    val miniVarMaxEarsForVeto: Float = 0.35f,
    val miniVarStrongEyesOverrideThreshold: Float = 0.12f,
    val miniVarStrongEyesOverrideMinScale: Float = 0.40f,
    val studioGlobalGateThreshold: Float = 0.50f,
    val miniVarStrongEyesPositiveShield: Float = 0.85f,
    val miniVarStrongEyesPositiveShieldMinScale: Float = 0.50f,
    val miniVarStrongEyesPositiveShieldMinGate: Float = 0.30f,
    val minKinematicLift: Float = 0.012f,
    val minHipLift: Float = 0.012f,
    val minDistalConf: Float = 0.30f
) {
    companion object {
        private val FLOAT_REGEX = Regex("\"([a-zA-Z0-9_]+)\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)(?=[\\s,}\\]]|\$)")
        private val STRING_REGEX = Regex("\"([a-zA-Z0-9_]+)\"\\s*:\\s*\"([^\"]*)\"")
        private val BOOL_REGEX = Regex("\"([a-zA-Z0-9_]+)\"\\s*:\\s*(true|false)")

        /**
         * Strips nested `{...}` / `[...]` values from a JSON object so top-level keys cannot be
         * silently overwritten by identically named keys inside nested diagnostic blocks.
         */
        private fun extractTopLevelJsonSlice(json: String): String {
            val sb = StringBuilder(json.length)
            var depth = 0
            var inString = false
            var escaped = false
            for (i in json.indices) {
                val c = json[i]
                if (inString) {
                    if (depth == 1) sb.append(c)
                    if (escaped) {
                        escaped = false
                    } else if (c == '\\') {
                        escaped = true
                    } else if (c == '"') {
                        inString = false
                    }
                    continue
                }
                when (c) {
                    '"' -> {
                        inString = true
                        if (depth == 1) sb.append(c)
                    }
                    '{', '[' -> {
                        depth++
                        if (depth == 1) sb.append(c)
                    }
                    '}', ']' -> {
                        if (depth == 1) sb.append(c)
                        if (depth > 0) depth--
                    }
                    else -> {
                        if (depth == 1) sb.append(c)
                    }
                }
            }
            return if (sb.isNotEmpty()) sb.toString() else json
        }

        fun fromStream(stream: InputStream?): ModelCalibrationMeta {
            if (stream == null) return ModelCalibrationMeta()
            val text = runCatching { stream.bufferedReader(Charsets.UTF_8).use { it.readText() } }
                .getOrNull() ?: return ModelCalibrationMeta()
            return fromJson(text)
        }

        fun fromJson(json: String): ModelCalibrationMeta {
            val topLevel = extractTopLevelJsonSlice(json)
            val floats = HashMap<String, Float>()
            for (m in FLOAT_REGEX.findAll(topLevel)) {
                val v = m.groupValues[2].toFloatOrNull()
                if (v != null && v.isFinite()) floats[m.groupValues[1]] = v
            }
            val strings = HashMap<String, String>()
            for (m in STRING_REGEX.findAll(topLevel)) {
                strings[m.groupValues[1]] = m.groupValues[2]
            }
            val bools = HashMap<String, Boolean>()
            for (m in BOOL_REGEX.findAll(topLevel)) {
                bools[m.groupValues[1]] = m.groupValues[2] == "true"
            }
            val thresh = (floats["threshold"] ?: floats["best_threshold"] ?: 0.54f).coerceIn(0.20f, 0.85f)
            val actW = (floats["active_weight"] ?: floats["p_active_weight"] ?: 0.65f).coerceIn(0.0f, 1.0f)
            val refrac = (floats["min_refractory_ms"] ?: 100f).toLong().coerceIn(100L, 400L)
            val ver = strings["model_version"] ?: strings["version"] ?: "v20"
            val schemaHash = strings["channel_schema_sha256"]?.trim()?.takeIf { it.isNotBlank() }
            val minWrist = (floats["min_wrist_activity"] ?: 0.0f).coerceIn(0.0f, 5.0f)
            val shufThr = (floats["shuffle_veto_score_threshold"] ?: 5.5f).coerceIn(1.0f, 20.0f)
            val shufRatio = (floats["shuffle_veto_min_ratio"] ?: 0.35f).coerceIn(0.05f, 1.0f)
            val mvEnabled = bools["mini_var_enabled"] ?: true
            val mvVetoThr = (floats["mini_var_ropeless_veto_threshold"] ?: 0.18f).coerceIn(0.05f, 0.45f)
            val mvMinEyeScale = (floats["mini_var_min_eye_scale_confidence"] ?: 0.35f).coerceIn(0.05f, 0.95f)
            val mvMaxEars = (floats["mini_var_max_ears_for_veto"] ?: 0.35f).coerceIn(0.05f, 0.90f)
            val mvStrongEyesThr = (floats["mini_var_strong_eyes_override_threshold"] ?: 0.12f).coerceIn(0.02f, 0.25f)
            val mvStrongEyesScale = (floats["mini_var_strong_eyes_override_min_scale"] ?: 0.40f).coerceIn(0.15f, 0.95f)
            val studioGateThr = (floats["studio_global_gate_threshold"] ?: 0.50f).coerceIn(0.10f, 0.85f)
            val mvPosShield = (floats["mini_var_strong_eyes_positive_shield"] ?: 0.85f).coerceIn(0.50f, 1.01f)
            val mvPosShieldScale = (floats["mini_var_strong_eyes_positive_shield_min_scale"] ?: 0.50f).coerceIn(0.10f, 1.0f)
            val mvPosShieldGate = (floats["mini_var_strong_eyes_positive_shield_min_gate"] ?: 0.30f).coerceIn(0.0f, 0.90f)
            val minKinLift = (floats["min_kinematic_lift"] ?: 0.012f).coerceIn(0.002f, 0.15f)
            val minHipL = (floats["min_hip_lift"] ?: 0.012f).coerceIn(0.002f, 0.15f)
            val minDistC = (floats["min_distal_conf"] ?: 0.30f).coerceIn(0.10f, 0.90f)
            return ModelCalibrationMeta(
                threshold = thresh,
                activeWeight = actW,
                minRefractoryMs = refrac,
                modelVersion = ver,
                channelSchemaSha256 = schemaHash,
                minWristActivity = minWrist,
                shuffleVetoScoreThreshold = shufThr,
                shuffleVetoMinRatio = shufRatio,
                miniVarEnabled = mvEnabled,
                miniVarRopelessVetoThreshold = mvVetoThr,
                miniVarMinEyeScaleConfidence = mvMinEyeScale,
                miniVarMaxEarsForVeto = mvMaxEars,
                miniVarStrongEyesOverrideThreshold = mvStrongEyesThr,
                miniVarStrongEyesOverrideMinScale = mvStrongEyesScale,
                studioGlobalGateThreshold = studioGateThr,
                miniVarStrongEyesPositiveShield = mvPosShield,
                miniVarStrongEyesPositiveShieldMinScale = mvPosShieldScale,
                miniVarStrongEyesPositiveShieldMinGate = mvPosShieldGate,
                minKinematicLift = minKinLift,
                minHipLift = minHipL,
                minDistalConf = minDistC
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
        var lastError: Throwable? = null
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
            lastError = e
            null
        } catch (e: java.io.FileNotFoundException) {
            lastError = e
            null
        } catch (e: Exception) {
            if (failLoudOnError) throw IllegalArgumentException("Failed to load live_causal_v22.jvxmodel: ${e.message}", e)
            lastError = e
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
            lastError = e
            null
        } catch (e: java.io.FileNotFoundException) {
            lastError = e
            null
        } catch (e: Exception) {
            if (failLoudOnError) throw IllegalArgumentException("Failed to load live_causal_v20.jvxmodel: ${e.message}", e)
            lastError = e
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
            lastError = e
            null
        } catch (e: java.io.FileNotFoundException) {
            lastError = e
            null
        } catch (e: Exception) {
            if (failLoudOnError) throw IllegalArgumentException("Failed to load live_causal_v18.jvxmodel: ${e.message}", e)
            lastError = e
            null
        }
        if (jvx8 != null && jvx8.loadStatus.loaded) return jvx8

        if (failLoudOnError) {
            throw IllegalArgumentException(
                "No valid live temporal model found (v22/v20/v18): ${lastError?.message ?: "assets missing"}",
                lastError
            )
        }
        return LiveCausalJvx9Core.fromBytes(ByteArray(0), failLoudOnError = false)
    }
}
