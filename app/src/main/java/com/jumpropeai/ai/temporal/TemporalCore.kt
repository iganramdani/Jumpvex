package com.jumpropeai.ai.temporal

import com.jumpropeai.ai.signal.FeatureFrame

/**
 * Unified per-frame neural output emitted by both Live (`JVX8`) and Studio (`ONNX`) temporal cores.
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
            return TemporalOutput(
                timestampMs = timestampMs,
                pJump = sigmoid(raw.getOrElse(0) { 0f }),
                pLeftStep = sigmoid(raw.getOrElse(1) { 0f }),
                pRightStep = sigmoid(raw.getOrElse(2) { 0f }),
                pActive = sigmoid(raw.getOrElse(3) { 0f }),
                pTrip = sigmoid(raw.getOrElse(4) { 0f }),
                armLogits = FloatArray(4) { raw.getOrElse(5 + it) { 0f } },
                legLogits = FloatArray(7) { raw.getOrElse(9 + it) { 0f } },
                ropeMultLogits = FloatArray(3) { raw.getOrElse(16 + it) { 0f } },
                isDegradedFallback = isDegraded
            )
        }

        private fun sigmoid(x: Float): Float {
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
