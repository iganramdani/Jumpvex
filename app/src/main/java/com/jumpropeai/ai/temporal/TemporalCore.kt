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
