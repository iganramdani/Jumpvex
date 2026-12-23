package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/** Offline AI-08 gates matching eval_holdout.py, backed by Rust SSoT (with Zero-GC JVM fallback).
 * Capacity is chosen once before scanning; all gate/segmentation loops allocate nothing.
 * Not thread safe. Ranges are half-open frame indexes, never timestamp lookups.
 */
class SessionConsensusGate(capacity: Int) {
    private val starts = IntArray(capacity)
    private val ends = IntArray(capacity)
    private val bufCapacity = max(1, capacity)
    private val tsDirect: ByteBuffer =
        ByteBuffer.allocateDirect(bufCapacity * 8).order(ByteOrder.LITTLE_ENDIAN)
    private var feat8Direct: ByteBuffer =
        ByteBuffer.allocateDirect(bufCapacity * JumpvexNativeBridge.CONSENSUS_FEAT8_STRIDE * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
    private val outRangesDirect: ByteBuffer =
        ByteBuffer.allocateDirect(bufCapacity * 8).order(ByteOrder.LITTLE_ENDIAN)
    private val splitParamsDirect: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.CONSENSUS_SPLIT_PARAMS_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
    private val peakParamsDirect: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.CONSENSUS_PEAK_PARAMS_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)

    var sessionCount = 0
        private set

    fun sessionStart(index: Int): Int = starts[index]
    fun sessionEnd(index: Int): Int = ends[index]

    companion object {
        const val DEFAULT_SESSION_SPLIT_GAP_MS: Long = 1000L

        /** Both signs are supported. Strict comparisons select the earliest tied extremum, as Python does. */
        internal fun prominence(f: List<FeatureFrame>, start: Int, end: Int, channel: Int): Double {
            if (start < 0 || start >= end || end > f.size) return 0.0
            var i = start
            while (i < end) {
                if (!f[i].channels[channel].isFinite()) return 0.0
                i++
            }
            var minIndex = start
            var maxIndex = start
            i = start + 1
            while (i < end) {
                if (f[i].channels[channel] < f[minIndex].channels[channel]) minIndex = i
                if (f[i].channels[channel] > f[maxIndex].channels[channel]) maxIndex = i
                i++
            }
            var result = 0.0
            var kind = 0
            while (kind < 2) {
                val index = if (kind == 0) minIndex else maxIndex
                var left = if (kind == 0) Double.NEGATIVE_INFINITY else Double.POSITIVE_INFINITY
                var right = left
                if (index > start && index < end - 1) {
                    i = start
                    while (i < end) {
                        val v = f[i].channels[channel].toDouble()
                        if (i < index) left = if (kind == 0) max(left, v) else min(left, v)
                        if (i > index) right = if (kind == 0) max(right, v) else min(right, v)
                        i++
                    }
                    val value = f[index].channels[channel].toDouble()
                    val p = if (kind == 0) min(left - value, right - value) else min(value - left, value - right)
                    result = max(result, p)
                }
                kind++
            }
            return if (result.isFinite()) result else 0.0
        }
    }

    private fun ensureFeat8Capacity(framesNeeded: Int) {
        val reqBytes = framesNeeded.toLong() * JumpvexNativeBridge.CONSENSUS_FEAT8_STRIDE.toLong() * 4L
        if (feat8Direct.capacity().toLong() < reqBytes) {
            feat8Direct = ByteBuffer.allocateDirect(reqBytes.toInt()).order(ByteOrder.LITTLE_ENDIAN)
        }
    }

    /** Packs FeatureFrame slice [start, start + count) into zero-based feat8 layout [ch0, ch2, ch3, ch10, ch11, ch15, ch16, ch17]. */
    private fun packFeat8(frames: List<FeatureFrame>, start: Int, count: Int) {
        ensureFeat8Capacity(count)
        var i = 0
        while (i < count) {
            val c = frames[start + i].channels
            val base = i * JumpvexNativeBridge.CONSENSUS_FEAT8_STRIDE * 4
            feat8Direct.putFloat(base, c[0])
            feat8Direct.putFloat(base + 4, c[2])
            feat8Direct.putFloat(base + 8, c[3])
            feat8Direct.putFloat(base + 12, c[10])
            feat8Direct.putFloat(base + 16, c[11])
            feat8Direct.putFloat(base + 20, c[15])
            feat8Direct.putFloat(base + 24, c[16])
            feat8Direct.putFloat(base + 28, c[17])
            i++
        }
    }

    // @HotPath
    fun splitSessions(
        frames: List<FeatureFrame>,
        frameCount: Int = frames.size,
        maxGapMs: Long = DEFAULT_SESSION_SPLIT_GAP_MS,
        useFeatures: Boolean = true,
        minPoseConf: Double = 0.30,
        minLowConfFrames: Int = 15,
        minActivityDelta: Double = 0.008,
        minIdleFrames: Int = 30
    ): Int {
        require(maxGapMs > 0L && minLowConfFrames > 0 && minIdleFrames > 0)
        require(frameCount >= 0 && frameCount <= frames.size && frameCount <= starts.size)
        sessionCount = 0
        if (frameCount == 0) return 0

        var i = 0
        while (i < frameCount) {
            tsDirect.putLong(i * 8, frames[i].timestampMs)
            i++
        }
        if (useFeatures) {
            packFeat8(frames, 0, frameCount)
        }
        splitParamsDirect.putLong(0, maxGapMs)
        splitParamsDirect.putDouble(8, minPoseConf)
        splitParamsDirect.putDouble(16, minActivityDelta)
        splitParamsDirect.putInt(24, minLowConfFrames)
        splitParamsDirect.putInt(28, minIdleFrames)
        splitParamsDirect.putInt(32, if (useFeatures) 1 else 0)
        splitParamsDirect.putInt(36, 0)

        val cnt = JumpvexNativeBridge.sessionConsensusSplitDirect(
            tsDirect,
            feat8Direct,
            frameCount,
            splitParamsDirect,
            outRangesDirect
        )
        if (cnt <= 0) {
            sessionCount = 0
            return 0
        }
        val lim = min(cnt, starts.size)
        var k = 0
        while (k < lim) {
            starts[k] = outRangesDirect.getInt(k * 8)
            ends[k] = outRangesDirect.getInt(k * 8 + 4)
            k++
        }
        sessionCount = lim
        return sessionCount
    }

    /** Unlike the Python standalone helper, invalid kinematic inputs fail closed here.
     * The Python consensus wrapper already applies the same finite rejection.
     */
    // @HotPath
    fun passesKinematicJumpGate(
        f: List<FeatureFrame>,
        start: Int = 0,
        end: Int = f.size,
        minKinematicLift: Double = 0.020,
        minHipLift: Double = 0.012,
        minDistalConf: Double = 0.40
    ): Boolean {
        if (start < 0 || end > f.size || end - start < 3) return false
        val windowLen = end - start
        packFeat8(f, start, windowLen)
        peakParamsDirect.putDouble(0, 1.0)
        peakParamsDirect.putDouble(8, 0.0)
        peakParamsDirect.putDouble(16, minKinematicLift)
        peakParamsDirect.putDouble(24, minHipLift)
        peakParamsDirect.putDouble(32, minDistalConf)
        peakParamsDirect.putDouble(40, 0.0)
        peakParamsDirect.putInt(48, 2)
        peakParamsDirect.putInt(52, 0)
        return JumpvexNativeBridge.sessionConsensusEvalPeakDirect(
            feat8Direct,
            windowLen,
            peakParamsDirect
        ) == 1
    }

    // @HotPath
    fun passesPeakConsensusGate(
        f: List<FeatureFrame>,
        modelScore: Double,
        start: Int = 0,
        end: Int = f.size,
        minModelScore: Double = 0.54,
        minKinematicLift: Double = 0.020,
        minHipLift: Double = 0.012,
        minDistalConf: Double = 0.40,
        minWristActivity: Double = 0.0,
        allowAudioBypass: Boolean = true
    ): Boolean {
        if (start < 0 || end > f.size || end - start < 3) return false
        val windowLen = end - start
        packFeat8(f, start, windowLen)
        peakParamsDirect.putDouble(0, modelScore)
        peakParamsDirect.putDouble(8, minModelScore)
        peakParamsDirect.putDouble(16, minKinematicLift)
        peakParamsDirect.putDouble(24, minHipLift)
        peakParamsDirect.putDouble(32, minDistalConf)
        peakParamsDirect.putDouble(40, minWristActivity)
        peakParamsDirect.putInt(48, if (allowAudioBypass) 1 else 0)
        peakParamsDirect.putInt(52, 0)
        return JumpvexNativeBridge.sessionConsensusEvalPeakDirect(
            feat8Direct,
            windowLen,
            peakParamsDirect
        ) == 1
    }
}
