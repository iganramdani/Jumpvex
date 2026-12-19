package com.jumpropeai.ai.decoder

import com.jumpropeai.ai.signal.FeatureFrame
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** Offline AI-08 gates matching eval_holdout.py. One instance owns reusable session output.
 * Capacity is chosen once before scanning; all gate/segmentation loops allocate nothing.
 * Not thread safe. Ranges are half-open frame indexes, never timestamp lookups.
 */
class SessionConsensusGate(capacity: Int) {
    private val starts = IntArray(capacity)
    private val ends = IntArray(capacity)
    var sessionCount = 0
        private set

    fun sessionStart(index: Int): Int = starts[index]
    fun sessionEnd(index: Int): Int = ends[index]

    companion object {
        const val DEFAULT_SESSION_SPLIT_GAP_MS: Long = 1000L

        /** Both signs are supported. Strict comparisons select the earliest tied extremum, as Python does. */
        internal fun prominence(f: List<FeatureFrame>, start: Int, end: Int, channel: Int): Double {
            var minIndex = start
            var maxIndex = start
            var i = start + 1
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
            return result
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
        var start = 0
        var i = 1
        while (i <= frameCount) {
            var boundary = i == frameCount
            if (!boundary) {
                val previous = frames[i - 1].timestampMs
                val current = frames[i].timestampMs
                // Ordered comparison also avoids overflow for extreme Long timestamps.
                boundary = current <= previous ||
                    (previous <= Long.MAX_VALUE - maxGapMs && current > previous + maxGapMs)
            }
            if (boundary) {
                if (!useFeatures) append(start, i)
                else splitConfidence(frames, start, i, minPoseConf, minLowConfFrames,
                    minActivityDelta, minIdleFrames)
                start = i
            }
            i++
        }
        return sessionCount
    }

    private fun append(start: Int, end: Int) {
        if (start >= end) return
        starts[sessionCount] = start
        ends[sessionCount] = end
        sessionCount++
    }

    private fun splitConfidence(f: List<FeatureFrame>, start: Int, end: Int,
        minConf: Double, minRun: Int, delta: Double, idleRun: Int) {
        var current = start
        var i = start
        while (i < end) {
            val confidence = f[i].channels[15]
            if (confidence.isFinite() && confidence.toDouble() >= minConf) { i++; continue }
            val runStart = i++
            while (i < end) {
                val c = f[i].channels[15]
                if (c.isFinite() && c.toDouble() >= minConf) break
                i++
            }
            if (i - runStart >= minRun) {
                splitIdle(f, current, runStart, delta, idleRun)
                current = i
            }
        }
        splitIdle(f, current, end, delta, idleRun)
    }

    private fun splitIdle(f: List<FeatureFrame>, start: Int, end: Int, delta: Double, minRun: Int) {
        if (end - start < minRun) { append(start, end); return }
        var current = start
        var i = start
        while (i < end) {
            if (!idle(f, i, start, end, delta)) { i++; continue }
            val runStart = i++
            while (i < end && idle(f, i, start, end, delta)) i++
            if (i - runStart >= minRun) {
                append(current, runStart)
                current = i
            }
        }
        append(current, end)
    }

    private fun idle(f: List<FeatureFrame>, i: Int, start: Int, end: Int, threshold: Double): Boolean {
        if (audioSupport(f[i].channels)) return false
        if (end - start == 1) return 0.0 < threshold
        val d = if (i == start) delta(f[i].channels, f[i + 1].channels)
        else if (i == end - 1) delta(f[i - 1].channels, f[i].channels)
        else min(delta(f[i - 1].channels, f[i].channels), delta(f[i].channels, f[i + 1].channels))
        return d < threshold
    }

    private fun delta(a: FloatArray, b: FloatArray): Double {
        var result = 0.0
        var channel = 0
        while (channel <= 3) {
            if (!a[channel].isFinite() || !b[channel].isFinite()) return 0.0
            result = max(result, abs(a[channel].toDouble() - b[channel].toDouble()))
            channel += if (channel == 0) 2 else 1
        }
        return result
    }

    private fun audioSupport(c: FloatArray): Boolean = c[16].isFinite() && c[17].isFinite() &&
        c[16].toDouble() >= 0.60 && c[17].toDouble() >= 1.50


    /** Unlike the Python standalone helper, invalid kinematic inputs fail closed here.
     * The Python consensus wrapper already applies the same finite rejection.
     */
    // @HotPath
    fun passesKinematicJumpGate(f: List<FeatureFrame>, start: Int = 0, end: Int = f.size,
        minKinematicLift: Double = 0.020, minHipLift: Double = 0.012,
        minDistalConf: Double = 0.40): Boolean {
        if (start < 0 || end > f.size || end - start < 3) return false
        var confidence = 0.0
        var i = start
        while (i < end) {
            val c = f[i].channels
            if (!c[0].isFinite() || !c[2].isFinite() || !c[3].isFinite() || !c[15].isFinite()) return false
            confidence += c[15].toDouble()
            i++
        }
        return confidence / (end - start) >= minDistalConf &&
            prominence(f, start, end, 0) >= minHipLift &&
            max(prominence(f, start, end, 2), prominence(f, start, end, 3)) >= minKinematicLift
    }

    // @HotPath
    fun passesPeakConsensusGate(f: List<FeatureFrame>, modelScore: Double,
        start: Int = 0, end: Int = f.size, minModelScore: Double = 0.54,
        minKinematicLift: Double = 0.020, minHipLift: Double = 0.012,
        minDistalConf: Double = 0.40, minWristActivity: Double = 0.0,
        allowAudioBypass: Boolean = true): Boolean {
        if (!modelScore.isFinite() || !minWristActivity.isFinite() ||
            modelScore < minModelScore || start < 0 || end > f.size) return false
        var audio = false
        var i = start
        while (i < end) {
            val c = f[i].channels
            if (!c[0].isFinite() || !c[2].isFinite() || !c[3].isFinite() ||
                !c[15].isFinite() || !c[16].isFinite() || !c[17].isFinite()) return false
            if (minWristActivity > 0.0 && (!c[10].isFinite() || !c[11].isFinite())) return false
            if (audioSupport(c)) audio = true
            i++
        }
        if (!passesKinematicJumpGate(f, start, end, minKinematicLift, minHipLift, minDistalConf)) return false
        if (allowAudioBypass && audio) return true
        if (min(prominence(f, start, end, 2), prominence(f, start, end, 3)) < minKinematicLift * 0.55) return false
        if (minWristActivity > 0.0 &&
            max(prominence(f, start, end, 10), prominence(f, start, end, 11)) < minWristActivity) return false
        return true
    }
}
