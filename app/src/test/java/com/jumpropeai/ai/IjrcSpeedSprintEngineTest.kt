package com.jumpropeai.ai

import com.jumpropeai.ai.pose.PoseStrideInterpolator
import com.jumpropeai.audio.FluxSample
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

/**
 * Unit tests for [IjrcSpeedSprintEngine] Visual-Cadence Adaptive Refractory + Peak-Priority NMS:
 * 1. Ultra-fast 466 SPM sprints (~129 ms/step) do not clip against a hardcoded 127 ms audio wall.
 * 2. Moderate 363 SPM sprints (~165 ms/step) with weaker 140 ms MID-band echoes lock onto the
 *    stronger true rope slaps without greedy phase-drift overcounting.
 * 3. 2:1 Strided + interpolated pose tracks preserve IJRC step count accuracy.
 */
class IjrcSpeedSprintEngineTest {

    private fun buildSyntheticSprintPoses(
        durationMs: Long,
        sprintStartMs: Long,
        sprintEndMs: Long,
        stepPeriodMs: Double,
        fps: Int = 30
    ): List<PoseFrame> {
        val poses = ArrayList<PoseFrame>()
        val dtMs = 1000.0 / fps
        val fullCycleSec = (stepPeriodMs * 2.0) / 1000.0
        var t = 0.0
        while (t <= durationMs) {
            val ts = t.toLong()
            val active = ts in sprintStartMs..sprintEndMs
            val phase = if (active) {
                sin(2.0 * PI * ((ts - sprintStartMs) / 1000.0) / fullCycleSec).toFloat()
            } else {
                0f
            }
            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            map[BodyLandmark.LEFT_SHOULDER] = LandmarkPoint(410f, 420f, 0.98f)
            map[BodyLandmark.RIGHT_SHOULDER] = LandmarkPoint(420f, 425f, 0.95f)
            map[BodyLandmark.LEFT_HIP] = LandmarkPoint(340f, 560f, 0.98f)
            map[BodyLandmark.RIGHT_HIP] = LandmarkPoint(350f, 565f, 0.95f)
            map[BodyLandmark.LEFT_KNEE] = LandmarkPoint(370f + 16f * phase, 740f + 36f * phase, 0.96f)
            map[BodyLandmark.RIGHT_KNEE] = LandmarkPoint(370f - 16f * phase, 740f - 36f * phase, 0.96f)
            map[BodyLandmark.LEFT_ANKLE] = LandmarkPoint(355f, 920f + 26f * phase, 0.94f)
            map[BodyLandmark.RIGHT_ANKLE] = LandmarkPoint(355f, 920f - 26f * phase, 0.94f)
            poses.add(PoseFrame(map, ts, 720, 1280, false))
            t += dtMs
        }
        return poses
    }

    private fun buildSyntheticAudio200Hz(
        durationMs: Long,
        sprintStartMs: Long,
        sprintEndMs: Long,
        stepPeriodMs: Double,
        useMidBand: Boolean,
        injectEchoDelayMs: Long = 0L
    ): List<FluxSample> {
        val n = (durationMs / 5L).toInt()
        val wide = FloatArray(n) { 0.08f }
        val mid = FloatArray(n) { 0.08f }
        var stepT = sprintStartMs.toDouble()
        while (stepT <= sprintEndMs) {
            val idx = (stepT / 5.0).toInt().coerceIn(1, n - 2)
            if (useMidBand) {
                mid[idx] = 2.8f
                mid[idx - 1] = 1.1f
                mid[idx + 1] = 1.1f
                if (injectEchoDelayMs > 0L) {
                    val eIdx = ((stepT + injectEchoDelayMs) / 5.0).toInt().coerceIn(1, n - 2)
                    if (mid[eIdx] < 1.2f) {
                        mid[eIdx] = 1.15f
                        mid[eIdx - 1] = 0.55f
                        mid[eIdx + 1] = 0.55f
                    }
                }
            } else {
                wide[idx] = 2.8f
                wide[idx - 1] = 1.1f
                wide[idx + 1] = 1.1f
            }
            stepT += stepPeriodMs
        }
        return List(n) { i ->
            FluxSample(
                timestampMs = i * 5L,
                bass = 0.05f,
                mid = mid[i],
                high1 = wide[i] * 0.6f,
                high2 = wide[i] * 0.8f,
                wideHigh = wide[i],
                tonalBuzzer = 0.05f
            )
        }
    }

    @Test
    fun countsUltraFast466SpmSprintWithout127msRefractoryClipping() {
        val poses = buildSyntheticSprintPoses(
            durationMs = 14_000L,
            sprintStartMs = 2_000L,
            sprintEndMs = 12_175L,
            stepPeriodMs = 128.8
        )
        val audio = buildSyntheticAudio200Hz(
            durationMs = 14_000L,
            sprintStartMs = 2_000L,
            sprintEndMs = 12_175L,
            stepPeriodMs = 128.8,
            useMidBand = false
        )
        // Expected true steps: floor((12175 - 2000) / 128.8) + 1 = 80
        val summary = IjrcSpeedSprintEngine().analyzeOfflineSession(poses, audio, forceCompetitionMode = true)
        assertTrue(
            "Expected 78..81 steps for 466 SPM sprint, got ${summary.totalAlternatingSteps}",
            summary.totalAlternatingSteps in 78..81
        )
    }

    @Test
    fun peakPriorityNmsPreventsMidBandEchoOvercountingAt363Spm() {
        val poses = buildSyntheticSprintPoses(
            durationMs = 20_000L,
            sprintStartMs = 2_500L,
            sprintEndMs = 18_175L,
            stepPeriodMs = 165.0
        )
        // Inject weaker secondary echo 135 ms after every true 165 ms rope impact
        val audio = buildSyntheticAudio200Hz(
            durationMs = 20_000L,
            sprintStartMs = 2_500L,
            sprintEndMs = 18_175L,
            stepPeriodMs = 165.0,
            useMidBand = true,
            injectEchoDelayMs = 135L
        )
        // Expected true steps: floor((18175 - 2500) / 165.0) + 1 = 96
        val summary = IjrcSpeedSprintEngine().analyzeOfflineSession(poses, audio, forceCompetitionMode = true)
        assertTrue(
            "Expected 93..98 steps without echo overcount, got ${summary.totalAlternatingSteps}",
            summary.totalAlternatingSteps in 93..98
        )
    }

    @Test
    fun strided2xPosePreserves466SpmAccuracy() {
        val fullPoses = buildSyntheticSprintPoses(
            durationMs = 14_000L,
            sprintStartMs = 2_000L,
            sprintEndMs = 12_175L,
            stepPeriodMs = 128.8
        )
        val stridedPoses = fullPoses.indices.map { i ->
            if (i == 0 || i == fullPoses.lastIndex || i % 2 == 0) fullPoses[i]
            else PoseStrideInterpolator.interpolate(fullPoses[i - 1], fullPoses[i + 1], fullPoses[i].timestampMs)
        }
        val audio = buildSyntheticAudio200Hz(
            durationMs = 14_000L,
            sprintStartMs = 2_000L,
            sprintEndMs = 12_175L,
            stepPeriodMs = 128.8,
            useMidBand = false
        )
        val fullSum = IjrcSpeedSprintEngine().analyzeOfflineSession(fullPoses, audio, forceCompetitionMode = true)
        val stridedSum = IjrcSpeedSprintEngine().analyzeOfflineSession(stridedPoses, audio, forceCompetitionMode = true)
        assertTrue(
            "Strided 2x count (${stridedSum.totalAlternatingSteps}) should match full 30 FPS (${fullSum.totalAlternatingSteps}) within 2 steps",
            abs(fullSum.totalAlternatingSteps - stridedSum.totalAlternatingSteps) <= 2
        )
    }
}
