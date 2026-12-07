package com.jumpropeai.ai

import com.jumpropeai.ai.decoder.SessionMode
import com.jumpropeai.ai.pose.ExecutionTier
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.*
import org.junit.Assert.*
import org.junit.Test

class StudioSessionInferenceTest {
    private class RecordingCore : TemporalCore {
        override val loadStatus = ModelLoadStatus("test", true, "", 0)
        val lengths = mutableListOf<Int>()
        var history = 0
        val initialHistory = mutableListOf<Int>()
        override fun reset() { history = 0 }
        override fun step(feature: FeatureFrame): TemporalOutput? = null
        override fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> {
            lengths.add(features.size)
            initialHistory.add(history)
            history += features.size
            return features.map { TemporalOutput.fromRawOutputs(it.timestampMs, FloatArray(19) { -16f }) }
        }
        override fun close() {}
    }

    private fun features() = List(8) { i ->
        val ts = if (i < 4) i * 33L else 2000L + (i - 4) * 33L
        val channels = FloatArray(20)
        channels[15] = .9f
        FeatureFrame(ts, channels, 100f, 100f, .9f, false, false)
    }

    @Test fun consensusResetsInferenceAtGapAndBaselineKeepsWholeSequence() {
        val frames = features()
        val poses = frames.map { PoseFrame(emptyMap(), it.timestampMs, 720, 1280, false) }
        for (enabled in listOf(false, true)) {
            val core = RecordingCore()
            val session = AiEngineSession(ExecutionTier.STUDIO_MAX_ACCURACY,
                SessionMode.AUTO, core, enabled)
            session.analyzeStudioSequence(poses, frames)
            assertEquals(if (enabled) listOf(4, 4) else listOf(8), core.lengths)
            assertTrue(core.initialHistory.all { it == 0 })
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun timestampDriftFailsBeforeInference() {
        val frames = features()
        val poses = frames.map { PoseFrame(emptyMap(), it.timestampMs + 1, 720, 1280, false) }
        AiEngineSession(ExecutionTier.STUDIO_MAX_ACCURACY, SessionMode.AUTO,
            RecordingCore()).analyzeStudioSequence(poses, frames)
    }
}
