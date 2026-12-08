package com.jumpropeai.ai

import com.jumpropeai.ai.decoder.SessionConsensusGate
import com.jumpropeai.ai.decoder.SessionMode
import com.jumpropeai.ai.pose.ExecutionTier
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.KinematicSignalExtractor
import com.jumpropeai.ai.temporal.ModelLoadStatus
import com.jumpropeai.ai.temporal.TemporalCore
import com.jumpropeai.ai.temporal.TemporalOutput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AiEngineAuditRegressionTest {

    private fun poseAt(tsMs: Long, ankleY: Float): PoseFrame {
        val landmarks = mapOf(
            BodyLandmark.NOSE to LandmarkPoint(360f, 190f, 0.95f, 0f),
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(300f, 360f, 0.95f, 0f),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(420f, 360f, 0.95f, 0f),
            BodyLandmark.LEFT_HIP to LandmarkPoint(320f, 660f, 0.95f, 0f),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(400f, 660f, 0.95f, 0f),
            BodyLandmark.LEFT_KNEE to LandmarkPoint(320f, 900f, 0.95f, 0f),
            BodyLandmark.RIGHT_KNEE to LandmarkPoint(400f, 900f, 0.95f, 0f),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(320f, ankleY, 0.95f, 0f),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(400f, ankleY, 0.95f, 0f),
            BodyLandmark.LEFT_HEEL to LandmarkPoint(320f, ankleY + 20f, 0.95f, 0f),
            BodyLandmark.RIGHT_HEEL to LandmarkPoint(400f, ankleY + 20f, 0.95f, 0f),
            BodyLandmark.LEFT_WRIST to LandmarkPoint(250f, 640f, 0.95f, 0f),
            BodyLandmark.RIGHT_WRIST to LandmarkPoint(470f, 640f, 0.95f, 0f),
        )
        return PoseFrame(landmarks, tsMs, 720, 1280, false)
    }

    @Test
    fun kinematicExtractor_resetsOneEuroBufferAfterLongPause() {
        val extractor = KinematicSignalExtractor()
        for (i in 0 until 8) {
            extractor.extract(poseAt(i * 33L, 1140f))
        }
        // Pause > 500 ms then jump upward (smaller Y in pixels)
        val afterPause = extractor.extract(poseAt(1000L, 980f))
        assertTrue("Hip channel must remain finite after long pause", afterPause.channels[0].isFinite())
        assertTrue("Left ankle channel must remain finite after long pause", afterPause.channels[2].isFinite())
        assertTrue("Right ankle channel must remain finite after long pause", afterPause.channels[3].isFinite())
        assertTrue("Ankle lift after pause should be positive", afterPause.channels[2] > 0f && afterPause.channels[3] > 0f)
    }

    @Test
    fun sessionConsensusGate_toleratesVfrFrameDropsUnder1000ms() {
        // Timestamps with VFR jitter / thermal drops (120 ms, 450 ms, 850 ms) — all < 1000 ms
        val timestamps = longArrayOf(0L, 33L, 153L, 186L, 636L, 669L, 1519L, 1552L)
        val frames = timestamps.mapIndexed { idx, ts ->
            val ch = FloatArray(20)
            ch[0] = if (idx % 2 == 0) 0.05f else 0.0f
            ch[2] = if (idx % 2 == 0) 0.08f else 0.0f
            ch[3] = if (idx % 2 == 0) 0.08f else 0.0f
            ch[15] = 0.9f
            FeatureFrame(ts, ch, 100f, 100f, 0.9f, false, false)
        }
        val gate = SessionConsensusGate(frames.size)
        val count = gate.splitSessions(frames, maxGapMs = SessionConsensusGate.DEFAULT_SESSION_SPLIT_GAP_MS)
        assertEquals("VFR drops < 1000 ms must stay in a single continuous session", 1, count)
        assertEquals(0, gate.sessionStart(0))
        assertEquals(frames.size, gate.sessionEnd(0))
    }

    @Test
    fun aiEngineSession_detectsAudioAndOpticalBurstsInStudioMode() {
        val burstCore = object : TemporalCore {
            override val loadStatus = ModelLoadStatus("test", true, "", 0)
            override fun reset() {}
            override fun step(feature: FeatureFrame): TemporalOutput? = null
            override fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> {
                return features.mapIndexed { i, f ->
                    val logits = FloatArray(19) { -10f }
                    if (i == 10) {
                        logits[0] = 6.0f // strong jump peak
                        logits[3] = 4.0f // active skip
                    }
                    TemporalOutput.fromRawOutputs(f.timestampMs, logits)
                }
            }
            override fun close() {}
        }

        val frames = List(24) { i ->
            val ts = i * 33L
            val ch = FloatArray(20)
            ch[15] = 0.95f
            if (i in 8..12) {
                val lift = 0.12f * (1f - kotlin.math.abs(i - 10) / 3f)
                ch[0] = lift
                ch[2] = lift
                ch[3] = lift
            }
            // Two distinct audio (ch 16) and optical (ch 19) rope-pass bursts in flight
            if (i == 9 || i == 11) {
                ch[16] = 1.2f
                ch[17] = 2.0f
                ch[19] = 1.1f
            }
            FeatureFrame(ts, ch, 100f, 100f, 0.95f, false, false)
        }
        val poses = frames.map { poseAt(it.timestampMs, 0.85f) }
        val session = AiEngineSession(
            ExecutionTier.STUDIO_MAX_ACCURACY,
            SessionMode.AUTO,
            burstCore,
            studioSessionConsensusEnabled = false
        )
        val events = session.analyzeStudioSequence(poses, frames)
        assertTrue("Studio mode must emit at least one jump event", events.isNotEmpty())
        assertTrue("Studio mode must attach trick classification with audio/optical bursts", events.first().trick != null)
    }
}
