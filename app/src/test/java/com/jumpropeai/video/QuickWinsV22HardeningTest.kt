package com.jumpropeai.video

import com.jumpropeai.ai.decoder.SessionConsensusGate
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.MiniVarEvidenceCollector
import com.jumpropeai.ai.temporal.ModelCalibrationMeta
import com.jumpropeai.debug.BlackBoxQueueWriter
import com.jumpropeai.debug.DevBlackBox
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

class QuickWinsV22HardeningTest {

    @Test
    fun ai21_resolutionAwareEyeScaleCapsBlurry180x320BelowStrongOverride() {
        // Blurry 180x320 pose bitmap must NEVER clear strongEyesOverrideMinScale (0.40f)
        val blurryConf = MiniVarEvidenceCollector.computeResolutionAwareEyeScaleConfidence(
            torsoPx = 76f,
            frameHeightPx = 320f,
            rawBitmapMinDimPx = 180,
            rawCropSidePx = 32f
        )
        assertTrue(
            "Downsampled 180x320 pose bitmap must stay < 0.40 strongEyesOverride threshold, got $blurryConf",
            blurryConf < 0.40f
        )

        // Native >= 720p frame with clear 68px wrist crop retains full Eyes authority
        val hdConf = MiniVarEvidenceCollector.computeResolutionAwareEyeScaleConfidence(
            torsoPx = 160f,
            frameHeightPx = 720f,
            rawBitmapMinDimPx = 720,
            rawCropSidePx = 68f
        )
        assertTrue("Native 720p close-up must clear >= 0.40f, got $hdConf", hdConf >= 0.40f)
    }

    @Test
    fun ai21_modelCalibrationMetaParsesKinematicAndDistalKeys() {
        val json = """
            {
              "threshold": 0.55,
              "active_weight": 0.65,
              "min_kinematic_lift": 0.015,
              "min_hip_lift": 0.014,
              "min_distal_conf": 0.32,
              "studio_global_gate_threshold": 0.50
            }
        """.trimIndent()
        val meta = ModelCalibrationMeta.fromJson(json)
        assertEquals(0.55f, meta.threshold, 1e-5f)
        assertEquals(0.015f, meta.minKinematicLift, 1e-5f)
        assertEquals(0.014f, meta.minHipLift, 1e-5f)
        assertEquals(0.32f, meta.minDistalConf, 1e-5f)
    }

    @Test
    fun ai21_sessionConsensusGateRespectsAllowAudioBypassFalse() {
        val frames = List(9) { i ->
            val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
            ch[0] = if (i == 4) 0.03f else 0.0f
            ch[2] = if (i == 4) 0.04f else 0.0f
            ch[3] = 0.0f // Single-ankle only (fails bilateral check)
            ch[15] = 0.90f
            if (i == 4) {
                ch[16] = 0.8f
                ch[17] = 1.6f
            }
            FeatureFrame(
                timestampMs = i * 33L,
                channels = ch,
                torsoScalePx = 120f,
                legScalePx = 140f,
                meanDistalConf = 0.90f,
                hasWorld3D = true,
                isFrontFacing = false
            )
        }
        val gate = SessionConsensusGate(9)
        assertTrue(gate.passesPeakConsensusGate(frames, 0.90, allowAudioBypass = true))
        assertFalse(gate.passesPeakConsensusGate(frames, 0.90, allowAudioBypass = false))
    }

    @Test
    fun sig13_blackBoxQueueWriterBurstNonBlockingAndRotatesFiles() {
        val tempDir = Files.createTempDirectory("jvx_blackbox_test").toFile()
        try {
            val writer = BlackBoxQueueWriter(
                logDir = tempDir,
                maxFileBytes = 2048L,
                maxSessionFiles = 3,
                queueCapacity = 64,
                flushIntervalMs = 50L
            )
            writer.start("test_session")
            val t0 = System.nanoTime()
            for (i in 0 until 2000) {
                writer.offerLine("""{"t":$i,"p":"LIVE","e":"hb","d":{"i":$i}}""")
            }
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            assertTrue("2000 burst offers must be non-blocking (< 500 ms), took ${elapsedMs}ms", elapsedMs < 500L)
            writer.stopAndFlush()

            val files = tempDir.listFiles { f -> f.name.startsWith("blackbox_") && f.name.endsWith(".jsonl") }
                ?.toList().orEmpty()
            assertTrue("At least one blackbox file must be written", files.isNotEmpty())
            assertTrue("Auto-rotation must keep <= 3 files, found ${files.size}", files.size <= 3)

            val recent = writer.snapshotRecentLines(10)
            assertEquals(10, recent.size)
            assertEquals("a\\\"b\\nc", DevBlackBox.escapeJson("a\"b\nc"))
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
