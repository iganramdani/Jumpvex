package com.jumpropeai.video

import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.NeuralFramePrediction
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.RopeAngularVelocityEngine
import com.jumpropeai.ai.decoder.SessionConsensusGate
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.MiniVarEvidenceCollector
import com.jumpropeai.ai.temporal.ModelCalibrationMeta
import com.jumpropeai.audio.FluxSample
import com.jumpropeai.debug.BlackBoxQueueWriter
import com.jumpropeai.debug.DevBlackBox
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.sin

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

    @Test
    fun miniVarRef3LogMelMatchesPythonPowerLog1pAndTimeResize() {
        // 2.0s window (32,000 samples @ 16 kHz -> 124 STFT frames resized linearly to 64 columns).
        // First 1.0s is silence; second 1.0s carries a 4.5 kHz whip-band tone.
        // Under the legacy truncated STFT (min(64, rawFrames)), the second half was dropped completely.
        val sr = 16000
        val pcm = FloatArray(sr * 2) { i ->
            if (i >= sr) (0.25 * sin(2.0 * PI * 4500.0 * i / sr)).toFloat() else 0f
        }
        val spec = MiniVarEvidenceCollector.computeLogMel2Ch(pcm, 0, pcm.size)
        assertEquals(2 * 64 * 64, spec.size)
        assertTrue("All Ref3 spectrogram values must be finite", spec.all { it.isFinite() })

        var firstHalfSum = 0.0
        var secondHalfSum = 0.0
        var count = 0
        for (m in 44..58) {
            for (t in 2..26) {
                firstHalfSum += spec[m * 64 + t]
                secondHalfSum += spec[m * 64 + (t + 34)]
                count++
            }
        }
        val firstMean = firstHalfSum / count
        val secondMean = secondHalfSum / count
        assertTrue(
            "Linear time-axis resize (124->64) must preserve second-half 4.5 kHz burst: first=$firstMean second=$secondMean",
            secondMean > firstMean + 0.8
        )
    }

    @Test
    fun ropeAngularVelocityDoesNotFabricateTripsWhenNeuralConfirmsActiveJumping() {
        val durationMs = 10_000L
        val poseFrames = List(101) { i ->
            PoseFrame(
                landmarks = emptyMap(),
                timestampMs = i * 100L,
                imageWidth = 180,
                imageHeight = 320,
                isMirrored = false
            )
        }
        // Outdoor quiet audio flux (60 samples >= 40) with one initial spike so normalized whipPeak stays < 0.06f
        val audioFlux = List(60) { i ->
            FluxSample(
                timestampMs = i * 160L,
                mid = 0.01f,
                high1 = 0.01f,
                high2 = 0.01f,
                wideHigh = if (i == 0) 1.0f else 0.01f
            )
        }
        // Continuous 120 RPM basic jumps (2.0 jumps/sec)
        val events = List(19) { idx ->
            VideoTelemetryEvent(
                timestampMs = 500L + idx * 500L,
                jumpNumber = idx + 1,
                currentRpm = 120,
                currentStreak = idx + 1,
                move = KineticMove.REGULAR,
                calories = idx * 0.12
            )
        }

        // Case 1: ONNX neural VAR confirms active jumping (combinedVarProb = 0.85f) -> 0 fabricated trips
        val activeNeural = Array(poseFrames.size) {
            NeuralFramePrediction(jumpPeakProb = 0.85f, activeSkippingProb = 0.90f, combinedVarProb = 0.85f)
        }
        val activeSeries = RopeAngularVelocityEngine.buildTelemetrySeries(
            durationMs = durationMs,
            poseFrames = poseFrames,
            audioFlux = audioFlux,
            telemetryEvents = events,
            neuralPredictions = activeNeural,
            visualPassTimestampsMs = null
        )
        assertTrue("Telemetry points must be populated", activeSeries.points.isNotEmpty())
        assertEquals(
            "Active neural jumping must not fabricate outdoor trip zones",
            0,
            activeSeries.points.count { it.isTripZone }
        )
        assertTrue(
            "Active neural jumping must not dampen peakRopeRps by 0.45x, got ${activeSeries.peakRopeRps}",
            activeSeries.peakRopeRps >= 1.5f
        )

        // Case 2: Low neural confidence (combinedVarProb = 0.10f) + silent audio/vision still flags genuine trips
        val lowNeural = Array(poseFrames.size) {
            NeuralFramePrediction(jumpPeakProb = 0.10f, activeSkippingProb = 0.15f, combinedVarProb = 0.10f)
        }
        val tripSeries = RopeAngularVelocityEngine.buildTelemetrySeries(
            durationMs = durationMs,
            poseFrames = poseFrames,
            audioFlux = audioFlux,
            telemetryEvents = events,
            neuralPredictions = lowNeural,
            visualPassTimestampsMs = null
        )
        assertTrue(
            "Silent audio/vision with low neural confidence must still detect trip zones",
            tripSeries.points.any { it.isTripZone }
        )
    }

    @Test
    fun fullLogLevel2BurstZeroDropsUnder300Kb() {
        val tempDir = Files.createTempDirectory("jvx_blackbox_l2_test").toFile()
        try {
            val writer = BlackBoxQueueWriter(
                logDir = tempDir,
                maxFileBytes = BlackBoxQueueWriter.DEFAULT_MAX_FILE_BYTES,
                maxSessionFiles = BlackBoxQueueWriter.DEFAULT_MAX_SESSION_FILES,
                queueCapacity = BlackBoxQueueWriter.DEFAULT_QUEUE_CAPACITY,
                flushIntervalMs = 50L
            )
            writer.start("level2_forensic")
            val t0 = System.nanoTime()
            for (i in 0 until 600) {
                writer.offerLine(
                    """{"t":$i,"p":"STUDIO","e":"trick_detail","d":{"jump":$i,"move":"REGULAR","rpm":125,"neural":0.94}}"""
                )
            }
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            writer.stopAndFlush()

            assertEquals("Level 2 forensic burst (600 events) must drop 0 lines", 0L, writer.droppedCount())
            assertTrue("600 offerLine calls must complete in < 250 ms, took ${elapsedMs}ms", elapsedMs < 250L)
            assertEquals(500, writer.snapshotRecentLines(500).size)
            val totalBytes = tempDir.listFiles { f -> f.name.endsWith(".jsonl") }?.sumOf { it.length() } ?: 0L
            assertTrue("Level 2 600-event log must stay < 300 KB, got $totalBytes bytes", totalBytes in 1L..300_000L)
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
