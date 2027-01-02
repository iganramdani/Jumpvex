package com.jumpropeai.video

import com.jumpropeai.ai.JumpDetector
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.NeuralFramePrediction
import com.jumpropeai.metrics.MetricsTracker
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.pose.ProBiomechanicalPoseLock
import com.jumpropeai.ai.temporal.TemporalOutput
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

    @Test
    fun ropeAngularVelocityUsesActiveSkippingProbBetweenJumpPeaks() {
        val durationMs = 6_000L
        val poseFrames = List(61) { i ->
            PoseFrame(emptyMap(), i * 100L, 180, 320, false)
        }
        val audioFlux = List(60) { i ->
            FluxSample(i * 100L, 0.01f, 0.01f, 0.01f, if (i == 0) 1.0f else 0.01f)
        }
        val events = List(11) { idx ->
            VideoTelemetryEvent(500L + idx * 500L, idx + 1, 120, idx + 1, KineticMove.REGULAR, idx * 0.1)
        }
        // Between jump peaks: combinedVarProb drops to 0.02f, while activeSkippingProb stays 0.92f
        val betweenPeakNeural = Array(poseFrames.size) {
            NeuralFramePrediction(jumpPeakProb = 0.02f, activeSkippingProb = 0.92f, combinedVarProb = 0.02f)
        }
        val series = RopeAngularVelocityEngine.buildTelemetrySeries(
            durationMs = durationMs,
            poseFrames = poseFrames,
            audioFlux = audioFlux,
            telemetryEvents = events,
            neuralPredictions = betweenPeakNeural,
            visualPassTimestampsMs = null
        )
        assertEquals(
            "High activeSkippingProb between jump peaks must produce 0 fabricated trip zones",
            0,
            series.points.count { it.isTripZone }
        )
    }

    @Test
    fun subjectIdentityGuardRejectsTransientBystanderTeleportAndRelocksWhenSustained() {
        val guard = ProBiomechanicalPoseLock.SubjectIdentityGuard(maxHoldFrames = 3)
        fun poseAt(ts: Long, hipX: Float, hipY: Float, torsoH: Float): PoseFrame {
            val lms = mapOf(
                BodyLandmark.LEFT_SHOULDER to LandmarkPoint(hipX - 25f, hipY - torsoH, 0.95f),
                BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(hipX + 25f, hipY - torsoH, 0.95f),
                BodyLandmark.LEFT_HIP to LandmarkPoint(hipX - 20f, hipY, 0.95f),
                BodyLandmark.RIGHT_HIP to LandmarkPoint(hipX + 20f, hipY, 0.95f)
            )
            return PoseFrame(lms, ts, 360, 640, false)
        }

        // Lock onto main athlete at x=180, y=320, torso=120
        val clean = guard.filter(poseAt(0L, 180f, 320f, 120f))
        assertEquals(160f, clean.landmarks[BodyLandmark.LEFT_HIP]!!.x, 1e-3f)

        // Passing car/bystander teleports detection to x=310 for 2 frames -> guard holds athlete at x=180
        val glitch1 = guard.filter(poseAt(33L, 310f, 320f, 120f))
        val glitch2 = guard.filter(poseAt(66L, 310f, 320f, 120f))
        assertEquals(160f, glitch1.landmarks[BodyLandmark.LEFT_HIP]!!.x, 1e-3f)
        assertEquals(160f, glitch2.landmarks[BodyLandmark.LEFT_HIP]!!.x, 1e-3f)

        // Main athlete returns -> stays cleanly locked
        val back = guard.filter(poseAt(99L, 184f, 320f, 120f))
        assertEquals(164f, back.landmarks[BodyLandmark.LEFT_HIP]!!.x, 1e-3f)

        // Sustained genuine repositioning (> maxHoldFrames = 3 -> 4th frame) -> smoothly re-locks
        for (k in 1..3) {
            val held = guard.filter(poseAt(100L + k * 33L, 310f, 320f, 120f))
            assertEquals(164f, held.landmarks[BodyLandmark.LEFT_HIP]!!.x, 1e-3f)
        }
        val relocked = guard.filter(poseAt(232L, 310f, 320f, 120f))
        assertEquals(290f, relocked.landmarks[BodyLandmark.LEFT_HIP]!!.x, 1e-3f)
    }

    @Test
    fun studioOnnxMoveRejectsImpossibleMultiUnderAtBasicJumpCadenceAndAcceptsRealSlowFlight() {
        val highTuTemporal = TemporalOutput(
            timestampMs = 10_000L,
            pJump = 0.95f,
            pLeftStep = 0.05f,
            pRightStep = 0.05f,
            pActive = 0.95f,
            pTrip = 0.01f,
            armLogits = FloatArray(5),
            legLogits = FloatArray(7),
            ropeMultLogits = floatArrayOf(0.1f, 0.4f, 2.2f),
            isDegradedFallback = false
        )
        val highDuTemporal = highTuTemporal.copy(ropeMultLogits = floatArrayOf(0.1f, 1.9f, 0.2f))

        // At 129 RPM basic jump cadence (cycleDtMs = 465 ms), TU and DU are physically impossible
        assertEquals(
            KineticMove.REGULAR,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highTuTemporal, KineticMove.TRIPLE_UNDER, cycleDtMs = 465L)
        )
        assertEquals(
            KineticMove.REGULAR,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highDuTemporal, KineticMove.DOUBLE_UNDER, cycleDtMs = 465L)
        )
        // Downgrades unverified DOUBLE_UNDER_CROSS to REGULAR so wrist-cross false positives cannot leak
        assertEquals(
            KineticMove.REGULAR,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highDuTemporal, KineticMove.DOUBLE_UNDER_CROSS, cycleDtMs = 465L)
        )
        // [T3-02] Measured flight time (>= 300 ms) unlocks elite fast DU (440 ms cycle),
        // while fast single-under (185 ms flight, 465 ms cycle) stays blocked as REGULAR.
        assertEquals(
            KineticMove.REGULAR,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highDuTemporal, KineticMove.DOUBLE_UNDER, cycleDtMs = 465L, flightMs = 185L)
        )
        assertEquals(
            KineticMove.DOUBLE_UNDER,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highDuTemporal, KineticMove.DOUBLE_UNDER, cycleDtMs = 440L, flightMs = 315L)
        )

        // Real slow-flight DU (540 ms) and TU (640 ms) remain accepted
        assertEquals(
            KineticMove.DOUBLE_UNDER,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highDuTemporal, KineticMove.REGULAR, cycleDtMs = 540L)
        )
        assertEquals(
            KineticMove.TRIPLE_UNDER,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highTuTemporal, KineticMove.REGULAR, cycleDtMs = 640L)
        )
    }

    @Test
    fun resolveStudioOnnxMove_gatesUntrainedArmAndLegLogitsBehindPhysicalFallback() {
        val highCrossTemporal = TemporalOutput(
            timestampMs = 2000L,
            pJump = 0.95f,
            pLeftStep = 0.05f,
            pRightStep = 0.05f,
            pActive = 0.95f,
            pTrip = 0.01f,
            armLogits = floatArrayOf(0.1f, 2.5f, 0.2f, 0.1f, 0.0f),
            legLogits = floatArrayOf(0.1f, 0.1f, 2.4f, 0.1f, 0.1f, 2.6f, 0.0f),
            ropeMultLogits = floatArrayOf(2.0f, 0.1f, 0.1f),
            isDegradedFallback = false
        )
        // Normal jump (Pass-1 fallback = REGULAR) must stay REGULAR even with armLogits[1] = 2.5f
        assertEquals(
            KineticMove.REGULAR,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highCrossTemporal, KineticMove.REGULAR, cycleDtMs = 465L)
        )
        // Genuine physical crossing / toad fallback remains preserved
        assertEquals(
            KineticMove.CRISS_CROSS,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highCrossTemporal, KineticMove.CRISS_CROSS, cycleDtMs = 465L)
        )
        assertEquals(
            KineticMove.TOAD,
            VideoJumpAnalyzer.resolveStudioOnnxMove(highCrossTemporal, KineticMove.TOAD, cycleDtMs = 465L)
        )
    }

    @Test
    fun jumpDetector_measuresRealSingleUnderFlightMsEvenAtHighUptimeTimestamps() {
        val detector = JumpDetector()
        val baseTs = 1_700_000_000_000L // Epoch-scale ms (> 24-bit Float precision limit)
        var emittedFlightMs = -1L
        // 40 frames at 30 FPS (33 ms/frame): steady stand -> single 260 ms jump cycle -> steady stand
        for (f in 0 until 45) {
            val ts = baseTs + f * 33L
            val liftPx = if (f in 12..20) {
                val u = (f - 12).toFloat() / 8f
                (sin(u * PI) * 42.0).toFloat()
            } else {
                0f
            }
            val lms = mapOf(
                BodyLandmark.NOSE to LandmarkPoint(240f, 150f - liftPx, 0.95f),
                BodyLandmark.LEFT_SHOULDER to LandmarkPoint(210f, 210f - liftPx, 0.95f),
                BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(270f, 210f - liftPx, 0.95f),
                BodyLandmark.LEFT_HIP to LandmarkPoint(215f, 360f - liftPx, 0.95f),
                BodyLandmark.RIGHT_HIP to LandmarkPoint(265f, 360f - liftPx, 0.95f),
                BodyLandmark.LEFT_ANKLE to LandmarkPoint(215f, 540f - liftPx, 0.95f),
                BodyLandmark.RIGHT_ANKLE to LandmarkPoint(265f, 540f - liftPx, 0.95f)
            )
            val res = detector.processFrame(
                PoseFrame(landmarks = lms, timestampMs = ts, imageWidth = 480, imageHeight = 640, isMirrored = false),
                isCountingActive = true
            )
            if (res.jumpDetected && res.candidate != null) {
                emittedFlightMs = res.candidate!!.flightDurationMs
            }
        }
        assertTrue(
            "Expected measured Single Under flightDurationMs in 110..260 ms (not inflated >=530 ms or truncated 80 ms), got $emittedFlightMs",
            emittedFlightMs in 110L..260L
        )
    }

    @Test
    fun metricsTracker_uses2024Compendium83MetBelow100Rpm() {
        val tracker = MetricsTracker(userWeightKg = 60.0)
        // 85 RPM cadence (~706 ms/jump -> < 100 RPM -> 8.3 MET)
        tracker.recordJump(1_000L)
        val kcalAfterFirst = tracker.estimatedCalories
        // First jump uses default deltaSec=0.55s at 8.3 MET, 60 kg: (8.3 * 3.5 * 60 / 200 / 60) * 0.55 = 0.0798875
        val expectedFirst = (8.3 * 3.5 * 60.0 / 200.0 / 60.0) * 0.55
        assertEquals(expectedFirst, kcalAfterFirst, 1e-6)
    }

    @Test
    fun computeSeriesMadZ_isStrictlyCausalMatchingCloud() {
        val base = FloatArray(40) { 0.10f }
        val withFutureSpike = base.copyOf().also { it[25] = 4.0f }

        val outBase = VideoJumpAnalyzer.computeSeriesMadZ(base)
        val outSpiked = VideoJumpAnalyzer.computeSeriesMadZ(withFutureSpike)

        // Future spike at index 25 must NOT perturb any earlier frame (0..24)
        for (i in 0 until 25) {
            assertEquals(
                "Future spike leaked backward into causal MAD Z at frame $i",
                outBase[i],
                outSpiked[i],
                1e-6f
            )
        }
        // Frame 25 itself must register the spike strongly above baseline
        assertTrue(
            "Expected strong positive causal MAD Z at spike frame 25, got ${outSpiked[25]}",
            outSpiked[25] >= 5.0f
        )
    }
}
