package com.jumpropeai.audio

import com.jumpropeai.ai.FramingStatus
import com.jumpropeai.debug.SessionDiagnosticLogger
import com.jumpropeai.metrics.MetricsTracker
import com.jumpropeai.metrics.RopeType
import com.jumpropeai.sensors.OpticalHeartRateScanner
import com.jumpropeai.sync.MonotonicClockSync
import com.jumpropeai.system.AudioFormCoach
import com.jumpropeai.system.TrackingLostFeedbackController
import com.jumpropeai.workout.WorkoutConfig
import com.jumpropeai.workout.WorkoutModeEvaluator
import com.jumpropeai.workout.WorkoutModeType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

/**
 * Pure-JVM Wave 5 forensic catching tests verifying fixes W5-01 through W5-12.
 */
class Wave5ForensicCatchingTest {

    @Test
    fun w501_uniqueZipEntryNameDeduplicatesCollidingBasenames() {
        val used = HashSet<String>()
        assertEquals("session.csv", SessionDiagnosticLogger.uniqueZipEntryName("session.csv", used))
        assertEquals("session_1.csv", SessionDiagnosticLogger.uniqueZipEntryName("session.csv", used))
        assertEquals("session_2.csv", SessionDiagnosticLogger.uniqueZipEntryName("session.csv", used))
        assertEquals("plain", SessionDiagnosticLogger.uniqueZipEntryName("plain", used))
        assertEquals("plain_1", SessionDiagnosticLogger.uniqueZipEntryName("plain", used))
    }

    @Test
    fun w502_stftOfflineAndStreamingSanitizeNanAndInfPcmWithoutPoisoningNoiseFloor() {
        val engine = StftAudioEngine()
        val pcm16k = FloatArray(1600) { i ->
            when (i) {
                100 -> Float.NaN
                250 -> Float.POSITIVE_INFINITY
                400 -> Float.NEGATIVE_INFINITY
                else -> 0.1f * sin(2.0 * PI * 400.0 * i / 16000.0).toFloat()
            }
        }
        val offlineSamples = engine.processOfflinePcm(pcm16k, pcmSampleRate = 16_000)
        assertTrue(offlineSamples.isNotEmpty())
        assertTrue(engine.adaptiveNoiseFloorThreshold.isFinite())
        assertTrue(engine.latestCoincidentJumpEnergy.isFinite())
        for (s in offlineSamples) {
            assertTrue(s.bass.isFinite())
            assertTrue(s.mid.isFinite())
            assertTrue(s.wideHigh.isFinite())
            assertTrue(s.whooshHigh.isFinite())
            assertTrue(s.coincidentJumpEnergy.isFinite())
        }

        // Streaming 48 kHz FIR decimation path with NaN/Inf at chunk boundary
        val streamSession = engine.StreamingOfflineSession(inputSampleRate = 48_000, highRes200Hz = true)
        val chunk1 = FloatArray(1024) { i -> if (i == 1020) Float.NaN else 0.05f }
        val chunk2 = FloatArray(1024) { i -> if (i == 5) Float.POSITIVE_INFINITY else 0.05f }
        streamSession.feedMonoChunk(chunk1, chunk1.size)
        streamSession.feedMonoChunk(chunk2, chunk2.size)
        val streamed = streamSession.finish()
        assertTrue(streamed.isNotEmpty())
        for (s in streamed) {
            assertTrue(s.wideHigh.isFinite())
            assertTrue(s.coincidentJumpEnergy.isFinite())
        }

        // Guard toSr <= 0 in resampleAntiAliased
        assertEquals(0, StftAudioEngine.resampleAntiAliased(pcm16k, 48_000, 0).size)
    }

    @Test
    fun w503_neuralAudioRopeIsolatorNeverLeaksNanOrInf() {
        val poisoned = List(40) { idx ->
            when (idx) {
                5 -> FluxSample(idx * 5L, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0f, Float.NaN, Float.NaN)
                12 -> FluxSample(idx * 5L, 0.2f, Float.POSITIVE_INFINITY, 0.3f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)
                else -> FluxSample(idx * 5L, 0.1f, 0.2f, 0.3f, 0.4f, 0.1f, 0f, 0.25f, 0.2f)
            }
        }
        val cleanWhip = NeuralAudioRopeIsolator.isolateCleanWhipSeries(poisoned)
        assertEquals(poisoned.size, cleanWhip.size)
        for (v in cleanWhip) {
            assertTrue("Expected finite cleanWhip, got $v", v.isFinite())
            assertTrue(v in 0f..2f)
        }

        val madZ = NeuralAudioRopeIsolator.isolateLocalAdaptiveMadZ(poisoned)
        assertEquals(poisoned.size, madZ.size)
        for (v in madZ) {
            assertTrue("Expected finite madZ, got $v", v.isFinite())
            assertTrue(v in -2f..6f)
        }

        val snr = NeuralAudioRopeIsolator.estimateAmbientSnrDb(poisoned)
        assertTrue("Expected finite SNR, got $snr", snr.isFinite())
    }

    @Test
    fun w504_backwardTimestampsNeverPermanentlyStallAudioOrCoachCooldowns() {
        // 1. BeatSyncEngine
        val beatSync = BeatSyncEngine()
        val history = List(220) { i ->
            val pulse = if (i % 50 == 0) 2.5f else 0.05f
            FluxSample(timestampMs = i * 10L, mid = pulse, high1 = 0.1f, high2 = 0.1f, wideHigh = 0.1f, bass = pulse)
        }
        val snap1 = beatSync.updateFromAudio(history, nowMs = 50_000L)
        assertTrue(snap1.detectedBpm >= 0)
        // Jump backwards in time (e.g., seek-back or new clip without reset)
        val snap2 = beatSync.updateFromAudio(history, nowMs = 2_000L)
        assertTrue(snap2.detectedBpm > 0)

        // 2. DoubleClapDetector
        val clap = DoubleClapDetector()
        assertFalse(clap.processFlux(FluxSample(50_000L, mid = 0.5f, high1 = 4f, high2 = 4f, wideHigh = 6.0f)))
        assertTrue(clap.processFlux(FluxSample(50_260L, mid = 0.5f, high1 = 4f, high2 = 4f, wideHigh = 6.0f)))
        // Jump backwards to 1_000ms -> must recover and trigger again
        assertFalse(clap.processFlux(FluxSample(1_000L, mid = 0.5f, high1 = 4f, high2 = 4f, wideHigh = 6.0f)))
        assertTrue(clap.processFlux(FluxSample(1_260L, mid = 0.5f, high1 = 4f, high2 = 4f, wideHigh = 6.0f)))

        // 3. AudioFormCoach
        val formCoach = AudioFormCoach(cooldownMs = 15_000L)
        assertNotNull(formCoach.evaluate(nowMs = 60_000L, ankleAsymmetryPct = 22f, wristAsymmetryPct = 5f))
        assertNotNull(formCoach.evaluate(nowMs = 1_000L, ankleAsymmetryPct = 22f, wristAsymmetryPct = 5f))

        // 4. TrackingLostFeedbackController (backward jump AFTER first alert fired)
        val tracking = TrackingLostFeedbackController(debounceMs = 600L, cooldownMs = 10_000L)
        tracking.evaluateVoiceCue(50_000L, FramingStatus.FEET_CUT_OFF, isCameraActive = true)
        assertEquals(
            TrackingLostFeedbackController.CUE_FEET_OUT_OF_FRAME,
            tracking.evaluateVoiceCue(50_600L, FramingStatus.FEET_CUT_OFF, isCameraActive = true)
        )
        // Jump backwards to 1_000ms -> after 600ms debounce must fire again, not stall until 60_600ms
        tracking.evaluateVoiceCue(1_000L, FramingStatus.FEET_CUT_OFF, isCameraActive = true)
        assertEquals(
            TrackingLostFeedbackController.CUE_FEET_OUT_OF_FRAME,
            tracking.evaluateVoiceCue(1_600L, FramingStatus.FEET_CUT_OFF, isCameraActive = true)
        )
    }

    @Test
    fun w506_metricsTrackerSanitizesNanWeightAndNonPositiveWindows() {
        val tracker = MetricsTracker(userWeightKg = Double.NaN, rpmWindowMs = 0L, streakTimeoutMs = 0L)
        tracker.recordJump(1_000L)
        tracker.recordJump(1_500L)
        tracker.updateAthleteProfile(Double.POSITIVE_INFINITY, RopeType.PVC_FREESTYLE)
        tracker.recordJump(2_000L)

        assertTrue("Calories must remain finite", tracker.estimatedCalories.isFinite())
        assertTrue("Calories must be positive", tracker.estimatedCalories > 0.0)
        assertTrue("RPM must be non-negative without crashing", tracker.getCurrentRpm(2_100L) >= 0)
    }

    @Test
    fun w507_workoutModeEvaluatorClampsNegativeElapsedMs() {
        val hiitConfig = WorkoutConfig(
            mode = WorkoutModeType.HIIT,
            hiitWorkSeconds = 30,
            hiitRestSeconds = 15,
            hiitRounds = 3
        )
        val hiitProg = WorkoutModeEvaluator.evaluate(hiitConfig, jumpCount = 0, elapsedMs = -5_000L)
        assertEquals(30_000L, hiitProg.remainingMs)
        assertEquals(0f, hiitProg.progressFraction, 1e-6f)
        assertFalse(hiitProg.isCompleted)

        val timeConfig = WorkoutConfig(mode = WorkoutModeType.TARGET_TIME, targetTimeSeconds = 60)
        val timeProg = WorkoutModeEvaluator.evaluate(timeConfig, jumpCount = 0, elapsedMs = -5_000L)
        assertEquals(60_000L, timeProg.remainingMs)
        assertEquals(0f, timeProg.progressFraction, 1e-6f)
    }

    @Test
    fun w508_monotonicClockSyncGuardsLongOverflowInAudioFrameDelta() {
        val sync = MonotonicClockSync()
        val fallbackNs = 10_000_000_000L // 10_000 ms
        // Huge corrupted hwFramePosition that would overflow frameDelta * 1_000_000_000L
        val resolvedMs = sync.resolveAudioTimestampMs(
            totalFramesRead = 16_000L,
            sampleRate = 16_000,
            hwFramePosition = -9_000_000_000_000L,
            hwNanoTime = fallbackNs,
            hwValid = true,
            fallbackElapsedNs = fallbackNs
        )
        assertEquals(10_000L, resolvedMs)
    }

    @Test
    fun w511_opticalHeartRateScannerClearsStaleIbiAndVarianceAfterFingerLift() {
        val scanner = OpticalHeartRateScanner()
        // Phase 1: Lock at 60 BPM (1.0 Hz) for 4 seconds (120 frames at 30 FPS)
        for (f in 0 until 120) {
            val tMs = f * 33L
            val red = 180f + 12f * sin(2.0 * PI * 1.0 * (tMs / 1000.0)).toFloat()
            scanner.processOpticalSample(meanRed = red, meanGreen = 80f, timestampMs = tMs)
        }
        // Lift finger briefly (no finger detected)
        val lifted = scanner.processOpticalSample(meanRed = 20f, meanGreen = 20f, timestampMs = 4_000L)
        assertFalse(lifted.isFingerDetected)

        // Phase 2: Re-apply finger at 120 BPM (2.0 Hz, +100% jump > 35% outlier gate)
        var lastSnap = lifted
        for (f in 0 until 150) {
            val tMs = 4_100L + f * 33L
            val red = 180f + 12f * sin(2.0 * PI * 2.0 * ((tMs - 4_100L) / 1000.0)).toFloat()
            lastSnap = scanner.processOpticalSample(meanRed = red, meanGreen = 80f, timestampMs = tMs)
        }
        assertTrue("Expected re-lock near 120 BPM, got ${lastSnap.currentBpm}", lastSnap.currentBpm in 105..135)
    }
}
