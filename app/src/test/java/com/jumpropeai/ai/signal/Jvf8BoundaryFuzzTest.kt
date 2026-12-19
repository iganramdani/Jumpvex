package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.FeatureFrame
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.pose.GateDecision
import com.jumpropeai.ai.pose.IdleFrameGate
import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.pose.PoseStrideInterpolator
import com.jumpropeai.ai.pose.ProBiomechanicalPoseLock
import com.jumpropeai.audio.FluxSample
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap
import java.util.Random

/**
 * Layer 3 (Schema-Driven Synthetic Boundary Fuzz) verification for the 24-ch JVF8 contract
 * and Wave 4A catching regression tests (W4A-03 through W4A-07).
 */
class Jvf8BoundaryFuzzTest {

    private companion object {
        // Exact contract clamp bounds matching `.agent/memory/ai_io_contract.json`
        val CHANNEL_MIN = floatArrayOf(
            -3.0f, -3.0f, -3.0f, -3.0f, -2.5f, 0.0f, 0.0f, -2.5f,
            -1.5f, -1.5f, 0.0f, -2.5f, -2.5f, 0.0f, 0.02f, 0.0f,
            0.0f, -2.0f, 0.0f, 0.0f, -2.5f, -3.0f, 0.0f, -2.0f
        )
        val CHANNEL_MAX = floatArrayOf(
            3.0f, 3.0f, 3.0f, 3.0f, 2.5f, 2.6f, 2.6f, 2.5f,
            1.5f, 1.5f, 3.5f, 2.5f, 2.5f, 2.0f, 1.0f, 1.0f,
            4.0f, 6.0f, 6.0f, 6.0f, 3.0f, 3.0f, 1.0f, 2.5f
        )
    }

    @Test
    fun fuzz200AdversarialFramesAlwaysProduceFiniteInBound24ChFeatures() {
        val rng = Random(42L)
        val extractor = KinematicSignalExtractor()
        val nastyFloats = floatArrayOf(
            Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
            0f, -0f, 1e-7f, -1e9f, 1e9f, 240f, 480f, -50f, 0.95f
        )
        val allLandmarks = BodyLandmark.values()

        for (step in 0 until 200) {
            val lms = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            for (lm in allLandmarks) {
                if (rng.nextFloat() < 0.75f) {
                    lms[lm] = LandmarkPoint(
                        x = nastyFloats[rng.nextInt(nastyFloats.size)],
                        y = nastyFloats[rng.nextInt(nastyFloats.size)],
                        confidence = nastyFloats[rng.nextInt(nastyFloats.size)],
                        z = nastyFloats[rng.nextInt(nastyFloats.size)],
                        normalizedX = nastyFloats[rng.nextInt(nastyFloats.size)],
                        normalizedY = nastyFloats[rng.nextInt(nastyFloats.size)],
                        torsoNormalizedZ = nastyFloats[rng.nextInt(nastyFloats.size)]
                    )
                }
            }
            val w = when (step % 5) {
                0 -> 0
                1 -> -100
                2 -> 1
                else -> 480
            }
            val h = when (step % 4) {
                0 -> 0
                1 -> -640
                else -> 640
            }
            val tsNs = if (step % 11 == 0) -1_000_000L else step * 33_333_333L
            val caps = PoseCapabilities(
                hasFootTriangle = step % 2 == 0,
                hasWorld3D = step % 3 == 0,
                maxFpsTarget = 30,
                backendName = "FUZZ"
            )
            val frame = PoseFrame(
                landmarks = lms,
                timestampMs = tsNs / 1_000_000L,
                imageWidth = w,
                imageHeight = h,
                isMirrored = step % 2 == 1,
                capabilities = caps
            )
            val out = extractor.extract(
                frame = frame,
                timestampNs = tsNs,
                audioHpssWhipFlux = nastyFloats[rng.nextInt(nastyFloats.size)],
                audioLocalMadZ = nastyFloats[rng.nextInt(nastyFloats.size)],
                opticalKneeAnkleEnergy = nastyFloats[rng.nextInt(nastyFloats.size)]
            )

            assertEquals(FeatureFrame.NUM_CHANNELS, out.channels.size)
            for (c in 0 until FeatureFrame.NUM_CHANNELS) {
                val v = out.channels[c]
                assertTrue("Step $step ch[$c] must be finite, got=$v", v.isFinite())
                assertTrue(
                    "Step $step ch[$c]=$v out of contract bounds [${CHANNEL_MIN[c]}, ${CHANNEL_MAX[c]}]",
                    v in CHANNEL_MIN[c]..CHANNEL_MAX[c]
                )
            }
            assertTrue("Step $step meanDistalConf must be finite", out.meanDistalConf.isFinite())
        }
    }

    @Test
    fun w4a03_kalmanSmoothDoesNotLeakNanConfidence() {
        val frames = List(5) { idx ->
            val conf = if (idx == 2) Float.NaN else 0.9f
            val lms = mapOf(
                BodyLandmark.LEFT_ANKLE to LandmarkPoint(200f + idx * 2f, 480f, conf),
                BodyLandmark.RIGHT_ANKLE to LandmarkPoint(260f + idx * 2f, 480f, 0.9f)
            )
            PoseFrame(lms, idx * 33L, 480, 640, false)
        }
        val smoothed = ProBiomechanicalPoseLock.rtsZeroPhaseKalmanSmooth(frames)
        val pt = smoothed[2].landmarks[BodyLandmark.LEFT_ANKLE]
        assertNotNull(pt)
        assertTrue("Smoothed confidence must be finite, got=${pt!!.confidence}", pt.confidence.isFinite())
        assertTrue("Smoothed confidence must be >= 0.45f", pt.confidence >= 0.45f)
    }

    @Test
    fun w4a04_dynamicCropperAndFloorLockSurviveNanParameters() {
        val cropper = ProBiomechanicalPoseLock.DynamicPersonCropper(
            emaAlpha = Float.NaN,
            targetAspectRatio = Float.NaN
        )
        val pose = PoseFrame(
            landmarks = mapOf(
                BodyLandmark.LEFT_SHOULDER to LandmarkPoint(200f, 180f, 0.95f),
                BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(280f, 180f, 0.95f),
                BodyLandmark.LEFT_ANKLE to LandmarkPoint(206f, 480f, 0.95f),
                BodyLandmark.RIGHT_ANKLE to LandmarkPoint(274f, 480f, 0.95f)
            ),
            timestampMs = 0L,
            imageWidth = 480,
            imageHeight = 640,
            isMirrored = false
        )
        val rect = cropper.update(pose, 480, 640)
        assertNotNull("Cropper must not crash on NaN targetAspectRatio/emaAlpha", rect)
        assertTrue("Crop width must be positive", rect!!.width > 0)
        assertTrue("Crop height must be positive", rect.height > 0)

        val floorFrames = List(12) { idx ->
            val y = if (idx == 11) 600f else 480f
            PoseFrame(
                landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(200f, y, 0.95f)),
                timestampMs = idx * 33L,
                imageWidth = 480,
                imageHeight = 640,
                isMirrored = false
            )
        }
        val locked = ProBiomechanicalPoseLock.enforceGroundPlaneFloorLock(
            frames = floorFrames,
            percentile = Float.NaN,
            floorTolerancePx = Float.NaN
        )
        val clampedY = locked[11].landmarks[BodyLandmark.LEFT_ANKLE]!!.y
        assertTrue("NaN floorTolerancePx must not disable floor lock (y=$clampedY)", clampedY <= 540f)
    }

    @Test
    fun w4a05_idleFrameGateHandlesSeekBackAndRewindsAudioCursor() {
        val gate = IdleFrameGate(hadAudio = true, enabled = true)
        val staticA = ByteArray(160 * 120) { 100.toByte() }
        val slightMotion = ByteArray(160 * 120) { 105.toByte() }
        val audio = listOf(
            FluxSample(timestampMs = 1600L, mid = 0.0f, high1 = 0.95f, high2 = 0.0f, wideHigh = 0.95f),
            FluxSample(timestampMs = 4000L, mid = 0.0f, high1 = 0.0f, high2 = 0.0f, wideHigh = 0.0f)
        )

        // Advance cursor to 4000 ms
        gate.evaluate(0L, staticA, 160, 120, audio)
        gate.evaluate(4000L, staticA, 160, 120, audio)

        // Seek back to 0 ms -> must reset cleanly and rewind audioCursor
        assertEquals(GateDecision.ACTIVE, gate.evaluate(0L, staticA, 160, 120, audio))
        // After initial lock & cooldown, audio peak at 1600 ms must still wake the gate
        assertEquals(GateDecision.ACTIVE, gate.evaluate(1600L, slightMotion, 160, 120, audio))
    }

    @Test
    fun w4a06_standingCalibratorResetsOnBackwardTimestampAndClampsScale() {
        val cal = PhysicalScaleCalibrator()
        // Feed a future timestamp first, then seek back to 0 and calibrate cleanly
        cal.observeStandingFrame(noseY = 100f, ankleMidY = 500f, imageHeightPx = 640, timestampNs = 5_000_000_000L)
        for (i in 0..10) {
            cal.observeStandingFrame(
                noseY = 100f,
                ankleMidY = 124f, // tiny 24px span -> raw mmPerPixel > 60, must clamp to 40f
                imageHeightPx = 640,
                timestampNs = i * 150_000_000L
            )
        }
        assertTrue("Calibrator must lock after backward timestamp reset", cal.isLocked)
        assertTrue("Calibrated mmPerPixel must be clamped <= 40f", cal.mmPerPixel <= 40.0f)
        assertTrue("Calibrated mmPerPixel must be clamped >= 0.2f", cal.mmPerPixel >= 0.2f)
    }

    @Test
    fun w4a07_poseStrideInterpolatorSurvivesNanMinConfidence() {
        fun frameAt(ts: Long, y: Float) = PoseFrame(
            landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(200f, y, 0.9f)),
            timestampMs = ts,
            imageWidth = 480,
            imageHeight = 640,
            isMirrored = false
        )
        val out = PoseStrideInterpolator.interpolateCatmullRom(
            p0 = frameAt(0L, 480f),
            p1 = frameAt(33L, 460f),
            p2 = frameAt(66L, 440f),
            p3 = frameAt(99L, 460f),
            targetTsMs = 50L,
            minConfidence = Float.NaN
        )
        val y = out.landmarks[BodyLandmark.LEFT_ANKLE]!!.y
        assertTrue("Interpolated y must remain finite under NaN minConfidence", y.isFinite())
    }
}
