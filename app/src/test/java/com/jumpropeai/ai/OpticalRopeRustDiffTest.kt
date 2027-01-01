package com.jumpropeai.ai

import com.jumpropeai.nativebridge.JumpvexNativeBridge
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class OpticalRopeRustDiffTest {

    @Test
    fun rejects50And60HzAcFlickerWithZeroFalsePasses() {
        val tracker = OpticalRopeTracker()
        val roiSize = OpticalRopeTracker.ROI_SIZE
        val frameA = ByteArray(roiSize) { 95.toByte() }
        val frameB = ByteArray(roiSize)

        // Warmup frame
        tracker.processSubToeLumaRoi(frameA, timestampMs = 0L, isAirborne = false)

        // Simulate 50/60 Hz aliased indoor fluorescent/LED flicker:
        // alternating uniform + rolling-shutter horizontal AC banding across frames
        var latestSig = OpticalRopeSignal()
        for (i in 1..12) {
            val isBrightPhase = (i and 1) == 1
            for (r in 0 until OpticalRopeTracker.ROI_H) {
                val band = if (r < OpticalRopeTracker.ROI_H / 2) {
                    if (isBrightPhase) 142 else 74
                } else {
                    if (isBrightPhase) 122 else 82
                }
                val rowOff = r * OpticalRopeTracker.ROI_W
                for (c in 0 until OpticalRopeTracker.ROI_W) {
                    frameB[rowOff + c] = band.toByte()
                }
            }
            latestSig = tracker.processSubToeLumaRoi(
                lumaRoi = frameB,
                timestampMs = i * 33L,
                isAirborne = true,
                heelVerticalLiftNorm = 0.05f
            )
        }

        assertTrue("50/60 Hz AC flicker oscillation must be flagged as suppressed", latestSig.flickerSuppressed)
        assertEquals("Suppressed AC flicker must yield 0 streak energy", 0f, latestSig.horizontalMotionEnergy, 1e-5f)
        assertEquals("AC flicker must trigger 0 false rope passes", 0, latestSig.verifiedPassCount)
    }

    @Test
    fun attenuatesStaticTileGroutJitterWhileConfirmingRealCablePass() {
        val tracker = OpticalRopeTracker()
        val w = OpticalRopeTracker.ROI_W
        val h = OpticalRopeTracker.ROI_H
        val staticTile = ByteArray(w * h)
        val jitteredTile = ByteArray(w * h)

        fun paintTileGrid(dst: ByteArray, shiftX: Int, shiftY: Int) {
            for (r in 0 until h) {
                for (c in 0 until w) {
                    val isGrout = ((r + shiftY) % 10 == 0) || ((c + shiftX) % 16 == 0)
                    dst[r * w + c] = (if (isGrout) 108 else 158).toByte()
                }
            }
        }

        // 1-second static calibration while standing on floor tiles
        paintTileGrid(staticTile, 0, 0)
        for (i in 0..8) {
            tracker.processSubToeLumaRoi(
                lumaRoi = staticTile,
                timestampMs = i * 110L,
                isAirborne = false,
                heelVerticalLiftNorm = 0f
            )
        }

        // 1-pixel camera jitter across learned tile grout lines while airborne -> 0 false passes
        paintTileGrid(jitteredTile, 1, 1)
        val jitterSig = tracker.processSubToeLumaRoi(
            lumaRoi = jitteredTile,
            timestampMs = 1_100L,
            isAirborne = true,
            heelVerticalLiftNorm = 0.04f
        )
        assertFalse("1px tile grout jitter must NOT confirm a rope pass", jitterSig.ropePassConfirmed)
        assertEquals(0, jitterSig.verifiedPassCount)

        // Real bright horizontal cable passing under shoe soles during airborne heel lift
        val cableFrame = jitteredTile.copyOf()
        for (r in 11..13) {
            for (c in 0 until w) {
                cableFrame[r * w + c] = 235.toByte()
            }
        }
        val cableSig = tracker.processSubToeLumaRoi(
            lumaRoi = cableFrame,
            timestampMs = 1_250L,
            isAirborne = true,
            heelVerticalLiftNorm = 0.055f
        )
        assertTrue("Real horizontal cable streak must be confirmed", cableSig.ropePassConfirmed)
        assertEquals(1, cableSig.verifiedPassCount)
    }

    @Test
    fun enforcesHeelVerticalPhaseCorrelationAgainstStandingTwirl() {
        val tracker = OpticalRopeTracker()
        val roiSize = OpticalRopeTracker.ROI_SIZE
        val bg = ByteArray(roiSize) { 80 }
        val cable = ByteArray(roiSize) { 80 }
        for (r in 10..12) {
            for (c in 0 until OpticalRopeTracker.ROI_W) {
                cable[r * OpticalRopeTracker.ROI_W + c] = 225.toByte()
            }
        }

        tracker.processSubToeLumaRoi(bg, timestampMs = 0L, isAirborne = false, heelVerticalLiftNorm = 0f)
        // Standing rope twirl (minimal heel vertical lift < 1.5 cm threshold)
        val twirlSig = tracker.processSubToeLumaRoi(
            lumaRoi = cable,
            timestampMs = 200L,
            isAirborne = true,
            heelVerticalLiftNorm = 0.004f
        )
        assertFalse("Standing twirl with tiny heel lift must not confirm rope pass", twirlSig.ropePassConfirmed)
        assertEquals(0, twirlSig.verifiedPassCount)

        // Reset cable frame then simulate real jump with calibrated heel lift
        tracker.processSubToeLumaRoi(bg, timestampMs = 300L, isAirborne = false, heelVerticalLiftNorm = 0f)
        val jumpSig = tracker.processSubToeLumaRoi(
            lumaRoi = cable,
            timestampMs = 450L,
            isAirborne = true,
            heelVerticalLiftNorm = 0.060f
        )
        assertTrue("Airborne jump with real heel lift must confirm rope pass", jumpSig.ropePassConfirmed)
        assertEquals(1, jumpSig.verifiedPassCount)
    }

    @Test
    fun dynamicHeelRoiTracksVerticalHeelShiftInNv21() {
        val tracker = OpticalRopeTracker()
        val imgW = 320
        val imgH = 240
        val effW = 240
        val effH = 320
        val nv21 = ByteArray(imgW * imgH * 3 / 2) { 45 }

        fun makePose(heelY: Float, tsMs: Long) = PoseFrame(
            landmarks = mapOf(
                BodyLandmark.NOSE to LandmarkPoint(120f, heelY - 190f, 0.95f),
                BodyLandmark.LEFT_SHOULDER to LandmarkPoint(95f, heelY - 155f, 0.95f),
                BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(145f, heelY - 155f, 0.95f),
                BodyLandmark.LEFT_HIP to LandmarkPoint(100f, heelY - 85f, 0.95f),
                BodyLandmark.RIGHT_HIP to LandmarkPoint(140f, heelY - 85f, 0.95f),
                BodyLandmark.LEFT_HEEL to LandmarkPoint(105f, heelY, 0.95f),
                BodyLandmark.RIGHT_HEEL to LandmarkPoint(135f, heelY, 0.95f)
            ),
            timestampMs = tsMs,
            imageWidth = effW,
            imageHeight = effH,
            isMirrored = false
        )

        fun paintPortraitCableAt(eyCenter: Int, luma: Byte) {
            nv21.fill(45)
            for (ey in (eyCenter - 2)..(eyCenter + 2)) {
                for (ex in 65..175) {
                    val sx = ey.coerceIn(0, imgW - 1)
                    val sy = (imgH - 1 - ex).coerceIn(0, imgH - 1)
                    nv21[sy * imgW + sx] = luma
                }
            }
        }

        // Standing calibration with heels at y=255
        tracker.processNv21Frame(nv21, imgW, imgH, 90, effW, effH, makePose(255f, 0L), isAirborne = false, heelVerticalLiftNorm = 0f)
        tracker.processNv21Frame(nv21, imgW, imgH, 90, effW, effH, makePose(255f, 100L), isAirborne = false, heelVerticalLiftNorm = 0f)

        // Athlete jumps higher (heels lift to y=215 -> dynamic ROI shifts up with heels!)
        paintPortraitCableAt(eyCenter = 224, luma = 230.toByte())
        val sig = tracker.processNv21Frame(
            nv21 = nv21,
            imgW = imgW,
            imgH = imgH,
            rotationDegrees = 90,
            effW = effW,
            effH = effH,
            poseFrame = makePose(215f, 300L),
            isAirborne = true,
            heelVerticalLiftNorm = 0.06f
        )
        assertTrue("Dynamic ROI shifted to lifted heels must capture cable pass at y=224", sig.ropePassConfirmed)
        assertEquals(1, sig.verifiedPassCount)

        // Direct native bridge capacity guard check
        val smallBuf = ByteBuffer.allocateDirect(64).order(ByteOrder.LITTLE_ENDIAN)
        val stateBuf = ByteBuffer.allocateDirect(JumpvexNativeBridge.OPTICAL_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        assertFalse(
            JumpvexNativeBridge.evalOpticalRoiDirect(smallBuf, smallBuf, smallBuf, stateBuf, 80, 24, false)
        )
    }

    @Test
    fun attenuatesNonFlickeringBroadBandBlobAndPassesThinRope() {
        val w = OpticalRopeTracker.ROI_W
        val h = OpticalRopeTracker.ROI_H
        val size = w * h
        val bg = ByteBuffer.allocateDirect(size).order(ByteOrder.LITTLE_ENDIAN)
        val thinRope = ByteBuffer.allocateDirect(size).order(ByteOrder.LITTLE_ENDIAN)
        val broadBlob = ByteBuffer.allocateDirect(size).order(ByteOrder.LITTLE_ENDIAN)
        val bgMaskThin = ByteBuffer.allocateDirect(size).order(ByteOrder.LITTLE_ENDIAN)
        val bgMaskBlob = ByteBuffer.allocateDirect(size).order(ByteOrder.LITTLE_ENDIAN)
        val stateThin = ByteBuffer.allocateDirect(JumpvexNativeBridge.OPTICAL_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        val stateBlob = ByteBuffer.allocateDirect(JumpvexNativeBridge.OPTICAL_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)

        for (i in 0 until size) {
            bg.put(i, 80.toByte())
            thinRope.put(i, 80.toByte())
            broadBlob.put(i, 80.toByte())
            bgMaskThin.put(i, 0)
            bgMaskBlob.put(i, 0)
        }
        for (r in 11..12) {
            for (c in 0 until w) {
                thinRope.put(r * w + c, 200.toByte())
            }
        }
        for (r in 6 until 17) {
            for (c in 10 until 70) {
                broadBlob.put(r * w + c, 200.toByte())
            }
        }

        assertTrue(
            JumpvexNativeBridge.evalOpticalRoiRadon3FrameDirect(
                thinRope, bg, bg, bgMaskThin, stateThin, w, h,
                learnStaticMask = false, use3Frame = true, dtMs = 33.3f
            )
        )
        assertTrue(
            JumpvexNativeBridge.evalOpticalRoiRadon3FrameDirect(
                broadBlob, bg, bg, bgMaskBlob, stateBlob, w, h,
                learnStaticMask = false, use3Frame = true, dtMs = 33.3f
            )
        )

        val thinStreak = stateThin.getFloat(JumpvexNativeBridge.OPTICAL_OUT_STREAK_OFFSET)
        val blobStreak = stateBlob.getFloat(JumpvexNativeBridge.OPTICAL_OUT_STREAK_OFFSET)
        val blobSuppressed = stateBlob.getFloat(JumpvexNativeBridge.OPTICAL_OUT_FLICKER_SUPPRESSED_OFFSET)
        val expectedBlobStreak = (90.0f - 41.25f * 0.38f) * 0.15f

        assertEquals(0.0f, blobSuppressed, 1e-6f)
        assertTrue("Thin 2-px rope must pass unattenuated (>100), got $thinStreak", thinStreak > 100.0f)
        assertEquals(expectedBlobStreak, blobStreak, 0.25f)
        assertTrue("Thin rope must dominate attenuated broad blob", thinStreak > blobStreak * 8.0f)
    }

    @Test
    fun groundedFootRoiUsesLowestFootPointBelowSoleToPreventPlantarflexedToeLeakage() {
        val tracker = OpticalRopeTracker()
        val imgW = 320
        val imgH = 240
        val effW = 240
        val effH = 320
        val nv21 = ByteArray(imgW * imgH * 3 / 2) { 45 }

        // Plantarflexed foot: heel at y=220, toes (footIndex) extend down to y=245, torsoScale=70.
        // Grounded rawSubY0 = max(220, 245) + 70 * 0.02 = 246.4 -> 246, strictly below toes at y=245.
        fun makePlantarflexedPose(tsMs: Long) = PoseFrame(
            landmarks = mapOf(
                BodyLandmark.NOSE to LandmarkPoint(120f, 50f, 0.95f),
                BodyLandmark.LEFT_SHOULDER to LandmarkPoint(95f, 85f, 0.95f),
                BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(145f, 85f, 0.95f),
                BodyLandmark.LEFT_HIP to LandmarkPoint(100f, 155f, 0.95f),
                BodyLandmark.RIGHT_HIP to LandmarkPoint(140f, 155f, 0.95f),
                BodyLandmark.LEFT_HEEL to LandmarkPoint(105f, 220f, 0.95f),
                BodyLandmark.RIGHT_HEEL to LandmarkPoint(135f, 220f, 0.95f),
                BodyLandmark.LEFT_FOOT_INDEX to LandmarkPoint(105f, 245f, 0.95f),
                BodyLandmark.RIGHT_FOOT_INDEX to LandmarkPoint(135f, 245f, 0.95f)
            ),
            timestampMs = tsMs,
            imageWidth = effW,
            imageHeight = effH,
            isMirrored = false
        )

        // Warmup grounded background
        tracker.processNv21Frame(nv21, imgW, imgH, 90, effW, effH, makePlantarflexedPose(0L), isAirborne = false)

        // Paint bright moving toes at y=235..244 (below heel y=220, above sole bottom y=245).
        // With the old HEEL-only ROI (y=219..237), these toes leaked directly into the ROI.
        for (ey in 235..244) {
            for (ex in 75..165) {
                val sx = ey.coerceIn(0, imgW - 1)
                val sy = (imgH - 1 - ex).coerceIn(0, imgH - 1)
                nv21[sy * imgW + sx] = 220.toByte()
            }
        }
        val sig = tracker.processNv21Frame(nv21, imgW, imgH, 90, effW, effH, makePlantarflexedPose(100L), isAirborne = false)
        assertEquals("Plantarflexed toes above maxFootY + 0.02*torsoScale must not leak into ROI", 0f, sig.horizontalMotionEnergy, 1e-4f)
        assertFalse(sig.ropePassConfirmed)
    }

    @Test
    fun ignoresLowConfidenceLandmarksInOpticalRoiPlacement() {
        val tracker = OpticalRopeTracker()
        val imgW = 320
        val imgH = 240
        val effW = 240
        val effH = 320
        val nv21 = ByteArray(imgW * imgH * 3 / 2) { 120 }
        val lowConfPose = PoseFrame(
            landmarks = mapOf(
                BodyLandmark.NOSE to LandmarkPoint(120f, 50f, 0.05f),
                BodyLandmark.LEFT_SHOULDER to LandmarkPoint(95f, 85f, 0.05f),
                BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(145f, 85f, 0.05f),
                BodyLandmark.LEFT_HIP to LandmarkPoint(100f, 155f, 0.05f),
                BodyLandmark.RIGHT_HIP to LandmarkPoint(140f, 155f, 0.05f),
                BodyLandmark.LEFT_HEEL to LandmarkPoint(105f, 220f, 0.05f),
                BodyLandmark.RIGHT_HEEL to LandmarkPoint(135f, 220f, 0.05f),
                BodyLandmark.LEFT_ANKLE to LandmarkPoint(105f, 215f, 0.05f),
                BodyLandmark.RIGHT_ANKLE to LandmarkPoint(135f, 215f, 0.05f)
            ),
            timestampMs = 100L,
            imageWidth = effW,
            imageHeight = effH,
            isMirrored = false
        )
        val sig = tracker.processNv21Frame(nv21, imgW, imgH, 90, effW, effH, lowConfPose, isAirborne = true, heelVerticalLiftNorm = 0.06f)
        assertEquals(0, sig.verifiedPassCount)
        assertEquals(0f, sig.horizontalMotionEnergy, 1e-6f)
        assertFalse(sig.ropePassConfirmed)
    }
}
