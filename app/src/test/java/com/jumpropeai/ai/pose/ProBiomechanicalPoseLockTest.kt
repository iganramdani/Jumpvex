package com.jumpropeai.ai.pose

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.EnumMap
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin

class ProBiomechanicalPoseLockTest {

    private fun makePoint(x: Float, y: Float, conf: Float, w: Int = 640, h: Int = 480): LandmarkPoint {
        return LandmarkPoint(
            x = x,
            y = y,
            confidence = conf,
            z = 0f,
            normalizedX = x / w.toFloat(),
            normalizedY = y / h.toFloat(),
            torsoNormalizedZ = 0f
        )
    }

    private fun makePoseFrame(
        tsMs: Long,
        points: Map<BodyLandmark, LandmarkPoint>,
        w: Int = 640,
        h: Int = 480
    ): PoseFrame {
        val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
        map.putAll(points)
        return PoseFrame(
            landmarks = map,
            timestampMs = tsMs,
            imageWidth = w,
            imageHeight = h,
            isMirrored = false
        )
    }

    @Test
    fun dynamicPersonCropperComputesMarginClampsAndResetsOnSceneBreak() {
        val cropper = ProBiomechanicalPoseLock.DynamicPersonCropper(
            marginRatio = 0.25f,
            emaAlpha = 0.30f,
            sceneBreakJumpRatio = 0.35f
        )

        val frame1 = makePoseFrame(
            tsMs = 0L,
            points = mapOf(
                BodyLandmark.NOSE to makePoint(200f, 120f, 0.95f),
                BodyLandmark.LEFT_SHOULDER to makePoint(170f, 160f, 0.92f),
                BodyLandmark.RIGHT_SHOULDER to makePoint(230f, 160f, 0.92f),
                BodyLandmark.LEFT_ANKLE to makePoint(180f, 360f, 0.90f),
                BodyLandmark.RIGHT_ANKLE to makePoint(220f, 360f, 0.90f)
            )
        )
        val crop1 = cropper.update(frame1, 640, 480)
        assertNotNull(crop1)
        crop1!!
        assertTrue(crop1.left >= 0 && crop1.top >= 0)
        assertTrue(crop1.right <= 640 && crop1.bottom <= 480)
        // Must contain all high-confidence landmarks with margin
        assertTrue(crop1.left < 170 && crop1.right > 230)
        assertTrue(crop1.top < 120 && crop1.bottom > 360)

        // Small shift -> EMA smooths gradually
        val frame2 = makePoseFrame(
            tsMs = 33L,
            points = mapOf(
                BodyLandmark.NOSE to makePoint(220f, 120f, 0.95f),
                BodyLandmark.LEFT_SHOULDER to makePoint(190f, 160f, 0.92f),
                BodyLandmark.RIGHT_SHOULDER to makePoint(250f, 160f, 0.92f),
                BodyLandmark.LEFT_ANKLE to makePoint(200f, 360f, 0.90f),
                BodyLandmark.RIGHT_ANKLE to makePoint(240f, 360f, 0.90f)
            )
        )
        val crop2 = cropper.update(frame2, 640, 480)!!
        assertTrue("EMA should move smoothly toward new center", crop2.left > crop1.left && crop2.left < crop1.left + 20)

        // Large jump (>35% of frame width) -> scene break resets EMA immediately
        val frame3 = makePoseFrame(
            tsMs = 66L,
            points = mapOf(
                BodyLandmark.NOSE to makePoint(520f, 120f, 0.95f),
                BodyLandmark.LEFT_SHOULDER to makePoint(490f, 160f, 0.92f),
                BodyLandmark.RIGHT_SHOULDER to makePoint(550f, 160f, 0.92f),
                BodyLandmark.LEFT_ANKLE to makePoint(500f, 360f, 0.90f),
                BodyLandmark.RIGHT_ANKLE to makePoint(540f, 360f, 0.90f)
            )
        )
        val crop3 = cropper.update(frame3, 640, 480)!!
        assertTrue("Scene break must snap crop to cover x=550", crop3.right >= 550)
        assertTrue("Crop must remain clamped within frame bounds", crop3.right <= 640 && crop3.left >= 0)
    }

    @Test
    fun dynamicPersonCropperRemapsCroppedLandmarksToFullImage() {
        val crop = ProBiomechanicalPoseLock.CropRect(left = 100, top = 60, width = 320, height = 240)
        val croppedPose = makePoseFrame(
            tsMs = 100L,
            points = mapOf(BodyLandmark.LEFT_ANKLE to makePoint(50f, 180f, 0.9f, 320, 240)),
            w = 320,
            h = 240
        )
        val remapped = ProBiomechanicalPoseLock.DynamicPersonCropper.remapPoseFrameToFullImage(
            croppedFrame = croppedPose,
            crop = crop,
            fullWidth = 640,
            fullHeight = 480
        )
        val ankle = remapped.landmarks[BodyLandmark.LEFT_ANKLE]!!
        assertEquals(150f, ankle.x, 1e-4f)
        assertEquals(240f, ankle.y, 1e-4f)
        assertEquals(150f / 640f, ankle.normalizedX, 1e-4f)
        assertEquals(240f / 480f, ankle.normalizedY, 1e-4f)
    }

    @Test
    fun rtsZeroPhaseKalmanPreservesHighConfidencePhaseAndInterpolatesOcclusion() {
        val n = 45
        val frames = ArrayList<PoseFrame>(n)
        val groundTruthY = FloatArray(n)

        // Smooth sinusoidal vertical jump trajectory at 30 FPS with a 3-frame occlusion at frames 20..22
        for (i in 0 until n) {
            val t = i / 30f
            val yTrue = 300f - 45f * sin(2.0 * PI * 1.8 * t).toFloat()
            groundTruthY[i] = yTrue
            val occluded = i in 20..22
            val pts = if (occluded) {
                mapOf(BodyLandmark.LEFT_ANKLE to makePoint(200f, 460f, 0.05f))
            } else {
                mapOf(BodyLandmark.LEFT_ANKLE to makePoint(200f, yTrue, 0.96f))
            }
            frames.add(makePoseFrame(tsMs = i * 33L, points = pts))
        }

        val smoothed = ProBiomechanicalPoseLock.rtsZeroPhaseKalmanSmooth(frames)
        assertEquals(n, smoothed.size)

        // Verify zero phase lag on high-confidence peak (minimum Y)
        var rawMinIdx = 0
        var smoothMinIdx = 0
        for (i in 0 until 18) {
            if (groundTruthY[i] < groundTruthY[rawMinIdx]) rawMinIdx = i
            val sy = smoothed[i].landmarks[BodyLandmark.LEFT_ANKLE]!!.y
            val bestSy = smoothed[smoothMinIdx].landmarks[BodyLandmark.LEFT_ANKLE]!!.y
            if (sy < bestSy) smoothMinIdx = i
        }
        assertEquals("RTS zero-phase smoother must introduce 0-frame lag on high-conf peaks", rawMinIdx, smoothMinIdx)

        // Verify high-confidence frames stay very close to raw coordinates
        for (i in 2..15) {
            val sy = smoothed[i].landmarks[BodyLandmark.LEFT_ANKLE]!!.y
            assertTrue("High-conf frame $i drifted too far: ${abs(sy - groundTruthY[i])}", abs(sy - groundTruthY[i]) < 2.0f)
        }

        // Verify 3-frame occlusion (frames 20..22) is smoothly recovered near ground truth (far from corrupted 460px)
        for (i in 20..22) {
            val sy = smoothed[i].landmarks[BodyLandmark.LEFT_ANKLE]!!.y
            assertTrue("Occluded frame $i should recover near ground truth, err=${abs(sy - groundTruthY[i])}", abs(sy - groundTruthY[i]) < 10.0f)
        }
    }

    @Test
    fun globalBoneLengthLockCalibratesMedianAndClampsOutlierDistalJoints() {
        val frames = ArrayList<PoseFrame>(10)
        // 9 clean frames with exact 100px femur (LEFT_HIP -> LEFT_KNEE) and 100px tibia (LEFT_KNEE -> LEFT_ANKLE)
        for (i in 0 until 9) {
            frames.add(
                makePoseFrame(
                    tsMs = i * 33L,
                    points = mapOf(
                        BodyLandmark.LEFT_HIP to makePoint(200f, 150f, 0.95f),
                        BodyLandmark.LEFT_KNEE to makePoint(200f, 250f, 0.95f),
                        BodyLandmark.LEFT_ANKLE to makePoint(200f, 350f, 0.95f)
                    )
                )
            )
        }
        // Frame 9 has a massive +80% stretch outlier on LEFT_KNEE (180px instead of 100px) with low confidence
        frames.add(
            makePoseFrame(
                tsMs = 9 * 33L,
                points = mapOf(
                    BodyLandmark.LEFT_HIP to makePoint(200f, 150f, 0.95f),
                    BodyLandmark.LEFT_KNEE to makePoint(200f, 330f, 0.40f),
                    BodyLandmark.LEFT_ANKLE to makePoint(200f, 430f, 0.90f)
                )
            )
        )

        val locked = ProBiomechanicalPoseLock.calibrateAndEnforceGlobalBoneLengths(frames)
        // Clean frame 0 remains untouched
        assertEquals(250f, locked[0].landmarks[BodyLandmark.LEFT_KNEE]!!.y, 1e-3f)

        // Outlier frame 9 femur must be pulled back to locked 100px length (y = 250)
        val hip9 = locked[9].landmarks[BodyLandmark.LEFT_HIP]!!
        val knee9 = locked[9].landmarks[BodyLandmark.LEFT_KNEE]!!
        val femurLen = hypot((knee9.x - hip9.x).toDouble(), (knee9.y - hip9.y).toDouble()).toFloat()
        assertEquals(100f, femurLen, 1.0f)
    }

    @Test
    fun groundPlaneFloorLockClampsHardLandingSinkBelowFloor() {
        val frames = ArrayList<PoseFrame>(20)
        // 19 frames grounded or airborne with floor at Y = 400
        for (i in 0 until 19) {
            val y = if (i % 2 == 0) 400f else 360f
            frames.add(
                makePoseFrame(
                    tsMs = i * 33L,
                    points = mapOf(
                        BodyLandmark.LEFT_ANKLE to makePoint(200f, y, 0.92f),
                        BodyLandmark.RIGHT_ANKLE to makePoint(240f, y, 0.92f)
                    )
                )
            )
        }
        // Frame 19 suffers severe motion-blur sink down to Y = 445
        frames.add(
            makePoseFrame(
                tsMs = 19 * 33L,
                points = mapOf(
                    BodyLandmark.LEFT_ANKLE to makePoint(200f, 445f, 0.85f),
                    BodyLandmark.RIGHT_ANKLE to makePoint(240f, 442f, 0.85f)
                )
            )
        )

        val clamped = ProBiomechanicalPoseLock.enforceGroundPlaneFloorLock(frames)
        val leftY = clamped[19].landmarks[BodyLandmark.LEFT_ANKLE]!!.y
        val rightY = clamped[19].landmarks[BodyLandmark.RIGHT_ANKLE]!!.y
        assertTrue("Left ankle must be clamped to <= ~402px floor, got $leftY", leftY <= 403f)
        assertTrue("Right ankle must be clamped to <= ~402px floor, got $rightY", rightY <= 403f)
    }

    @Test
    fun sparseLkJvmFallbackTracksSynthetic2dTranslationAndRejectsFlatPatch() {
        val w = 48
        val h = 48
        val prevY = ByteArray(w * h) { 128.toByte() }
        val currY = ByteArray(w * h) { 128.toByte() }

        fun pattern(x: Float, y: Float): Byte {
            val v = 128.0 +
                55.0 * sin(x * 0.35) * cos(y * 0.35) +
                40.0 * cos((x + y) * 0.28)
            return v.coerceIn(0.0, 255.0).roundToInt().toByte()
        }

        for (r in 0 until h) {
            for (c in 18 until w) {
                prevY[r * w + c] = pattern(c.toFloat(), r.toFloat())
                currY[r * w + c] = pattern(c.toFloat() - 2.0f, r.toFloat() + 1.0f)
            }
        }

        val ptsXY = floatArrayOf(32f, 24f, 8f, 8f, Float.NaN, 12f)
        val outXY = FloatArray(6)
        val outStatus = FloatArray(3)
        val tracked = JumpvexNativeBridge.sparseLkTrack(
            prevY = prevY,
            currY = currY,
            width = w,
            height = h,
            ptsXY = ptsXY,
            outXY = outXY,
            outStatus = outStatus,
            winRadius = 4,
            maxIters = 5
        )
        assertEquals(1, tracked)
        assertEquals(1.0f, outStatus[0], 1e-5f)
        assertEquals(34.0f, outXY[0], 0.25f)
        assertEquals(23.0f, outXY[1], 0.25f)
        assertEquals(0.0f, outStatus[1], 1e-5f)
        assertEquals(0.0f, outStatus[2], 1e-5f)
    }

    @Test
    fun sparseLkOcclusionFallbackRecoversOccludedJointUpToMaxStreak() {
        val w = 48
        val h = 48
        val prevY = ByteArray(w * h)
        val currY = ByteArray(w * h)
        for (r in 0 until h) {
            for (c in 0 until w) {
                val p0 = (128.0 + 55.0 * sin(c * 0.35) * cos(r * 0.35) + 40.0 * cos((c + r) * 0.28))
                    .coerceIn(0.0, 255.0).roundToInt().toByte()
                val p1 = (128.0 + 55.0 * sin((c - 2.0) * 0.35) * cos((r + 1.0) * 0.35) + 40.0 * cos((c - 2.0 + r + 1.0) * 0.28))
                    .coerceIn(0.0, 255.0).roundToInt().toByte()
                prevY[r * w + c] = p0
                currY[r * w + c] = p1
            }
        }

        val prevFrame = makePoseFrame(0L, mapOf(BodyLandmark.LEFT_WRIST to makePoint(24f, 24f, 0.90f, w, h)), w, h)
        val occludedCurr = makePoseFrame(33L, mapOf(BodyLandmark.LEFT_WRIST to makePoint(10f, 10f, 0.10f, w, h)), w, h)
        val streaks = IntArray(BodyLandmark.values().size)

        val recovered = ProBiomechanicalPoseLock.applySparseLkOcclusionFallback(
            prevY = prevY,
            currY = currY,
            width = w,
            height = h,
            prevFrame = prevFrame,
            currFrame = occludedCurr,
            consecutiveOcclusionCounts = streaks
        )
        val wrist = recovered.landmarks[BodyLandmark.LEFT_WRIST]!!
        assertEquals(26.0f, wrist.x, 0.25f)
        assertEquals(23.0f, wrist.y, 0.25f)
        assertTrue(wrist.confidence >= 0.32f)
        assertEquals(1, streaks[BodyLandmark.LEFT_WRIST.ordinal])
    }

    @Test
    fun processVideoSequencePreservesExactFrameCountAndTimestamps() {
        val frames = List(12) { idx ->
            makePoseFrame(
                tsMs = 1000L + idx * 33L,
                points = mapOf(
                    BodyLandmark.LEFT_HIP to makePoint(200f, 150f, 0.9f),
                    BodyLandmark.LEFT_KNEE to makePoint(200f, 250f, 0.9f),
                    BodyLandmark.LEFT_ANKLE to makePoint(200f, 350f, 0.9f)
                )
            )
        }
        val processed = ProBiomechanicalPoseLock.processVideoSequence(frames)
        assertEquals(frames.size, processed.size)
        for (i in frames.indices) {
            assertEquals(frames[i].timestampMs, processed[i].timestampMs)
        }
    }
}
