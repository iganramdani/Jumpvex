package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.max
import kotlin.math.min

class KinematicSignalExtractorOneEuroTest {

    private fun makePoseFrame(
        timestampMs: Long,
        hipY: Float = 300f,
        leftAnkleY: Float = 480f,
        rightAnkleY: Float = 480f,
        leftHeelY: Float = 490f,
        rightHeelY: Float = 490f,
        leftToeY: Float = 496f,
        rightToeY: Float = 496f
    ): PoseFrame {
        val landmarks = mapOf(
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(200f, hipY - 120f, 0.95f),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(280f, hipY - 120f, 0.95f),
            BodyLandmark.LEFT_HIP to LandmarkPoint(210f, hipY, 0.95f),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(270f, hipY, 0.95f),
            BodyLandmark.LEFT_KNEE to LandmarkPoint(210f, hipY + 90f, 0.95f),
            BodyLandmark.RIGHT_KNEE to LandmarkPoint(270f, hipY + 90f, 0.95f),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(210f, leftAnkleY, 0.95f),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(270f, rightAnkleY, 0.95f),
            BodyLandmark.LEFT_HEEL to LandmarkPoint(208f, leftHeelY, 0.95f),
            BodyLandmark.RIGHT_HEEL to LandmarkPoint(272f, rightHeelY, 0.95f),
            BodyLandmark.LEFT_FOOT_INDEX to LandmarkPoint(214f, leftToeY, 0.95f),
            BodyLandmark.RIGHT_FOOT_INDEX to LandmarkPoint(266f, rightToeY, 0.95f)
        )
        return PoseFrame(
            landmarks = landmarks,
            timestampMs = timestampMs,
            imageWidth = 480,
            imageHeight = 640,
            isMirrored = false
        )
    }

    @Test
    fun oneEuroFilterReducesStandingAnkleAndHeelJitter() {
        val extractor = KinematicSignalExtractor()
        var minAnkleCh = Float.POSITIVE_INFINITY
        var maxAnkleCh = Float.NEGATIVE_INFINITY
        var minPitchCh = Float.POSITIVE_INFINITY
        var maxPitchCh = Float.NEGATIVE_INFINITY

        val jitterPx = 6.0f
        for (i in 0 until 30) {
            val sign = if (i % 2 == 0) 1f else -1f
            val tsNs = i * KinematicSignalExtractor.NOMINAL_DT_NS
            val frame = makePoseFrame(
                timestampMs = tsNs / 1_000_000L,
                leftAnkleY = 480f + sign * jitterPx,
                rightAnkleY = 480f + sign * jitterPx,
                leftHeelY = 490f + sign * jitterPx,
                rightHeelY = 490f + sign * jitterPx
            )
            val feat = extractor.extract(frame, timestampNs = tsNs)
            if (i >= 10) {
                minAnkleCh = min(minAnkleCh, feat.channels[2])
                maxAnkleCh = max(maxAnkleCh, feat.channels[2])
                minPitchCh = min(minPitchCh, feat.channels[8])
                maxPitchCh = max(maxPitchCh, feat.channels[8])
            }
        }

        // Raw unfiltered peak-to-peak: ankle = 12/180 = 0.0667, foot pitch = 12/120 = 0.10
        val ankleP2P = maxAnkleCh - minAnkleCh
        val pitchP2P = maxPitchCh - minPitchCh
        assertTrue(
            "Expected One-Euro filter to damp standing ankle jitter (< 0.036), got $ankleP2P",
            ankleP2P < 0.036f
        )
        assertTrue(
            "Expected One-Euro filter to damp standing heel/foot-pitch jitter (< 0.055), got $pitchP2P",
            pitchP2P < 0.055f
        )
    }

    @Test
    fun oneEuroFilterPreservesFastJumpPeakWithoutHeavyLag() {
        val extractor = KinematicSignalExtractor()
        // Warm up 10 frames standing still
        for (i in 0 until 10) {
            val tsNs = i * KinematicSignalExtractor.NOMINAL_DT_NS
            extractor.extract(makePoseFrame(tsNs / 1_000_000L), timestampNs = tsNs)
        }
        // Fast jump: ankle lifts 54 px (0.30 legScale) over 3 frames
        val jumpOffsets = floatArrayOf(18f, 38f, 54f, 36f, 12f, 0f)
        var peakAnkleCh = 0f
        for (j in jumpOffsets.indices) {
            val idx = 10 + j
            val tsNs = idx * KinematicSignalExtractor.NOMINAL_DT_NS
            val y = 480f - jumpOffsets[j]
            val feat = extractor.extract(
                makePoseFrame(tsNs / 1_000_000L, leftAnkleY = y, rightAnkleY = y),
                timestampNs = tsNs
            )
            peakAnkleCh = max(peakAnkleCh, feat.channels[2])
        }
        assertTrue(
            "Expected One-Euro filter to preserve fast jump peak (>= 0.18), got $peakAnkleCh",
            peakAnkleCh >= 0.18f
        )
    }

    @Test
    fun oneEuroFilterGuardsZeroDtAndReset() {
        val extractor = KinematicSignalExtractor()
        val f0 = extractor.extract(makePoseFrame(100L, leftAnkleY = 480f), timestampNs = 100_000_000L)
        // Duplicate timestamp (dt = 0)
        val f1 = extractor.extract(makePoseFrame(100L, leftAnkleY = 470f), timestampNs = 100_000_000L)
        assertTrue(f0.channels.all { it.isFinite() })
        assertTrue(f1.channels.all { it.isFinite() })

        extractor.reset()
        val f2 = extractor.extract(makePoseFrame(200L, leftAnkleY = 480f), timestampNs = 200_000_000L)
        assertTrue(f2.channels.all { it.isFinite() })
    }
}
