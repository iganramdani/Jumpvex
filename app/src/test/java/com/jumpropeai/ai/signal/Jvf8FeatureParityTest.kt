package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.FeatureFrame
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.pose.PoseCapabilities
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.InputStreamReader
import java.util.EnumMap
import kotlin.math.abs

/**
 * Layer 2 (Numerical Transform Parity) verification for the 24-ch JVF8 contract.
 *
 * Loads deterministic golden vectors generated directly by `training/vm_pipeline/extract_poses.py`
 * (`app/src/test/resources/jvf8_golden_vectors.tsv`) and compares every channel produced by
 * Kotlin `KinematicSignalExtractor` against Python.
 *
 * Also contains catching regression tests for Wave 4A findings W4A-01 and W4A-02.
 */
class Jvf8FeatureParityTest {

    private companion object {
        const val EFF_W = 480
        const val EFF_H = 640
        const val TORSO_PX = 120f
        const val STRICT_TOL = 0.025f
        // Foot channels filtered via 16-frame rolling One-Euro window in Kotlin vs full-sequence in Python
        const val ONE_EURO_REGIME_TOL = 0.20f
        val ONE_EURO_CHANNELS = setOf(2, 3, 4, 8, 9, 18)
    }

    @Test
    fun kotlin24ChJvf8MatchesPythonExtractPosesGoldenVectors() {
        val stream = javaClass.classLoader?.getResourceAsStream("jvf8_golden_vectors.tsv")
        assertNotNull("Golden vector resource jvf8_golden_vectors.tsv must exist", stream)

        val caps = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = true,
            maxFpsTarget = 30,
            backendName = "GOLDEN_PARITY_3D"
        )
        val extractor = KinematicSignalExtractor()
        var frameCount = 0

        BufferedReader(InputStreamReader(stream!!, Charsets.UTF_8)).use { reader ->
            var line: String?
            while (reader.readLine().also { line = it } != null) {
                val trimmed = line!!.trim()
                if (trimmed.isEmpty() || trimmed.startsWith("#") || trimmed.startsWith("ts_ms")) {
                    continue
                }
                val cols = trimmed.split("\t")
                assertEquals("Expected 3 TSV columns", 3, cols.size)
                val tsMs = cols[0].toLong()

                val landmarks = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
                for (tok in cols[1].split(";")) {
                    val kv = tok.split(":")
                    val lm = BodyLandmark.valueOf(kv[0])
                    val nums = kv[1].split(",")
                    val x = nums[0].toFloat()
                    val y = nums[1].toFloat()
                    val c = nums[2].toFloat()
                    val zPx = nums[3].toFloat()
                    landmarks[lm] = LandmarkPoint(
                        x = x,
                        y = y,
                        confidence = c,
                        z = zPx,
                        normalizedX = x / EFF_W.toFloat(),
                        normalizedY = y / EFF_H.toFloat(),
                        torsoNormalizedZ = (zPx / TORSO_PX).coerceIn(-3f, 3f)
                    )
                }

                val expected = cols[2].split(",").map { it.toFloat() }
                assertEquals("Expected 24 JVF8 golden channels", FeatureFrame.NUM_CHANNELS, expected.size)

                val pose = PoseFrame(
                    landmarks = landmarks,
                    timestampMs = tsMs,
                    imageWidth = EFF_W,
                    imageHeight = EFF_H,
                    isMirrored = false,
                    capabilities = caps
                )
                val actual = extractor.extract(
                    frame = pose,
                    timestampNs = tsMs * 1_000_000L
                )

                assertEquals(FeatureFrame.NUM_CHANNELS, actual.channels.size)
                for (ch in 0 until FeatureFrame.NUM_CHANNELS) {
                    val got = actual.channels[ch]
                    val exp = expected[ch]
                    assertTrue("Frame $frameCount ch[$ch] must be finite, got=$got", got.isFinite())
                    val tol = if (ch in ONE_EURO_CHANNELS) ONE_EURO_REGIME_TOL else STRICT_TOL
                    val diff = abs(got - exp)
                    assertTrue(
                        "Frame $frameCount ch[$ch] (${KinematicSignalExtractor.CHANNEL_NAMES[ch]}) parity drift: " +
                            "kotlin=$got python=$exp diff=$diff tol=$tol",
                        diff <= tol
                    )
                }
                frameCount++
            }
        }
        assertEquals("Expected 30 golden frames", 30, frameCount)
    }

    @Test
    fun w4a01_nanTorsoNormalizedZDoesNotPoisonCh12() {
        val extractor = KinematicSignalExtractor()
        val caps = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = true,
            maxFpsTarget = 30,
            backendName = "TEST_3D"
        )
        val lms = mapOf(
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(200f, 180f, 0.95f),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(280f, 180f, 0.95f),
            BodyLandmark.LEFT_HIP to LandmarkPoint(210f, 300f, 0.95f),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(270f, 300f, 0.95f),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(206f, 480f, 0.95f),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(274f, 480f, 0.95f),
            BodyLandmark.LEFT_WRIST to LandmarkPoint(160f, 290f, 0.95f, torsoNormalizedZ = Float.NaN),
            BodyLandmark.RIGHT_WRIST to LandmarkPoint(320f, 290f, 0.95f, torsoNormalizedZ = 0.4f)
        )
        val out = extractor.extract(
            frame = PoseFrame(lms, 0L, EFF_W, EFF_H, false, caps),
            timestampNs = 0L
        )
        assertTrue("ch[12] must stay finite even with NaN torsoNormalizedZ", out.channels[12].isFinite())
        assertTrue("ch[12] must stay within [-2.5, 2.5]", out.channels[12] in -2.5f..2.5f)
    }

    @Test
    fun w4a02_nanDistalConfidenceDoesNotPoisonCh15OrMeanDistalConf() {
        val extractor = KinematicSignalExtractor()
        val lms = mapOf(
            BodyLandmark.LEFT_SHOULDER to LandmarkPoint(200f, 180f, 0.95f),
            BodyLandmark.RIGHT_SHOULDER to LandmarkPoint(280f, 180f, 0.95f),
            BodyLandmark.LEFT_HIP to LandmarkPoint(210f, 300f, 0.95f),
            BodyLandmark.RIGHT_HIP to LandmarkPoint(270f, 300f, 0.95f),
            BodyLandmark.LEFT_ANKLE to LandmarkPoint(206f, 480f, Float.NaN),
            BodyLandmark.RIGHT_ANKLE to LandmarkPoint(274f, 480f, 0.92f),
            BodyLandmark.LEFT_WRIST to LandmarkPoint(160f, 290f, 0.88f),
            BodyLandmark.RIGHT_WRIST to LandmarkPoint(320f, 290f, Float.POSITIVE_INFINITY)
        )
        val out = extractor.extract(
            frame = PoseFrame(lms, 33L, EFF_W, EFF_H, false),
            timestampNs = 33_000_000L
        )
        assertTrue("ch[15] must stay finite when distal confidence is NaN/Inf", out.channels[15].isFinite())
        assertTrue("ch[15] must stay in [0, 1]", out.channels[15] in 0f..1f)
        assertTrue("meanDistalConf must stay finite", out.meanDistalConf.isFinite())
        assertEquals(0.45f, out.channels[15], 1e-4f)
    }
}
