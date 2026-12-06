package com.jumpropeai.debug

import com.jumpropeai.ai.signal.FeatureFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.nio.file.Files
import java.util.zip.GZIPInputStream
import kotlin.math.abs
import kotlin.math.sin

class ActiveLearningFixExporterTest {

    private fun buildTenSecondStream(totalMs: Long = 10_000L, stepMs: Long = 33L): List<FeatureFrame> {
        val count = (totalMs / stepMs).toInt() + 1
        return List(count) { i ->
            val ts = i * stepMs
            val phase = ts / 1000.0 * 4.0 * Math.PI
            val ch = FloatArray(FeatureFrame.NUM_CHANNELS) { c ->
                if (c < 4) {
                    (sin(phase + c * 0.25) * 0.5).toFloat()
                } else {
                    0f
                }
            }
            FeatureFrame(
                timestampMs = ts,
                channels = ch,
                torsoScalePx = 123.4f,
                legScalePx = 145.6f,
                meanDistalConf = 0.91f,
                hasWorld3D = true,
                isFrontFacing = true
            )
        }
    }

    @Test
    fun encodeSlicesStrictlyToPlusMinus1500msRoundTripsAndStaysCompact() {
        val stream = buildTenSecondStream()
        val centerMs = 5_000L

        val encoded = ActiveLearningFixExporter.encodeJvxFixBytes(
            features = stream,
            centerTimestampMs = centerMs,
            label = CorrectionLabel.MISSED_JUMP
        )
        assertNotNull("Valid +-1.5s window must encode cleanly", encoded)
        val bytes = encoded!!
        assertTrue(
            "Compressed .jvxfix payload should stay compact (<= 6144 bytes), got ${bytes.size}",
            bytes.size <= 6144
        )

        val decoded = ActiveLearningFixExporter.decodeJvxFixBytes(bytes)
        assertNotNull("Encoded .jvxfix payload must decode cleanly", decoded)
        val parsed = decoded!!
        assertEquals(ActiveLearningFixExporter.SCHEMA_VERSION, parsed.schemaVersion)
        assertEquals(CorrectionLabel.MISSED_JUMP, parsed.label)
        assertEquals(centerMs, parsed.centerTimestampMs)
        assertEquals(FeatureFrame.NUM_CHANNELS, parsed.numChannels)
        assertTrue("Expected non-empty sliced frames", parsed.features.isNotEmpty())
        assertTrue("Expected < 100 frames for +-1.5s window at 30fps", parsed.features.size < 100)

        for (frame in parsed.features) {
            assertTrue(
                "Timestamp ${frame.timestampMs} exceeds +-1500ms window around $centerMs",
                abs(frame.timestampMs - centerMs) <= 1_500L
            )
            val source = stream.first { it.timestampMs == frame.timestampMs }
            for (c in 0 until FeatureFrame.NUM_CHANNELS) {
                assertEquals(source.channels[c], frame.channels[c], 1e-6f)
            }
        }
    }

    @Test
    fun encodePreservesZeroPiiVideoOrPixelData() {
        val stream = buildTenSecondStream()
        val encoded = ActiveLearningFixExporter.encodeJvxFixBytes(
            features = stream,
            centerTimestampMs = 4_000L,
            label = CorrectionLabel.FALSE_POSITIVE
        )!!
        val rawDecompressed = GZIPInputStream(ByteArrayInputStream(encoded)).use { it.readBytes() }
        val textProbe = String(rawDecompressed, Charsets.ISO_8859_1)

        // Check header starts with JVXF magic
        assertTrue(textProbe.startsWith("JVXF"))
        // Must never contain video extensions or PII keywords
        assertFalse(textProbe.contains(".mp4", ignoreCase = true))
        assertFalse(textProbe.contains("user", ignoreCase = true))
        assertFalse(textProbe.contains("face", ignoreCase = true))
    }

    @Test
    fun exportRefusesWhenUserConsentNotConfirmedAndWritesOnlyWhenConsented() {
        val tempCache = Files.createTempDirectory("jvx_fix_noconsent").toFile()
        try {
            val stream = buildTenSecondStream()
            val denied = ActiveLearningFixExporter.writeJvxFixToDirectory(
                outputDir = tempCache,
                features = stream,
                centerTimestampMs = 5_000L,
                label = CorrectionLabel.FALSE_POSITIVE,
                userConsentConfirmed = false
            )
            assertNull("Export must return null when userConsentConfirmed == false", denied)
            val filesAfterDeny = tempCache.listFiles()?.toList().orEmpty()
            assertTrue("No .jvxfix file may be written without consent", filesAfterDeny.isEmpty())

            val approved = ActiveLearningFixExporter.writeJvxFixToDirectory(
                outputDir = tempCache,
                features = stream,
                centerTimestampMs = 5_000L,
                label = CorrectionLabel.FALSE_POSITIVE,
                userConsentConfirmed = true
            )
            assertNotNull("Export must write .jvxfix file when consented", approved)
            val outFile = approved!!
            assertTrue(outFile.exists())
            assertTrue(outFile.name.endsWith(".jvxfix"))
            assertTrue(outFile.length() <= 6144L)

            val roundTrip = ActiveLearningFixExporter.decodeJvxFixBytes(outFile.readBytes())
            assertNotNull(roundTrip)
            assertEquals(CorrectionLabel.FALSE_POSITIVE, roundTrip!!.label)
            assertTrue(roundTrip.features.size in 80..95)
        } finally {
            tempCache.deleteRecursively()
        }
    }

    @Test
    fun decodeRejectsCorruptOrTruncatedBytes() {
        assertNull(ActiveLearningFixExporter.decodeJvxFixBytes(ByteArray(0)))
        assertNull(ActiveLearningFixExporter.decodeJvxFixBytes(byteArrayOf(1, 2, 3, 4, 5)))

        val valid = ActiveLearningFixExporter.encodeJvxFixBytes(
            features = buildTenSecondStream(),
            centerTimestampMs = 5_000L,
            label = CorrectionLabel.MISSED_JUMP
        )!!
        val truncated = valid.copyOf(valid.size / 2)
        assertNull(ActiveLearningFixExporter.decodeJvxFixBytes(truncated))
    }
}
