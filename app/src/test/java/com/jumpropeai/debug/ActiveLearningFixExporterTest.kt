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

    @Test
    fun p1_18_sessionDiagnosticLoggerEnforcesChunkBufferCapCsvCapLruCapAndUnwritableSafety() {
        // 1. Unbound chunkBuffer cap (activeCacheFile == null) must never exceed configured cap
        val unboundCap = 512
        val unboundLogger = SessionDiagnosticLogger(maxCsvBytes = 4096L, maxUnboundBufferChars = unboundCap)
        for (i in 0 until 100) {
            unboundLogger.recordFrame(
                tsMs = i * 33L,
                fps = 30,
                aiUs = 1200,
                heapMb = 64,
                jumps = i,
                isAirborne = i % 2 == 0,
                moveName = "REGULAR",
                formScore = 90,
                bpm = 140,
                syncPct = 85,
                shRatio = 1.0f,
                ankSep = 0.2f,
                ankDy = 0.1f,
                knAsym = 0.05f,
                vLxTimesVRx = 0.1f,
                hipVx = 0.01f,
                hipStd = 0.005f,
                lPitch = 0.2f,
                rPitch = 0.2f,
                vYawL = 0.1f,
                vYawR = 0.1f
            )
        }
        assertTrue(
            "Unbound chunkBuffer must stay <= $unboundCap chars, got ${unboundLogger.bufferedCharCountForTest()}",
            unboundLogger.bufferedCharCountForTest() <= unboundCap
        )
        assertTrue(unboundLogger.bufferedCharCountForTest() > 0)

        // 2. CSV size cap enforced cleanly on disk
        val tempDir = Files.createTempDirectory("jvx_p1_18_diag").toFile()
        try {
            val csvCap = 512L
            val boundedLogger = SessionDiagnosticLogger(maxCsvBytes = csvCap, maxUnboundBufferChars = 4096)
            val file = boundedLogger.startSessionInDir(tempDir, "# hdr\n", filePrefix = "CapTest")
            for (i in 0 until 120) {
                boundedLogger.recordFrame(
                    tsMs = i * 33L,
                    fps = 30,
                    aiUs = 1000,
                    heapMb = 64,
                    jumps = i,
                    isAirborne = false,
                    moveName = "REGULAR",
                    formScore = 88,
                    bpm = 135,
                    syncPct = 80,
                    shRatio = 1.0f,
                    ankSep = 0.2f,
                    ankDy = 0.1f,
                    knAsym = 0.05f,
                    vLxTimesVRx = 0.1f,
                    hipVx = 0.01f,
                    hipStd = 0.005f,
                    lPitch = 0.2f,
                    rPitch = 0.2f,
                    vYawL = 0.1f,
                    vYawR = 0.1f
                )
            }
            boundedLogger.flushPendingForTest()
            assertTrue("CSV file must be written", file.exists())
            assertTrue("CSV file size ${file.length()} must stay <= $csvCap bytes", file.length() <= csvCap)

            // 3. Unwritable path (file blocking parent directory) must NOT throw
            val blockingFile = java.io.File(tempDir, "not_a_dir").apply { writeText("blocker") }
            val unwritableDir = java.io.File(blockingFile, "nested")
            val unwritableLogger = SessionDiagnosticLogger()
            unwritableLogger.startSessionInDir(unwritableDir, "# hdr\n", filePrefix = "Unwritable")
            unwritableLogger.recordFrame(
                tsMs = 33L,
                fps = 30,
                aiUs = 1000,
                heapMb = 64,
                jumps = 1,
                isAirborne = true,
                moveName = "REGULAR",
                formScore = 90,
                bpm = 120,
                syncPct = 75,
                shRatio = 1.0f,
                ankSep = 0.2f,
                ankDy = 0.1f,
                knAsym = 0.05f,
                vLxTimesVRx = 0.1f,
                hipVx = 0.01f,
                hipStd = 0.005f,
                lPitch = 0.2f,
                rPitch = 0.2f,
                vYawL = 0.1f,
                vYawR = 0.1f
            )
            unwritableLogger.flushPendingForTest()

            // 4. Shared cache LRU byte cap evicts oldest files first
            val cacheDir = java.io.File(tempDir, "shared_cards").apply { mkdirs() }
            val nowMs = 10_000_000L
            val fOld = java.io.File(cacheDir, "old.mp4").apply {
                writeBytes(ByteArray(100))
                setLastModified(nowMs - 3_000L)
            }
            val fMid = java.io.File(cacheDir, "mid.mp4").apply {
                writeBytes(ByteArray(100))
                setLastModified(nowMs - 2_000L)
            }
            val fNew = java.io.File(cacheDir, "new.mp4").apply {
                writeBytes(ByteArray(100))
                setLastModified(nowMs - 1_000L)
            }
            SessionDiagnosticLogger.pruneSharedCacheDir(
                shareDir = cacheDir,
                nowMs = nowMs,
                maxAgeMs = 60_000L,
                maxTotalBytes = 150L
            )
            assertFalse("Oldest file should be evicted by LRU byte cap", fOld.exists())
            assertFalse("Second oldest file should be evicted to fit <= 150 bytes", fMid.exists())
            assertTrue("Newest file must be preserved", fNew.exists())
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
