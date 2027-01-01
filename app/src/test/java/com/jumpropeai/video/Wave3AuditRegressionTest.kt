package com.jumpropeai.video

import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.LiveCausalJvx10Core
import com.jumpropeai.ai.temporal.LiveTemporalLoader
import com.jumpropeai.ai.temporal.MiniVarCacheStore
import com.jumpropeai.ai.temporal.MiniVarDecisionGate
import com.jumpropeai.ai.temporal.MiniVarEvidenceCollector
import com.jumpropeai.ai.temporal.MiniVarStatus
import com.jumpropeai.ai.temporal.ModelCalibrationMeta
import com.jumpropeai.ai.temporal.TemporalOutput
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

/**
 * Wave 3 forensic bug-hunting regression & catching tests covering `video/` and `ai/temporal/`
 * (W3-01, W3-03, W3-04, W3-05, W3-06, W3-07, W3-09, W3-10, W3-12).
 */
class Wave3AuditRegressionTest {

    @Test
    fun w3_01_oddDimensionYuv420CopyNeverOverrunsOrCorruptsRows() {
        val cases = listOf(
            intArrayOf(480, 853, 480, 852),
            intArrayOf(180, 319, 180, 318),
            intArrayOf(181, 319, 180, 318)
        )
        for (c in cases) {
            val srcW = c[0]
            val srcH = c[1]
            val outW = c[2]
            val outH = c[3]
            val yRowStride = srcW + 7 // Unaligned row stride
            val yBytes = ByteArray(srcH * yRowStride) { idx ->
                val row = idx / yRowStride
                val col = idx % yRowStride
                ((row * 13 + col * 5) and 0xFF).toByte()
            }
            val uvW = (srcW + 1) / 2
            val uvH = (srcH + 1) / 2
            val uvRowStride = uvW * 2 + 4
            val vBytes = ByteArray(uvH * uvRowStride) { idx -> ((idx * 3 + 17) and 0xFF).toByte() }
            val uBytes = ByteArray(uvH * uvRowStride) { idx -> ((idx * 7 + 41) and 0xFF).toByte() }

            val out = ByteArray(outW * outH * 3 / 2)
            VideoJumpAnalyzer.copyYuv420PlanesToNv21(
                srcWidth = srcW,
                srcHeight = srcH,
                outW = outW,
                outH = outH,
                yBuf = ByteBuffer.wrap(yBytes),
                yRowStride = yRowStride,
                yPixelStride = 1,
                uBuf = ByteBuffer.wrap(uBytes),
                uRowStride = uvRowStride,
                uPixelStride = 2,
                vBuf = ByteBuffer.wrap(vBytes),
                vRowStride = uvRowStride,
                vPixelStride = 2,
                out = out
            )

            // Verify first and last Y row exactness
            for (row in intArrayOf(0, outH / 2, outH - 1)) {
                for (col in intArrayOf(0, outW / 2, outW - 1)) {
                    val expected = yBytes[row * yRowStride + col]
                    val actual = out[row * outW + col]
                    assertEquals("Y mismatch at ($row,$col) for ${srcW}x$srcH", expected, actual)
                }
            }

            // Verify first and last interleaved VU pair exactness
            val uvBase = outW * outH
            val chromaH = outH / 2
            val chromaW = outW / 2
            for (row in intArrayOf(0, chromaH - 1)) {
                for (col in intArrayOf(0, chromaW - 1)) {
                    val outIdx = uvBase + (row * chromaW + col) * 2
                    assertEquals(vBytes[row * uvRowStride + col * 2], out[outIdx])
                    assertEquals(uBytes[row * uvRowStride + col * 2], out[outIdx + 1])
                }
            }
        }
    }

    @Test
    fun w3_03_eyeScaleConfidenceNormalizesAcross320pAnd720p() {
        // On 180x320 Heavy VAR, a close-up athlete has torsoPx ~76px (24% of frame height)
        val heavyVarConf = MiniVarEvidenceCollector.computeEyeScaleConfidence(torsoPx = 76f, frameHeightPx = 320f)
        assertTrue(
            "320p close-up athlete must clear 0.35 eyesVeto floor, got $heavyVarConf",
            heavyVarConf >= 0.35f
        )

        // Wide-shot athlete on 320p (~20px torso) must stay below 0.35 to keep Wide-Shot Protection
        val wideShotConf = MiniVarEvidenceCollector.computeEyeScaleConfidence(torsoPx = 20f, frameHeightPx = 320f)
        assertTrue("Wide-shot 320p athlete should be < 0.15, got $wideShotConf", wideShotConf < 0.15f)

        // 720p baseline parity: (118 - 48) / 140 = 0.50
        val hdConf = MiniVarEvidenceCollector.computeEyeScaleConfidence(torsoPx = 118f, frameHeightPx = 720f)
        assertEquals(0.50f, hdConf, 1e-4f)
    }

    @Test
    fun w3_04_sidecarWriterRejectsNonFiniteAndPreservesExistingValidCache() {
        val tempDir = Files.createTempDirectory("jvx_w3_04").toFile()
        try {
            val file = SidecarTelemetryCache.sidecarFileForVideo(tempDir, "long_clip.mp4")
            val fp = VideoContentFingerprint(fileSizeBytes = 123_456L, durationMs = 15_000L, sampleHash64 = 999L)
            val validFrames = List(5) { i ->
                FeatureFrame(
                    timestampMs = i * 33L,
                    channels = FloatArray(FeatureFrame.NUM_CHANNELS) { 0.25f },
                    torsoScalePx = 100f,
                    legScalePx = 120f,
                    meanDistalConf = 0.9f,
                    hasWorld3D = true,
                    isFrontFacing = false
                )
            }
            assertTrue(SidecarTelemetryCache.writeSidecar(file, validFrames, fp))

            // Attempt to overwrite with NaN channel -> must fail and keep prior valid file intact
            val badCh = FloatArray(FeatureFrame.NUM_CHANNELS) { 0.25f }
            badCh[3] = Float.NaN
            val badFrames = listOf(
                validFrames[0].copy(channels = badCh),
                validFrames[1]
            )
            assertFalse(SidecarTelemetryCache.writeSidecar(file, badFrames, fp))

            val stillValid = SidecarTelemetryCache.readSidecarMapped(file, expectedFingerprint = fp)
            assertNotNull("Existing valid sidecar must not be clobbered by rejected NaN write", stillValid)
            assertEquals(5, stillValid!!.features.size)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun w3_05_miniVarNonFiniteLandmarksDoNotPoisonTorsoOrScaleConfidence() {
        val nanPt = LandmarkPoint(x = Float.NaN, y = Float.NaN, confidence = 0.9f)
        val infPt = LandmarkPoint(x = Float.POSITIVE_INFINITY, y = 100f, confidence = 0.9f)
        val torso = MiniVarEvidenceCollector.estimateTorsoPx(
            lSh = nanPt,
            rSh = infPt,
            lHip = nanPt,
            rHip = null,
            effW = 180f,
            effH = 320f
        )
        assertTrue("Torso estimate must be finite even with NaN/Inf landmarks", torso.isFinite() && torso > 0f)
        assertEquals(0f, MiniVarEvidenceCollector.computeEyeScaleConfidence(Float.NaN, 320f), 1e-6f)
        assertEquals(0f, MiniVarEvidenceCollector.computeEyeScaleConfidence(80f, Float.NaN), 1e-6f)
    }

    @Test
    fun w3_06_miniVarCacheStoreValidatesFingerprintAndPersistsPoseOnly() {
        val tempDir = Files.createTempDirectory("jvx_w3_06").toFile()
        try {
            val file = MiniVarCacheStore.cacheFileForVideo(tempDir, "clip.mp4")
            val fpA = VideoContentFingerprint(fileSizeBytes = 1000L, durationMs = 5000L, sampleHash64 = 111L)
            val fpB = VideoContentFingerprint(fileSizeBytes = 1000L, durationMs = 5000L, sampleHash64 = 222L)

            // 0-byte corrupt file must NOT be treated as valid cache
            file.writeBytes(ByteArray(0))
            assertFalse(MiniVarCacheStore.isValidForFingerprint(file, expectedFingerprint = fpA))

            // Valid POSE_ONLY summary (handleProb == null, whipProb == null) round-trips cleanly
            val poseOnly = MiniVarDecisionGate.evaluate(
                poseProb = 0.85f,
                handleProb = null,
                eyeScaleConfidence = 0.1f,
                whipProb = null,
                audioConfidence = 0f,
                meta = ModelCalibrationMeta()
            )
            assertEquals(MiniVarStatus.POSE_ONLY, poseOnly.status)
            assertTrue(MiniVarCacheStore.write(file, poseOnly, fpA))
            assertTrue(MiniVarCacheStore.isValidForFingerprint(file, expectedFingerprint = fpA))
            assertFalse(MiniVarCacheStore.isValidForFingerprint(file, expectedFingerprint = fpB))
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun w3_07_miniVarAudioSpecPreserves6kHzWhipWithoutAliasingAndPadsShortClipsNeutrally() {
        val sr = MiniVarEvidenceCollector.AUDIO_SR
        // Pure 6 kHz tone (rope whip band 4-8 kHz) - previously aliased to 2 kHz by n += 2
        val pcm6k = FloatArray(MiniVarEvidenceCollector.AUDIO_WINDOW_SAMPLES) { i ->
            (0.6 * sin(2.0 * PI * 6000.0 * i / sr)).toFloat()
        }
        val spec = MiniVarEvidenceCollector.computeLogMel2Ch(pcm6k, 0, pcm6k.size)
        val nMels = MiniVarEvidenceCollector.AUDIO_N_MELS
        val nTime = MiniVarEvidenceCollector.AUDIO_SPEC_TIME_BINS
        var highBandSum = 0.0
        var highCount = 0
        var lowBandSum = 0.0
        var lowCount = 0
        for (m in 0 until nMels) {
            val rowOff = m * nTime
            for (t in 2 until nTime - 2) {
                val v = spec[rowOff + t]
                assertTrue(v.isFinite())
                if (m >= 52) {
                    highBandSum += v
                    highCount++
                } else if (m in 5..25) {
                    lowBandSum += v
                    lowCount++
                }
            }
        }
        val highMean = highBandSum / highCount
        val lowMean = lowBandSum / lowCount
        // Under exact Python-parity log1p(1000*power) scaling, a pure 6 kHz tone illuminates ~2 bins in 52..63 (diff ~0.91)
        assertTrue(
            "6 kHz tone must peak in high mel bins (>=52), not alias into low bins: high=$highMean low=$lowMean",
            highMean > lowMean + 0.7
        )

        // Short 0.6s clip (< 1.5s -> nFrames < 64): trailing padded frames must be exact 0f
        val shortLen = (sr * 0.6).toInt()
        val shortPcm = FloatArray(shortLen) { i ->
            (0.5 * sin(2.0 * PI * 3000.0 * i / sr)).toFloat()
        }
        val shortSpec = MiniVarEvidenceCollector.computeLogMel2Ch(shortPcm, 0, shortPcm.size)
        val expectedFrames = (shortLen - MiniVarEvidenceCollector.AUDIO_N_FFT) / MiniVarEvidenceCollector.AUDIO_HOP + 1
        assertTrue(expectedFrames < nTime)
        val plane = nMels * nTime
        for (m in 0 until nMels) {
            for (t in expectedFrames until nTime) {
                assertEquals(0f, shortSpec[m * nTime + t], 1e-6f)
                assertEquals(0f, shortSpec[plane + m * nTime + t], 1e-6f)
            }
        }
    }

    @Test
    fun w3_09_miniVarAudioExtractorSanitizesNanPcmAndEnvelopeFallback() {
        val sr = MiniVarEvidenceCollector.AUDIO_SR
        val pcm = FloatArray(sr) { i ->
            when {
                i % 500 == 0 -> Float.NaN
                i % 700 == 0 -> Float.POSITIVE_INFINITY
                i % 2000 < 20 -> 0.85f
                else -> 0.02f * sin(i * 0.1).toFloat()
            }
        }
        val (specs, conf) = MiniVarEvidenceCollector.extractAudioSpecsAndConfidence(pcm)
        assertTrue("audioConfidence must stay finite with NaN PCM samples", conf.isFinite())
        assertTrue(specs.isNotEmpty())
        for (v in specs[0]) {
            assertTrue("Spectrogram must contain zero NaN/Inf values", v.isFinite())
        }

        val collector = MiniVarEvidenceCollector()
        collector.observeAudioEnvelopeFallback(rmsPeak = 0.5f, crestFactor = Float.NaN, hadAudioTrack = true)
        assertEquals(0f, collector.audioConfidence(), 1e-6f)
    }

    @Test
    fun w3_10_liveCausalJvx10CoreHandlesExtremeActivationsWithoutNanLock() {
        val inChannels = FeatureFrame.NUM_CHANNELS
        val outHeads = TemporalOutput.NUM_OUTPUTS
        val numLayers = 2
        val hiddenDim = 8
        val perLayer = hiddenDim + (hiddenDim * 4 + hiddenDim) + 3 * (hiddenDim * hiddenDim + hiddenDim) + hiddenDim
        val totalFloats = 2 * inChannels +
            (hiddenDim * inChannels + hiddenDim) +
            numLayers * perLayer +
            hiddenDim +
            (outHeads * hiddenDim + outHeads)
        val bb = ByteBuffer.allocate(24 + totalFloats * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.put("JV10".toByteArray(Charsets.US_ASCII))
        bb.putShort(LiveCausalJvx10Core.EXPECTED_SCHEMA_VERSION.toShort())
        bb.putShort(LiveCausalJvx10Core.VARIANT_RG_LRU.toShort())
        bb.putShort(inChannels.toShort())
        bb.putShort(outHeads.toShort())
        bb.putShort(numLayers.toShort())
        bb.putShort(hiddenDim.toShort())
        bb.put(FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX)

        repeat(inChannels) { bb.putFloat(0f) }
        repeat(inChannels) { bb.putFloat(1f) }
        // Extreme stemW weights (1e20f) that previously overflowed f32 v*v in rmsNormInto -> Inf * 0 = NaN
        repeat(hiddenDim * inChannels) { bb.putFloat(1e20f) }
        repeat(hiddenDim) { bb.putFloat(1e20f) }
        repeat(numLayers) {
            repeat(hiddenDim) { bb.putFloat(1.0f) }
            repeat(hiddenDim * 4) { bb.putFloat(0.25f) }
            repeat(hiddenDim) { bb.putFloat(0.0f) }
            repeat(hiddenDim * hiddenDim) { bb.putFloat(0.05f) }
            repeat(hiddenDim) { bb.putFloat(0.1f) }
            repeat(hiddenDim * hiddenDim) { bb.putFloat(0.05f) }
            repeat(hiddenDim) { bb.putFloat(0.0f) }
            repeat(hiddenDim) { bb.putFloat(4.0f) }
            repeat(hiddenDim * hiddenDim) { bb.putFloat(0.04f) }
            repeat(hiddenDim) { bb.putFloat(0.0f) }
        }
        repeat(hiddenDim) { bb.putFloat(1.0f) }
        repeat(outHeads * hiddenDim) { bb.putFloat(0.08f) }
        repeat(outHeads) { bb.putFloat(-0.2f) }

        val core = LiveCausalJvx10Core.fromBytes(bb.array(), failLoudOnError = true)
        assertTrue(core.loadStatus.loaded)
        val frame = FeatureFrame(
            timestampMs = 33L,
            channels = FloatArray(inChannels) { 1.0f },
            torsoScalePx = 120f,
            legScalePx = 140f,
            meanDistalConf = 0.9f,
            hasWorld3D = true,
            isFrontFacing = true
        )
        for (i in 0 until 10) {
            val out = core.step(frame.copy(timestampMs = (i + 1) * 33L))
            assertTrue("pJump must stay finite at step $i", out.pJump.isFinite())
            assertTrue("pActive must stay finite at step $i", out.pActive.isFinite())
            assertTrue(out.armLogits.all { it.isFinite() })
            assertTrue(out.legLogits.all { it.isFinite() })
        }
    }

    @Test
    fun w3_12_liveTemporalLoaderFailLoudThrowsOnIoErrorOrMissingModels() {
        try {
            LiveTemporalLoader.loadBestLiveCore(
                openAsset = { throw IOException("simulated read error") },
                failLoudOnError = true
            )
            fail("Expected IllegalArgumentException on IOException when failLoudOnError=true")
        } catch (_: IllegalArgumentException) {
            // Expected
        }

        try {
            LiveTemporalLoader.loadBestLiveCore(
                openAsset = { null },
                failLoudOnError = true
            )
            fail("Expected IllegalArgumentException when all models missing and failLoudOnError=true")
        } catch (_: IllegalArgumentException) {
            // Expected
        }
    }

    @Test
    fun p0_06_nv12SemiPlanarWithEqualAdjacentUBytesConvertsToExactNv21WithoutChromaShift() {
        // 4x2 frame -> chroma plane is 2x1 (2 chroma pairs: [U0, V0, U1, V1])
        // Construct NV12 layout where U0 == U1 = 42 so the old unsound `vBuf.get(1) == uBuf.get(0)`
        // heuristic falsely triggered and treated NV12 as NV21 (shifting U chroma by 2 px).
        val width = 4
        // 4x4 frame -> chroma is 2x2 = 4 pairs:
        // Row 0: (U0=42, V0=200), (U1=42, V1=210)
        // Row 1: (U2=99, V2=220), (U3=77, V3=230)
        // Notice vBuf starts at offset 1 of the shared NV12 buffer:
        //   shared = [42, 200, 42, 210, 99, 220, 77, 230]
        //   uBuf   = [42, 200, 42, 210, 99, 220, 77, 230] (pixelStride=2, rowStride=4)
        //   vBuf   = [200, 42, 210, 99, 220, 77, 230]     (pixelStride=2, rowStride=4)
        // Here vBuf.get(1) == 42 == uBuf.get(0)!
        val h4 = 4
        val y4 = ByteBuffer.wrap(ByteArray(width * h4) { (it + 1).toByte() })
        val sharedNv12 = byteArrayOf(
            42.toByte(), 200.toByte(), 42.toByte(), 210.toByte(),
            99.toByte(), 220.toByte(), 77.toByte(), 230.toByte()
        )
        val uBuf = ByteBuffer.wrap(sharedNv12)
        val vBuf = ByteBuffer.wrap(sharedNv12, 1, sharedNv12.size - 1).slice()
        val out = ByteArray(width * h4 * 3 / 2)

        VideoJumpAnalyzer.copyYuv420PlanesToNv21(
            srcWidth = width,
            srcHeight = h4,
            outW = width,
            outH = h4,
            yBuf = y4,
            yRowStride = width,
            yPixelStride = 1,
            uBuf = uBuf,
            uRowStride = width,
            uPixelStride = 2,
            vBuf = vBuf,
            vRowStride = width,
            vPixelStride = 2,
            out = out
        )

        val uvOffset = width * h4
        // Exact NV21 order MUST be [V0, U0, V1, U1, V2, U2, V3, U3]:
        // [200, 42, 210, 42, 220, 99, 230, 77] — NOT [200, 42, 210, 99, 220, 77, 230, 77]!
        assertEquals(200.toByte(), out[uvOffset + 0])
        assertEquals(42.toByte(), out[uvOffset + 1])
        assertEquals(210.toByte(), out[uvOffset + 2])
        assertEquals(42.toByte(), out[uvOffset + 3])
        assertEquals(220.toByte(), out[uvOffset + 4])
        assertEquals(99.toByte(), out[uvOffset + 5])
        assertEquals(230.toByte(), out[uvOffset + 6])
        assertEquals(77.toByte(), out[uvOffset + 7])
    }

    @Test
    fun wave3Audit_nonZeroCropLeftTopPreservesExactOutWxOutHStrideAndUvOffset() {
        val srcW = 6
        val srcH = 6
        val outW = 6
        val outH = 6
        val yBytes = ByteArray(srcW * srcH) { idx -> (idx + 10).toByte() }
        val chromaW = srcW / 2
        val chromaH = srcH / 2
        val vBytes = ByteArray(chromaW * chromaH) { idx -> (150 + idx).toByte() }
        val uBytes = ByteArray(chromaW * chromaH) { idx -> (50 + idx).toByte() }
        val out = ByteArray(outW * outH * 3 / 2) { 0x7F.toByte() }

        VideoJumpAnalyzer.copyYuv420PlanesToNv21(
            srcWidth = srcW,
            srcHeight = srcH,
            outW = outW,
            outH = outH,
            yBuf = ByteBuffer.wrap(yBytes),
            yRowStride = srcW,
            yPixelStride = 1,
            uBuf = ByteBuffer.wrap(uBytes),
            uRowStride = chromaW,
            uPixelStride = 1,
            vBuf = ByteBuffer.wrap(vBytes),
            vRowStride = chromaW,
            vPixelStride = 1,
            out = out,
            cropLeft = 2,
            cropTop = 2
        )

        // Row 0 of output must come from src row 2, cols 2..5 followed by 0 padding at cols 4..5
        assertEquals(yBytes[2 * srcW + 2], out[0])
        assertEquals(yBytes[2 * srcW + 5], out[3])
        assertEquals(0.toByte(), out[4])
        assertEquals(0.toByte(), out[5])
        // Padded bottom rows (rows 4..5) must be zeroed, not overwritten by UV plane
        assertEquals(0.toByte(), out[4 * outW + 0])
        assertEquals(0.toByte(), out[5 * outW + 5])

        // UV plane MUST start at exact outW * outH = 36 (previously started at 4*4 = 16!)
        val uvBase = outW * outH
        // Output chroma (0,0) maps to src chroma (1,1) -> index 1 * 3 + 1 = 4
        assertEquals(vBytes[4], out[uvBase + 0])
        assertEquals(uBytes[4], out[uvBase + 1])
        // Output chroma (0,1) maps to src chroma (1,2) -> index 5
        assertEquals(vBytes[5], out[uvBase + 2])
        assertEquals(uBytes[5], out[uvBase + 3])
        // Output chroma (0,2) is out of availChromaW -> padded to neutral 128
        assertEquals(128.toByte(), out[uvBase + 4])
        assertEquals(128.toByte(), out[uvBase + 5])
        // Output chroma row 2 is out of availChromaH -> padded to neutral 128
        assertEquals(128.toByte(), out[uvBase + 2 * (outW / 2) * 2])
    }

    @Test
    fun wave3Audit_audioFeedbackDoesNotAbandonFocusWhenPreemptedByActiveUtterance() {
        assertFalse(
            com.jumpropeai.audio.AudioFeedbackManager.shouldAbandonFocusAfterFailedDispatch(
                isReleased = false,
                isSpeakingNow = true
            )
        )
        assertTrue(
            com.jumpropeai.audio.AudioFeedbackManager.shouldAbandonFocusAfterFailedDispatch(
                isReleased = false,
                isSpeakingNow = false
            )
        )
        assertTrue(
            com.jumpropeai.audio.AudioFeedbackManager.shouldAbandonFocusAfterFailedDispatch(
                isReleased = true,
                isSpeakingNow = true
            )
        )
    }
}
