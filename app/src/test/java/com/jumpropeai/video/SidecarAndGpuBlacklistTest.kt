package com.jumpropeai.video

import com.jumpropeai.ai.pose.SocGpuBlacklist
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.StudioOnnxTemporalCore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.abs

class SidecarAndGpuBlacklistTest {

    private fun resolveAsset(relPath: String): File {
        return listOf(
            File("src/main/assets/$relPath"),
            File("app/src/main/assets/$relPath")
        ).first { it.exists() }
    }

    @Test
    fun sidecarMappedRoundTripPreservesExact20ChannelsAndDt() {
        val tempDir = Files.createTempDirectory("jvx_sidecar_test").toFile()
        try {
            val sidecarFile = SidecarTelemetryCache.sidecarFileForVideo(tempDir, "redmi_note9_sprint.mp4")
            val frames = ArrayList<FeatureFrame>(150)
            for (i in 0 until 150) {
                val ch = FloatArray(FeatureFrame.NUM_CHANNELS) { c ->
                    ((i + 1) * 0.01f + c * 0.1f)
                }
                frames.add(
                    FeatureFrame(
                        timestampMs = i * 33L,
                        channels = ch,
                        torsoScalePx = 118.5f + i * 0.1f,
                        legScalePx = 142.25f,
                        meanDistalConf = 0.92f,
                        hasWorld3D = true,
                        isFrontFacing = false
                    )
                )
            }

            assertTrue(SidecarTelemetryCache.writeSidecar(sidecarFile, frames))
            assertTrue(sidecarFile.exists())

            val loaded = SidecarTelemetryCache.readSidecarMapped(sidecarFile)
            assertNotNull("MappedByteBuffer sidecar read must succeed", loaded)
            assertEquals(SidecarTelemetryCache.SCHEMA_VERSION, loaded!!.schemaVersion)
            assertEquals(33.0f, loaded.meanDtMs, 0.2f)
            assertEquals(150, loaded.features.size)

            for (i in frames.indices) {
                val expected = frames[i]
                val actual = loaded.features[i]
                assertEquals(expected.timestampMs, actual.timestampMs)
                assertEquals(expected.torsoScalePx, actual.torsoScalePx, 1e-6f)
                assertEquals(expected.legScalePx, actual.legScalePx, 1e-6f)
                assertEquals(expected.meanDistalConf, actual.meanDistalConf, 1e-6f)
                for (c in 0 until FeatureFrame.NUM_CHANNELS) {
                    assertEquals(expected.channels[c], actual.channels[c], 1e-6f)
                }
            }
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun sidecarRejectsCorruptMagicTruncatedPayloadAndMismatchedSchemaHash() {
        val tempDir = Files.createTempDirectory("jvx_sidecar_corrupt").toFile()
        try {
            val f = File(tempDir, "valid.jvxsidecar")
            val frame = FeatureFrame(
                timestampMs = 33L,
                channels = FloatArray(FeatureFrame.NUM_CHANNELS) { it * 0.2f },
                torsoScalePx = 120f,
                legScalePx = 140f,
                meanDistalConf = 0.9f,
                hasWorld3D = false,
                isFrontFacing = true
            )
            assertTrue(SidecarTelemetryCache.writeSidecar(f, listOf(frame, frame.copy(timestampMs = 66L))))
            val validBytes = f.readBytes()

            // 1. Corrupt magic bytes
            val badMagic = validBytes.copyOf()
            badMagic[0] = 'X'.code.toByte()
            val badMagicFile = File(tempDir, "bad_magic.jvxsidecar").apply { writeBytes(badMagic) }
            assertNull(SidecarTelemetryCache.readSidecarMapped(badMagicFile))

            // 2. Truncated file
            val truncFile = File(tempDir, "trunc.jvxsidecar").apply {
                writeBytes(validBytes.copyOf(validBytes.size - 12))
            }
            assertNull(SidecarTelemetryCache.readSidecarMapped(truncFile))

            // 3. Mutated SHA-256 schema hash at bytes 16..23
            val badHash = validBytes.copyOf()
            badHash[18] = (badHash[18].toInt() xor 0xFF).toByte()
            val badHashFile = File(tempDir, "bad_hash.jvxsidecar").apply { writeBytes(badHash) }
            assertNull(SidecarTelemetryCache.readSidecarMapped(badHashFile))
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun socGpuBlacklistForcesCpuXnnpackOnLegacyMaliAdrenoAndHelioG85() {
        val helioG85 = SocGpuBlacklist.evaluate(
            hardware = "mt6768",
            board = "merlin",
            socModel = "Helio G85",
            renderer = "Mali-G52 MC2",
            sdkInt = 30
        )
        assertTrue(helioG85.forceCpuXnnpack)
        assertNotNull(helioG85.reason)

        val adreno506 = SocGpuBlacklist.evaluate(
            hardware = "qcom",
            board = "msm8953",
            socModel = "SDM450",
            renderer = "Adreno (TM) 506",
            sdkInt = 29
        )
        assertTrue(adreno506.forceCpuXnnpack)

        val adreno610 = SocGpuBlacklist.evaluate(
            hardware = "qcom",
            board = "trinket",
            socModel = "SM6115",
            renderer = "Adreno (TM) 610",
            sdkInt = 31
        )
        assertTrue(adreno610.forceCpuXnnpack)

        val modernFlagship = SocGpuBlacklist.evaluate(
            hardware = "qcom",
            board = "kalama",
            socModel = "SM8550",
            renderer = "Adreno (TM) 740",
            sdkInt = 34
        )
        assertFalse("Modern Adreno 740 on API 34 should allow GPU delegate", modernFlagship.forceCpuXnnpack)
        assertNull(modernFlagship.reason)

        val modernMali = SocGpuBlacklist.evaluate(
            hardware = "exynos",
            board = "s5e9925",
            socModel = "Tensor G3",
            renderer = "Mali-G715",
            sdkInt = 34
        )
        assertFalse(modernMali.forceCpuXnnpack)
    }

    @Test
    fun reusableStudioOnnxCoreProducesIdenticalResultsAndTracksCloseState() {
        val onnxFile = resolveAsset("models/studio_temporal_v18.onnx")
        val frames = List(60) { i ->
            FeatureFrame(
                timestampMs = i * 33L,
                channels = FloatArray(FeatureFrame.NUM_CHANNELS) { c -> ((i + c) % 7) * 0.1f },
                torsoScalePx = 120f,
                legScalePx = 140f,
                meanDistalConf = 0.95f,
                hasWorld3D = true,
                isFrontFacing = true
            )
        }
        val core = StudioOnnxTemporalCore.fromBytes(onnxFile.readBytes(), failLoudOnError = true)
        assertFalse(core.isClosed)

        val run1 = core.analyzeSequence(frames)
        val run2 = core.analyzeSequence(frames)
        assertEquals(60, run1.size)
        assertEquals(60, run2.size)
        for (i in run1.indices) {
            assertTrue(abs(run1[i].pJump - run2[i].pJump) <= 1e-6f)
            assertTrue(abs(run1[i].pActive - run2[i].pActive) <= 1e-6f)
        }

        core.close()
        assertTrue(core.isClosed)
    }

    @Test
    fun sidecarV4PipelineFingerprintHitsOnMatchAndEvictsStaleAndLegacyHeaders() {
        val tempDir = Files.createTempDirectory("jvx_sidecar_v4_fp").toFile()
        try {
            val sidecarFile = SidecarTelemetryCache.sidecarFileForVideo(tempDir, "halpe26_clip.mp4")
            val pairedVar = File(tempDir, "halpe26_clip.jvxvar")
            val contentFp = VideoContentFingerprint(fileSizeBytes = 99_999L, durationMs = 25_000L, sampleHash64 = 123456789L)
            val pipelineFpA = SidecarTelemetryCache.computePipelineFingerprint(
                poseBackendName = "RTMPOSE_T_HALPE26_ONNX_SIMCC",
                modelAssetName = "rtmpose_t_halpe26.onnx",
                modelAssetSizeBytes = 13_400_000L,
                isHalpe26Pipeline = true,
                enableCh12WristOrbit = false,
                ref2Version = "v4_emov2_5m_fp32_shield015",
                cEyesFormulaVersion = "ceyes_v2_python_parity",
                analysisModeTag = "HEAVY_VAR"
            )
            val pipelineFpB = SidecarTelemetryCache.computePipelineFingerprint(
                poseBackendName = "RTMPOSE_T_HALPE26_ONNX_SIMCC",
                modelAssetName = "rtmpose_t_halpe26.onnx",
                modelAssetSizeBytes = 13_400_000L,
                isHalpe26Pipeline = true,
                enableCh12WristOrbit = false,
                ref2Version = "v4_emov2_5m_fp32_shield015",
                cEyesFormulaVersion = "ceyes_v2_python_parity",
                analysisModeTag = "FAST_HYBRID"
            )
            assertTrue("Different analysis modes must produce distinct 64-bit fingerprints", pipelineFpA != pipelineFpB)

            val frames = listOf(
                FeatureFrame(
                    timestampMs = 33L,
                    channels = FloatArray(FeatureFrame.NUM_CHANNELS) { it * 0.05f },
                    torsoScalePx = 120f,
                    legScalePx = 140f,
                    meanDistalConf = 0.9f,
                    hasWorld3D = false,
                    isFrontFacing = false
                ),
                FeatureFrame(
                    timestampMs = 66L,
                    channels = FloatArray(FeatureFrame.NUM_CHANNELS) { it * 0.06f },
                    torsoScalePx = 121f,
                    legScalePx = 141f,
                    meanDistalConf = 0.91f,
                    hasWorld3D = false,
                    isFrontFacing = false
                )
            )

            assertTrue(SidecarTelemetryCache.writeSidecar(sidecarFile, frames, contentFp, pipelineFpA))
            pairedVar.writeText("version=3\n")
            val validBytes = sidecarFile.readBytes()

            // Matching content + pipeline fingerprint -> cache HIT
            val hit = SidecarTelemetryCache.readSidecarMapped(
                sidecarFile = sidecarFile,
                expectedFingerprint = contentFp,
                expectedPipelineFingerprint = pipelineFpA
            )
            assertNotNull("Matching v4 pipeline fingerprint must hit", hit)
            assertEquals(4, hit!!.schemaVersion)
            assertTrue(sidecarFile.exists())
            assertTrue(pairedVar.exists())

            // Mismatched pipeline fingerprint -> cache MISS + evicts stale .jvxsidecar & orphan .jvxvar
            val miss = SidecarTelemetryCache.readSidecarMapped(
                sidecarFile = sidecarFile,
                expectedFingerprint = contentFp,
                expectedPipelineFingerprint = pipelineFpB
            )
            assertNull("Mismatched pipeline fingerprint must miss", miss)
            assertFalse("Stale .jvxsidecar must be evicted on mismatch", sidecarFile.exists())
            assertFalse("Orphan paired .jvxvar must be evicted on mismatch", pairedVar.exists())

            // Legacy v3 header -> cache MISS + evicts stale file
            val legacyBytes = validBytes.copyOf()
            legacyBytes[4] = 3
            legacyBytes[5] = 0
            legacyBytes[6] = 0
            legacyBytes[7] = 0
            val legacyFile = File(tempDir, "legacy_v3.jvxsidecar").apply { writeBytes(legacyBytes) }
            assertNull(
                SidecarTelemetryCache.readSidecarMapped(
                    sidecarFile = legacyFile,
                    expectedFingerprint = contentFp,
                    expectedPipelineFingerprint = pipelineFpA
                )
            )
            assertFalse("Legacy v3 sidecar must be evicted on read", legacyFile.exists())
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
