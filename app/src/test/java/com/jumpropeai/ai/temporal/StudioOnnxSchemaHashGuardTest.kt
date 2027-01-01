package com.jumpropeai.ai.temporal

import com.jumpropeai.ai.signal.FeatureFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * [AI-12] Unit tests for Studio ONNX 8-byte `channel_schema_sha256` guard and
 * backward compatibility with legacy 20-channel `studio_temporal_v18.onnx`.
 */
class StudioOnnxSchemaHashGuardTest {

    private fun resolveAsset(relPath: String): File {
        return listOf(
            File("src/main/assets/$relPath"),
            File("app/src/main/assets/$relPath")
        ).first { it.exists() }
    }

    @Test
    fun canonicalAndLegacySchemaHashesMatchJvf8Contract() {
        assertEquals(24, FeatureFrame.NUM_CHANNELS)
        assertEquals(20, FeatureFrame.LEGACY_V18_NUM_CHANNELS)
        assertEquals(16, StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX.length)
        assertEquals(16, StudioOnnxTemporalCore.LEGACY_V18_SCHEMA_HASH_HEX.length)
        assertEquals("2586920bb8dbc29e", StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX)
        assertEquals("44a6b638f45a76bf", StudioOnnxTemporalCore.LEGACY_V18_SCHEMA_HASH_HEX)
    }

    @Test
    fun validateSchemaHashEnforces24ChV20V21ModelsAndRejectsMismatches() {
        val canonical = StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX

        // Valid 8-byte hex prefix (case-insensitive & trimmed)
        assertNull(StudioOnnxTemporalCore.validateSchemaHash(24, canonical, requireHashFor24Ch = true))
        assertNull(StudioOnnxTemporalCore.validateSchemaHash(24, canonical.uppercase(), requireHashFor24Ch = true))
        assertNull(StudioOnnxTemporalCore.validateSchemaHash(24, "  $canonical  ", requireHashFor24Ch = true))

        // Missing or blank hash must be rejected when required for v20/v21 24-ch models
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(24, null, requireHashFor24Ch = true))
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(24, "", requireHashFor24Ch = true))
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(24, "   ", requireHashFor24Ch = true))

        // Mismatched 8-byte hashes (including legacy 20-ch hash) must be rejected cleanly
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(24, "0000000000000000", requireHashFor24Ch = true))
        assertNotNull(
            StudioOnnxTemporalCore.validateSchemaHash(
                24,
                StudioOnnxTemporalCore.LEGACY_V18_SCHEMA_HASH_HEX,
                requireHashFor24Ch = true
            )
        )

        // Malformed or wrong-length hashes must be rejected cleanly
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(24, "7e1d7ae1", requireHashFor24Ch = true))
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(24, "zzzzzzzzzzzzzzzz", requireHashFor24Ch = true))
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(24, canonical + "00", requireHashFor24Ch = true))

        // Unsupported channel counts must always be rejected
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(16, canonical, requireHashFor24Ch = false))
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(22, canonical, requireHashFor24Ch = false))
    }

    @Test
    fun validateSchemaHashRemainsBackwardCompatibleWithLegacyV18Model() {
        val legacyHash = StudioOnnxTemporalCore.LEGACY_V18_SCHEMA_HASH_HEX

        // Legacy 20-ch model without model_meta.json or channel_schema_sha256 is accepted
        assertNull(StudioOnnxTemporalCore.validateSchemaHash(20, null, requireHashFor24Ch = true))
        assertNull(StudioOnnxTemporalCore.validateSchemaHash(20, "", requireHashFor24Ch = true))
        assertNull(StudioOnnxTemporalCore.validateSchemaHash(20, legacyHash, requireHashFor24Ch = true))
        assertNull(StudioOnnxTemporalCore.validateSchemaHash(20, legacyHash.uppercase(), requireHashFor24Ch = true))

        // Legacy 20-ch model must still reject mismatched/24-ch or malformed hashes if supplied
        assertNotNull(
            StudioOnnxTemporalCore.validateSchemaHash(
                20,
                StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX,
                requireHashFor24Ch = true
            )
        )
        assertNotNull(StudioOnnxTemporalCore.validateSchemaHash(20, "badhex", requireHashFor24Ch = true))
    }

    @Test
    fun activeStudioOnnxV20EnforcesCanonicalSchemaHashAndRejectsMismatch() {
        val onnxFile = resolveAsset("models/studio_ensemble_v20.onnx")
        val bytes = onnxFile.readBytes()

        // 1. Active 24-ch Studio ONNX loads cleanly with canonical 24-ch schema hash
        StudioOnnxTemporalCore.fromBytes(
            bytes = bytes,
            modelId = "studio_ensemble_v20.onnx",
            failLoudOnError = true,
            expectedSchemaHex = StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX,
            requireSchemaHashForV20 = true
        ).use { core ->
            assertTrue("Active v20/v22 Studio ONNX should load cleanly", core.loadStatus.loaded)
            assertEquals(FeatureFrame.NUM_CHANNELS, core.inputChannels)
            assertEquals(StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX, core.loadStatus.schemaHashHex)
            assertTrue(
                "Active 24-ch ONNX must accept matching 24-ch hash",
                core.matchesSchemaHash(StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX)
            )
            assertFalse("Active 24-ch ONNX must reject null meta hash", core.matchesSchemaHash(null))
            assertFalse("Active 24-ch ONNX must reject blank meta hash", core.matchesSchemaHash(""))
            assertFalse(
                "Active 24-ch ONNX must reject legacy 20-ch hash",
                core.matchesSchemaHash(StudioOnnxTemporalCore.LEGACY_V18_SCHEMA_HASH_HEX)
            )
            assertFalse("Active 24-ch ONNX must reject bogus hash", core.matchesSchemaHash("deadbeefcafebabe"))
        }

        // 2. Supplying a mismatched hash at load time throws IllegalArgumentException in fail-loud mode
        var threw = false
        try {
            StudioOnnxTemporalCore.fromBytes(
                bytes = bytes,
                modelId = "studio_ensemble_v20.onnx",
                failLoudOnError = true,
                expectedSchemaHex = StudioOnnxTemporalCore.LEGACY_V18_SCHEMA_HASH_HEX
            ).close()
        } catch (_: IllegalArgumentException) {
            threw = true
        }
        assertTrue("Expected IllegalArgumentException on mismatched schema hash", threw)

        // 3. In release mode (failLoudOnError = false), mismatch returns cleanly unloaded core
        val rejected = StudioOnnxTemporalCore.fromBytes(
            bytes = bytes,
            modelId = "studio_ensemble_v20.onnx",
            failLoudOnError = false,
            expectedSchemaHex = "deadbeefcafebabe"
        )
        assertFalse("Rejected core must report loaded=false", rejected.loadStatus.loaded)
        assertNotNull("Rejected core must include errorReason", rejected.loadStatus.errorReason)
        assertFalse("Rejected core must fail matchesSchemaHash", rejected.matchesSchemaHash(null))
    }

    @Test
    fun modelCalibrationMetaParsesAndTrimsChannelSchemaSha256() {
        val json = """
            {
              "threshold": 0.52,
              "active_weight": 0.70,
              "min_refractory_ms": 120,
              "model_version": "v21",
              "channel_schema_sha256": " 7e1d7ae103b71088 "
            }
        """.trimIndent()
        val meta = ModelCalibrationMeta.fromJson(json)
        assertEquals("v21", meta.modelVersion)
        assertEquals("7e1d7ae103b71088", meta.channelSchemaSha256)

        val legacyMeta = ModelCalibrationMeta.fromJson("""{"threshold": 0.54, "model_version": "v18"}""")
        assertNull(legacyMeta.channelSchemaSha256)
    }
}
