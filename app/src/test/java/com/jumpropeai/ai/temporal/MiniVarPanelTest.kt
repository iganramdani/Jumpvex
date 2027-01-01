package com.jumpropeai.ai.temporal

import com.jumpropeai.video.VideoContentFingerprint
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class MiniVarPanelTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun modelCalibrationMetaIgnoresNestedDuplicateKeysAndParsesMiniVarFields() {
        val json = """
            {
              "model_version": "v22",
              "threshold": 0.72,
              "active_weight": 0.65,
              "min_refractory_ms": 110,
              "min_wrist_activity": 0.42,
              "shuffle_veto_score_threshold": 5.5,
              "shuffle_veto_min_ratio": 0.35,
              "mini_var_enabled": true,
              "mini_var_ropeless_veto_threshold": 0.16,
              "mini_var_min_eye_scale_confidence": 0.40,
              "mini_var_max_ears_for_veto": 0.30,
              "channel_schema_sha256": "2586920bb8dbc29e",
              "diagnostics": {
                "threshold": 0.25,
                "model_version": "nested_should_not_overwrite"
              }
            }
        """.trimIndent()

        val meta = ModelCalibrationMeta.fromJson(json)
        assertEquals("v22", meta.modelVersion)
        assertEquals(0.72f, meta.threshold, 1e-4f)
        assertEquals(0.42f, meta.minWristActivity, 1e-4f)
        assertEquals(5.5f, meta.shuffleVetoScoreThreshold, 1e-4f)
        assertEquals(0.35f, meta.shuffleVetoMinRatio, 1e-4f)
        assertTrue(meta.miniVarEnabled)
        assertEquals(0.16f, meta.miniVarRopelessVetoThreshold, 1e-4f)
        assertEquals(0.40f, meta.miniVarMinEyeScaleConfidence, 1e-4f)
        assertEquals(0.30f, meta.miniVarMaxEarsForVeto, 1e-4f)
        assertEquals("2586920bb8dbc29e", meta.channelSchemaSha256)
    }

    @Test
    fun miniVarVerifiesCleanJumpRopeAcrossThreeReferees() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.90f,
            handleProb = 0.88f,
            eyeScaleConfidence = 0.80f,
            whipProb = 0.82f,
            audioConfidence = 0.75f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 8
        )
        assertEquals(MiniVarStatus.VERIFIED, res.status)
        assertFalse(res.ropelessVeto)
        assertEquals(3, res.activeReferees)
        assertTrue(res.fusedProb > 0.80f)
        assertTrue(res.hasEyes)
        assertTrue(res.hasEars)
    }

    @Test
    fun miniVarTriggersRopelessVetoOnClearDanceVillain() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.93f,
            handleProb = 0.06f,
            eyeScaleConfidence = 0.78f,
            whipProb = 0.09f,
            audioConfidence = 0.70f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 6
        )
        assertEquals(MiniVarStatus.ROPELESS_VETO, res.status)
        assertTrue(res.ropelessVeto)
        assertTrue(res.vetoReason.isNotBlank())
    }

    @Test
    fun miniVarWideShotProtectionPreventsFalseVetoWhenAthleteIsFar() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.88f,
            handleProb = 0.05f,
            eyeScaleConfidence = 0.15f, // Below 0.35 wide-shot threshold
            whipProb = null,
            audioConfidence = 0.0f,
            meta = meta,
            cropsSampled = 12
        )
        assertEquals(MiniVarStatus.VERIFIED, res.status)
        assertFalse(res.ropelessVeto)
    }

    @Test
    fun miniVarBgmMuteGateDisablesAudioWeightOnSilentOrMusicClip() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.86f,
            handleProb = 0.81f,
            eyeScaleConfidence = 0.70f,
            whipProb = 0.02f,
            audioConfidence = 0.0f, // Muted / constant loud BGM
            meta = meta,
            cropsSampled = 14
        )
        assertEquals(MiniVarStatus.VERIFIED, res.status)
        assertFalse(res.hasEars)
        assertEquals(2, res.activeReferees)
        assertFalse(res.ropelessVeto)
    }

    @Test
    fun miniVarGracefullyFallsBackToPoseOnlyWithoutOptionalOnnx() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.79f,
            handleProb = null,
            eyeScaleConfidence = 0.60f,
            whipProb = null,
            audioConfidence = 0.50f,
            meta = meta
        )
        assertEquals(MiniVarStatus.POSE_ONLY, res.status)
        assertEquals(1, res.activeReferees)
        assertFalse(res.ropelessVeto)
        assertEquals(0.79f, res.fusedProb, 1e-4f)
    }

    @Test
    fun miniVarCacheStoreRoundTripsAndRejectsCorruptedSchema() {
        val dir = tempFolder.newFolder("sidecars")
        val file = MiniVarCacheStore.cacheFileForVideo(dir, "sample_freestyle.mp4")
        val meta = ModelCalibrationMeta()
        val original = MiniVarDecisionGate.evaluate(
            poseProb = 0.91f,
            handleProb = 0.84f,
            eyeScaleConfidence = 0.72f,
            whipProb = 0.77f,
            audioConfidence = 0.65f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 5
        )
        assertTrue(MiniVarCacheStore.write(file, original))

        val loaded = MiniVarCacheStore.read(file, poseProb = 0.91f, meta = meta)
        assertNotNull(loaded)
        assertTrue(loaded!!.usedCache)
        assertEquals(MiniVarStatus.VERIFIED, loaded.status)
        assertEquals(0.84f, loaded.handleProb!!, 1e-4f)
        assertEquals(16, loaded.cropsSampled)

        // Corrupt schema hash -> must return null
        file.writeText(file.readText().replace("schema=", "schema=deadbeef"), Charsets.UTF_8)
        assertNull(MiniVarCacheStore.read(file, poseProb = 0.91f, meta = meta))
    }

    @Test
    fun rotationMappingAndTrimmedMeanAreDeterministic() {
        val (rx0, ry0) = MiniVarEvidenceCollector.mapUprightNormToRawBitmap(0.25f, 0.50f, 101, 201, 0)
        assertEquals(25f, rx0, 1e-3f)
        assertEquals(100f, ry0, 1e-3f)

        val (rx90, ry90) = MiniVarEvidenceCollector.mapUprightNormToRawBitmap(0.25f, 0.50f, 101, 201, 90)
        assertEquals(50f, rx90, 1e-3f)
        assertEquals(150f, ry90, 1e-3f)

        val trimmed = MiniVarOnnxRunner.trimmedMeanProb(floatArrayOf(0.01f, 0.80f, 0.82f, 0.84f, 0.86f, 0.99f))
        assertNotNull(trimmed)
        assertEquals(0.83f, trimmed!!, 1e-3f)
    }

    @Test
    fun audioSpecExtractionMatchesReferee3OnnxShape64x64() {
        val sr = MiniVarEvidenceCollector.AUDIO_SR
        val pcm = FloatArray(sr * 2) { i ->
            if (i % 4000 < 40) 0.9f else 0.02f * kotlin.math.sin(i * 0.05).toFloat()
        }
        val (specs, conf) = MiniVarEvidenceCollector.extractAudioSpecsAndConfidence(pcm)
        assertTrue(specs.isNotEmpty())
        assertEquals(2 * 64 * 64, specs[0].size)
        assertTrue(conf > 0f)
    }

    @Test
    fun miniVarStrongEyesOverridesNoisyAudioOnCloseUpRopelessVillain() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.91f,
            handleProb = 0.106f,
            eyeScaleConfidence = 1.0f,
            whipProb = 0.613f,
            audioConfidence = 1.0f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 8
        )
        assertEquals(MiniVarStatus.ROPELESS_VETO, res.status)
        assertTrue(res.ropelessVeto)
        assertTrue(res.vetoReason.contains("overrides audio"))
    }

    @Test
    fun miniVarStrongEyesDoesNotOverrideWhenEyeScaleBelowFloor() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.90f,
            handleProb = 0.10f,
            eyeScaleConfidence = 0.36f, // Meets 0.35 base floor, below 0.40 strong override floor
            whipProb = 0.65f,
            audioConfidence = 0.90f,
            meta = meta,
            cropsSampled = 12,
            audioWindowsSampled = 6
        )
        assertEquals(MiniVarStatus.VERIFIED, res.status)
        assertFalse(res.ropelessVeto)
    }

    @Test
    fun dualVetoGlobalGatekeeperVetoesHandleHoldingNonJump() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.85f,
            handleProb = 0.90f,
            eyeScaleConfidence = 0.85f,
            whipProb = 0.40f,
            audioConfidence = 0.50f,
            meta = meta,
            cropsSampled = 12,
            audioWindowsSampled = 6,
            globalGateProb = 0.2714f
        )
        assertEquals(MiniVarStatus.ROPELESS_VETO, res.status)
        assertTrue(res.ropelessVeto)
        assertEquals(0.2714f, res.globalGateProb!!, 1e-4f)
        assertTrue(res.vetoReason.contains("Global Gatekeeper"))
    }

    @Test
    fun dualVetoGlobalGatekeeperVetoesEvenInPoseOnlyMode() {
        val meta = ModelCalibrationMeta(miniVarEnabled = true)
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.80f,
            handleProb = null,
            eyeScaleConfidence = 0f,
            whipProb = null,
            audioConfidence = 0f,
            meta = meta,
            globalGateProb = 0.12f
        )
        assertEquals(MiniVarStatus.ROPELESS_VETO, res.status)
        assertTrue(res.ropelessVeto)
        assertEquals(0.12f, res.globalGateProb!!, 1e-4f)
    }

    @Test
    fun dualVetoStrongEyesStillCatchesRopelessBoxingWhenGlobalGateHigh() {
        val meta = ModelCalibrationMeta()
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.94f,
            handleProb = 0.05f,
            eyeScaleConfidence = 0.72f,
            whipProb = 0.70f,
            audioConfidence = 0.80f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 8,
            globalGateProb = 0.9293f
        )
        assertEquals(MiniVarStatus.ROPELESS_VETO, res.status)
        assertTrue(res.ropelessVeto)
        assertTrue(res.vetoReason.contains("overrides audio"))
    }

    @Test
    fun dualVetoAllowsGenuinePositiveJumpRopeClip() {
        val meta = ModelCalibrationMeta.fromJson("""{"studio_global_gate_threshold": 0.48}""")
        assertEquals(0.48f, meta.studioGlobalGateThreshold, 1e-4f)
        val res = MiniVarDecisionGate.evaluate(
            poseProb = 0.95f,
            handleProb = 0.88f,
            eyeScaleConfidence = 0.80f,
            whipProb = 0.75f,
            audioConfidence = 0.85f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 8,
            globalGateProb = 0.95f
        )
        assertEquals(MiniVarStatus.VERIFIED, res.status)
        assertFalse(res.ropelessVeto)
        assertEquals(0.95f, res.globalGateProb!!, 1e-4f)
    }

    @Test
    fun modelCalibrationMetaParsesScientificNotationFloats() {
        val json = """{
            "threshold": 5.5e-1,
            "min_wrist_activity": 1e-5,
            "min_refractory_ms": 1.2e+02,
            "studio_global_gate_threshold": 4.8E-1
        }"""
        val meta = ModelCalibrationMeta.fromJson(json)
        assertEquals(0.55f, meta.threshold, 1e-5f)
        assertEquals(1e-5f, meta.minWristActivity, 1e-7f)
        assertEquals(120L, meta.minRefractoryMs)
        assertEquals(0.48f, meta.studioGlobalGateThreshold, 1e-5f)
    }

    @Test
    fun miniVarCacheStoreSanitizesFileNameAndRejectsWrongFingerprint() {
        val dir = tempFolder.newFolder("sidecars_fp")
        val file = MiniVarCacheStore.cacheFileForVideo(dir, "DCIM/Camera/sample_clip.mp4")
        assertEquals(dir.canonicalPath, file.parentFile!!.canonicalPath)
        assertEquals("sample_clip.jvxvar", file.name)

        val meta = ModelCalibrationMeta()
        val fp = VideoContentFingerprint(fileSizeBytes = 99_123L, durationMs = 25_000L, sampleHash64 = 123_456_789L)
        val wrongFp = fp.copy(sampleHash64 = fp.sampleHash64 + 1L)
        val original = MiniVarDecisionGate.evaluate(
            poseProb = 0.90f,
            handleProb = 0.86f,
            eyeScaleConfidence = 0.78f,
            whipProb = 0.74f,
            audioConfidence = 0.70f,
            meta = meta,
            cropsSampled = 14,
            audioWindowsSampled = 6
        )
        assertTrue(MiniVarCacheStore.write(file, original, fp))
        val loaded = MiniVarCacheStore.read(file, poseProb = 0.90f, meta = meta, expectedFingerprint = fp)
        assertNotNull(loaded)
        assertEquals(MiniVarStatus.VERIFIED, loaded!!.status)

        // Mismatched video fingerprint must reject stale cache
        assertNull(MiniVarCacheStore.read(file, poseProb = 0.90f, meta = meta, expectedFingerprint = wrongFp))
    }

    @Test
    fun studioChunkGateProbAggregationWeightsByChunkLength() {
        // Single <=30s chunk remains identical
        val single = StudioOnnxTemporalCore.aggregateChunkGateProb(0.82 * 600.0, 600L)
        assertNotNull(single)
        assertEquals(0.82f, single!!, 1e-5f)

        // >30s ropeless clip: dominant 900-frame body (0.08) + short 121-frame noisy tail (0.55)
        val multi = StudioOnnxTemporalCore.aggregateChunkGateProb(0.08 * 900.0 + 0.55 * 121.0, 1021L)
        assertNotNull(multi)
        assertTrue("Expected length-weighted gate prob < 0.20, got $multi", multi!! < 0.20f)
        assertNull(StudioOnnxTemporalCore.aggregateChunkGateProb(0.0, 0L))
    }

    @Test
    fun ref2EyesTopKMeanMatchesPythonAndRedmiNote9ProductionTraces() {
        // Real 16-crop Ref2 v3 traces captured from Redmi Note 9 Blackbox (2026-12-22)
        val vidPosSparse = floatArrayOf(
            0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.947f,
            0.000f, 0.000f, 0.000f, 0.006f, 0.000f, 0.000f, 0.257f, 0.000f
        )
        val vidPosStrong = floatArrayOf(
            0.910f, 1.000f, 0.891f, 0.991f, 0.000f, 1.000f, 0.001f, 0.982f,
            1.000f, 0.002f, 0.001f, 0.000f, 0.022f, 0.000f, 0.000f, 1.000f
        )
        val bugTestVideo = floatArrayOf(
            0.000f, 0.144f, 0.156f, 0.001f, 1.000f, 0.001f, 0.241f, 0.015f,
            0.004f, 0.207f, 0.000f, 0.002f, 0.000f, 0.030f, 0.000f, 1.000f
        )
        val vidNegRopeless = floatArrayOf(
            0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.000f, 0.001f, 0.109f,
            0.015f, 0.000f, 0.000f, 0.012f, 0.000f, 0.110f, 0.000f, 0.000f
        )

        val pSparse = MiniVarOnnxRunner.topKMeanProb(vidPosSparse)!!
        val pStrong = MiniVarOnnxRunner.topKMeanProb(vidPosStrong)!!
        val pGolden = MiniVarOnnxRunner.topKMeanProb(bugTestVideo)!!
        val pNeg = MiniVarOnnxRunner.topKMeanProb(vidNegRopeless)!!

        // Must match Python jgt_referee2_wrist_handle.py topk_frac=0.35, topk_min=2 (k=6 of 16)
        assertEquals(0.201667f, pSparse, 1e-4f)
        assertEquals(0.995500f, pStrong, 1e-4f)
        assertEquals(0.458000f, pGolden, 1e-4f)
        assertEquals(0.041167f, pNeg, 1e-4f)

        // End-to-end without mocked pEyes: strong trace activates strongEyesPositiveShield (>= 0.85)
        val meta = ModelCalibrationMeta(
            studioGlobalGateThreshold = 0.50f,
            miniVarRopelessVetoThreshold = 0.18f,
            miniVarStrongEyesOverrideThreshold = 0.12f,
            miniVarStrongEyesPositiveShield = 0.85f
        )
        val shielded = MiniVarDecisionGate.evaluate(
            poseProb = 0.85f,
            handleProb = pStrong,
            eyeScaleConfidence = 0.80f,
            whipProb = null,
            audioConfidence = 0f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 0,
            globalGateProb = 0.45f
        )
        assertEquals(MiniVarStatus.VERIFIED, shielded.status)
        assertFalse(shielded.ropelessVeto)

        // End-to-end negative trace remains cleanly vetoed (< 0.12)
        val vetoed = MiniVarDecisionGate.evaluate(
            poseProb = 0.85f,
            handleProb = pNeg,
            eyeScaleConfidence = 0.80f,
            whipProb = 0.012f,
            audioConfidence = 0.50f,
            meta = meta,
            cropsSampled = 16,
            audioWindowsSampled = 6,
            globalGateProb = 0.65f
        )
        assertEquals(MiniVarStatus.ROPELESS_VETO, vetoed.status)
        assertTrue(vetoed.ropelessVeto)
    }

    @Test
    fun ref2EyesTopKMeanMetamorphicInvariantAndEdgeCases() {
        // Anti-rubber-stamp metamorphic invariant: 2 clear handle sightings in 16 crops must NOT collapse to 0
        val twoSightings = FloatArray(16) { idx -> if (idx == 4 || idx == 15) 1.0f else 0.0f }
        val pTwo = MiniVarOnnxRunner.topKMeanProb(twoSightings)!!
        assertTrue("Expected topKMean >= 0.30 for 2/16 handle sightings, got $pTwo", pTwo >= 0.30f)

        // Monotonicity: raising any crop score must not decrease pooled pEyes
        val threeSightings = twoSightings.copyOf().also { it[7] = 0.90f }
        val pThree = MiniVarOnnxRunner.topKMeanProb(threeSightings)!!
        assertTrue("Expected monotonicity pThree ($pThree) > pTwo ($pTwo)", pThree > pTwo)

        // Edge cases: empty, NaN/Inf, and single element
        assertNull(MiniVarOnnxRunner.topKMeanProb(FloatArray(0)))
        assertNull(MiniVarOnnxRunner.topKMeanProb(floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY)))
        assertEquals(0.75f, MiniVarOnnxRunner.topKMeanProb(floatArrayOf(0.75f, Float.NaN))!!, 1e-5f)
    }

    @Test
    fun referee2AssetDiscoveryPrefersV4WithV2Fallback() {
        assertEquals("jgt_v13_referee2_v4.onnx", MiniVarOnnxRunner.REFEREE2_V4_ONNX_NAME)
        assertEquals("jgt_v13_referee2_v2.onnx", MiniVarOnnxRunner.REFEREE2_ONNX_NAME)

        val both = MiniVarOnnxRunner.resolveReferee2ModelName { name ->
            name == "jgt_v13_referee2_v4.onnx" || name == "jgt_v13_referee2_v2.onnx"
        }
        assertEquals("jgt_v13_referee2_v4.onnx", both)

        val v2Only = MiniVarOnnxRunner.resolveReferee2ModelName { name ->
            name == "jgt_v13_referee2_v2.onnx"
        }
        assertEquals("jgt_v13_referee2_v2.onnx", v2Only)

        assertNull(MiniVarOnnxRunner.resolveReferee2ModelName { false })
    }

    @Test
    fun bundledModelMetaJsonParsesRc2Shield015ThresholdsAndSchemaHash() {
        val metaFile = java.io.File("src/main/assets/models/model_meta.json").takeIf { it.isFile }
            ?: java.io.File("app/src/main/assets/models/model_meta.json")
        assertTrue("Expected bundled model_meta.json at ${metaFile.path}", metaFile.isFile)
        val raw = metaFile.readText(Charsets.UTF_8)
        val meta = ModelCalibrationMeta.fromJson(raw)
        assertEquals(0.75f, meta.threshold, 1e-4f)
        assertEquals(0.15f, meta.miniVarRopelessVetoThreshold, 1e-4f)
        assertEquals(0.10f, meta.miniVarStrongEyesOverrideThreshold, 1e-4f)
        assertEquals(0.85f, meta.miniVarStrongEyesPositiveShield, 1e-4f)
        assertEquals("2586920bb8dbc29e", meta.channelSchemaSha256)
    }

    @Test
    fun forearmShiftMovesCropCenterPastWristAndClampsBounds() {
        val elbow = com.jumpropeai.ai.LandmarkPoint(x = 200f, y = 300f, confidence = 0.80f)
        val wrist = com.jumpropeai.ai.LandmarkPoint(x = 300f, y = 400f, confidence = 0.85f)
        val (nx, ny) = MiniVarEvidenceCollector.computeShiftedWristNorm(wrist, elbow, effW = 1000f, effH = 1000f)
        // +15% along (wrist - elbow) = (+15, +15) -> (315, 415) / 1000
        assertEquals(0.315f, nx, 1e-4f)
        assertEquals(0.415f, ny, 1e-4f)

        // Low-confidence elbow (< 0.15f) must NOT shift crop center
        val weakElbow = com.jumpropeai.ai.LandmarkPoint(x = 0f, y = 0f, confidence = 0.05f)
        val (nxNoShift, nyNoShift) = MiniVarEvidenceCollector.computeShiftedWristNorm(wrist, weakElbow, effW = 1000f, effH = 1000f)
        assertEquals(0.300f, nxNoShift, 1e-4f)
        assertEquals(0.400f, nyNoShift, 1e-4f)
    }

    @Test
    fun miniVarCacheStoreRejectsV2AndMismatchedRef2OrCEyesVersions() {
        val dir = tempFolder.newFolder("sidecars_v3")
        val file = MiniVarCacheStore.cacheFileForVideo(dir, "wave1_cache_test.mp4")
        val meta = ModelCalibrationMeta()
        val fp = VideoContentFingerprint(fileSizeBytes = 123_456L, durationMs = 15_000L, sampleHash64 = 987_654L)
        val summary = MiniVarDecisionGate.evaluate(
            poseProb = 0.90f,
            handleProb = 0.92f,
            eyeScaleConfidence = 0.85f,
            whipProb = 0.70f,
            audioConfidence = 0.65f,
            meta = meta,
            cropsSampled = 20,
            audioWindowsSampled = 4
        )
        assertTrue(MiniVarCacheStore.write(file, summary, fp))
        assertTrue(MiniVarCacheStore.isValidForFingerprint(file, fp))
        assertNotNull(MiniVarCacheStore.read(file, poseProb = 0.90f, meta = meta, expectedFingerprint = fp))

        val validText = file.readText(Charsets.UTF_8)

        // 1. Legacy v2 cache must be rejected
        file.writeText(validText.replace("version=3", "version=2"), Charsets.UTF_8)
        assertFalse(MiniVarCacheStore.isValidForFingerprint(file, fp))
        assertNull(MiniVarCacheStore.read(file, poseProb = 0.90f, meta = meta, expectedFingerprint = fp))

        // 2. Mismatched ref2Version must be rejected
        file.writeText(validText.replace(MiniVarCacheStore.ACTIVE_REF2_VERSION, "v2_legacy"), Charsets.UTF_8)
        assertFalse(MiniVarCacheStore.isValidForFingerprint(file, fp))
        assertNull(MiniVarCacheStore.read(file, poseProb = 0.90f, meta = meta, expectedFingerprint = fp))

        // 3. Mismatched cEyesFormulaVersion must be rejected
        file.writeText(validText.replace(MiniVarCacheStore.ACTIVE_CEYES_FORMULA_VERSION, "ceyes_v1_broken"), Charsets.UTF_8)
        assertFalse(MiniVarCacheStore.isValidForFingerprint(file, fp))
        assertNull(MiniVarCacheStore.read(file, poseProb = 0.90f, meta = meta, expectedFingerprint = fp))
    }

    @Test
    fun estimateTorsoPxIgnoresLowConfidenceLandmarks() {
        // Low-confidence hallucinated shoulder/hip (confidence = 0.05f) spanning 500px must be ignored
        val lowLSh = com.jumpropeai.ai.LandmarkPoint(x = 100f, y = 10f, confidence = 0.05f)
        val lowRSh = com.jumpropeai.ai.LandmarkPoint(x = 200f, y = 10f, confidence = 0.05f)
        val lowLHip = com.jumpropeai.ai.LandmarkPoint(x = 100f, y = 510f, confidence = 0.05f)
        val lowRHip = com.jumpropeai.ai.LandmarkPoint(x = 200f, y = 510f, confidence = 0.05f)

        val torsoFromLow = MiniVarEvidenceCollector.estimateTorsoPx(
            lowLSh, lowRSh, lowLHip, lowRHip, effW = 720f, effH = 1280f
        )
        val torsoFromNull = MiniVarEvidenceCollector.estimateTorsoPx(
            null, null, null, null, effW = 720f, effH = 1280f
        )
        assertEquals(
            "Low-confidence (0.05f) torso landmarks must be ignored identically to null",
            torsoFromNull,
            torsoFromLow,
            1e-4f
        )
    }

    @Test
    fun smallBitmap40x40CropSideDoesNotThrowIllegalArgumentException() {
        val side40 = MiniVarEvidenceCollector.computeCropSidePx(torsoPxInBmp = 50f, wBmp = 40, hBmp = 40)
        assertEquals(36f, side40, 1e-4f)
        val side540 = MiniVarEvidenceCollector.computeCropSidePx(torsoPxInBmp = 140f, wBmp = 540, hBmp = 960)
        assertEquals(77f, side540, 1e-4f)
    }
}
