package com.jumpropeai.ai.temporal

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class MiniVarCollectorAndChunkTest {

    private fun dummyPatch(tag: Int): ByteArray = ByteArray(16) { (tag and 0xFF).toByte() }

    @Test
    fun sixtySecondVideoDistributes100BucketsEvenlyAcrossDuration() {
        val durationMs = 60_000L
        val collector = MiniVarEvidenceCollector(videoDurationMs = durationMs)
        assertEquals(100, MiniVarEvidenceCollector.MAX_WRIST_CROPS)

        val capturedTimestamps = ArrayList<Long>()
        val totalFrames = 1800 // 30 FPS * 60s
        for (frameIdx in 0 until totalFrames) {
            val tsMs = (frameIdx * 1000L) / 30L
            val wantedBefore = collector.wantsCropAt(tsMs)
            val token = collector.evaluateCaptureAndRecordScale(
                frameTimestampMs = tsMs,
                wristConfidence = 0.85f,
                scaleConf = 0.80f
            )
            if (token != MiniVarEvidenceCollector.CAPTURE_SKIP) {
                assertTrue("Expected wantsCropAt=true before capture at ts=$tsMs", wantedBefore)
                assertTrue(collector.commitCapturedCrop(token, dummyPatch(frameIdx)))
                capturedTimestamps.add(tsMs)
                assertFalse("Bucket should be marked filled immediately at ts=$tsMs", collector.wantsCropAt(tsMs))
            }
        }

        assertEquals(100, collector.cropCount())
        assertEquals(100, capturedTimestamps.size)
        assertFalse(collector.needsMoreCrops())
        // Verify full span coverage from start [0..600ms) to end [59400..60000ms)
        assertTrue(capturedTimestamps.first() < 600L)
        assertTrue(capturedTimestamps.last() >= 59_400L)
        val uniqueBuckets = capturedTimestamps.map { collector.bucketIndexFor(it) }.toSet()
        assertEquals(100, uniqueBuckets.size)
        assertEquals(0.80f, collector.meanEyeScaleConfidence(), 1e-4f)
    }

    @Test
    fun shortFortyFrameVideoYieldsAtMost40UniqueBucketsWithoutDuplicates() {
        val totalFrames = 40
        val durationMs = (totalFrames * 1000L) / 30L // ~1333 ms
        val collector = MiniVarEvidenceCollector(videoDurationMs = durationMs)

        val capturedBuckets = ArrayList<Int>()
        for (frameIdx in 0 until totalFrames) {
            val tsMs = (frameIdx * 1000L) / 30L
            val token = collector.evaluateCaptureAndRecordScale(
                frameTimestampMs = tsMs,
                wristConfidence = 0.90f,
                scaleConf = 0.75f
            )
            if (token >= 0) {
                assertTrue(collector.commitCapturedCrop(token, dummyPatch(frameIdx)))
                capturedBuckets.add(token)
            }
        }

        assertTrue("Expected <= 40 crops, got ${collector.cropCount()}", collector.cropCount() <= 40)
        assertEquals(capturedBuckets.size, collector.cropCount())
        assertEquals("Buckets must be unique with no duplicates", capturedBuckets.size, capturedBuckets.toSet().size)
        assertTrue("Short video should still capture multiple buckets", collector.cropCount() >= 30)
    }

    @Test
    fun lowConfidenceWristsEarlyInBucketAllowLaterValidFrameToFillBucket() {
        val durationMs = 10_000L // 100 ms per bucket
        val collector = MiniVarEvidenceCollector(videoDurationMs = durationMs)

        // Bucket 0 covers [0..99] ms: first two frames have low wrist confidence (< 0.25f)
        val low1 = collector.evaluateCaptureAndRecordScale(frameTimestampMs = 0L, wristConfidence = 0.10f, scaleConf = 0.9f)
        val low2 = collector.evaluateCaptureAndRecordScale(frameTimestampMs = 33L, wristConfidence = 0.24f, scaleConf = 0.9f)
        assertEquals(MiniVarEvidenceCollector.CAPTURE_SKIP, low1)
        assertEquals(MiniVarEvidenceCollector.CAPTURE_SKIP, low2)
        assertTrue("Bucket 0 must still want a crop after low-confidence frames", collector.wantsCropAt(66L))
        assertEquals(0, collector.cropCount())

        // Third frame in bucket 0 has valid wrist confidence (>= 0.25f) -> fills bucket 0
        val valid = collector.evaluateCaptureAndRecordScale(frameTimestampMs = 66L, wristConfidence = 0.25f, scaleConf = 0.9f)
        assertEquals(0, valid)
        assertTrue(collector.commitCapturedCrop(valid, dummyPatch(1)))
        assertEquals(1, collector.cropCount())
        assertFalse("Bucket 0 should be closed once filled", collector.wantsCropAt(90L))

        // Duplicate commit attempt on same bucket must be rejected
        assertFalse(collector.commitCapturedCrop(0, dummyPatch(2)))
        assertEquals(1, collector.cropCount())
    }

    @Test
    fun skippedLowResFramesDoNotDiluteMeanEyeScaleConfidence() {
        val durationMs = 60_000L
        val collector = MiniVarEvidenceCollector(maxCrops = 50, videoDurationMs = durationMs)

        // Capture 50 high-res crops with scaleConf = 0.85f across all 50 buckets
        for (b in 0 until 50) {
            val tsMs = b * (durationMs / 50L) + 10L
            val token = collector.evaluateCaptureAndRecordScale(
                frameTimestampMs = tsMs,
                wristConfidence = 0.90f,
                scaleConf = 0.85f
            )
            assertEquals(b, token)
            assertTrue(collector.commitCapturedCrop(token, dummyPatch(b), 0.85f))
        }

        // Feed 1,000 skipped low-res frames (scaleConf = 0.05f) after buckets are filled
        for (i in 0 until 1_000) {
            val tsMs = (i * 59L) % durationMs
            val token = collector.evaluateCaptureAndRecordScale(
                frameTimestampMs = tsMs,
                wristConfidence = 0.90f,
                scaleConf = 0.05f
            )
            assertEquals(MiniVarEvidenceCollector.CAPTURE_SKIP, token)
        }

        assertEquals(50, collector.cropCount())
        assertEquals(
            "Skipped frames must NEVER dilute meanEyeScaleConfidence",
            0.85f,
            collector.meanEyeScaleConfidence(),
            1e-4f
        )
    }

    @Test
    fun chunked20CropInferenceMatchesMonolithicAggregationIdentically() {
        for (totalCrops in intArrayOf(100, 53, 19, 1)) {
            val expectedProbs = FloatArray(totalCrops) { i ->
                // Deterministic pseudo-varied probabilities in [0.05, 0.98]
                val x = ((i * 37 + 13) % 94) / 100f
                0.05f + x
            }
            val chunkSizes = ArrayList<Int>()
            val chunked = MiniVarOnnxRunner.inferChunkedProbs(
                totalCrops = totalCrops,
                maxBatch = MiniVarOnnxRunner.MAX_INFER_BATCH
            ) { startIdx, count, dst ->
                assertTrue("Chunk size must be <= MAX_INFER_BATCH", count <= MiniVarOnnxRunner.MAX_INFER_BATCH)
                chunkSizes.add(count)
                System.arraycopy(expectedProbs, startIdx, dst, startIdx, count)
                count
            }

            assertNotNull(chunked)
            assertEquals(totalCrops, chunked!!.size)
            for (i in 0 until totalCrops) {
                assertEquals(expectedProbs[i], chunked[i], 0f)
            }

            val chunkedTopK = MiniVarOnnxRunner.topKMeanProb(chunked)
            val monolithicTopK = MiniVarOnnxRunner.topKMeanProb(expectedProbs)
            assertNotNull(chunkedTopK)
            assertNotNull(monolithicTopK)
            assertTrue(
                "Chunked topK ($chunkedTopK) must match monolithic ($monolithicTopK) for N=$totalCrops",
                abs(chunkedTopK!! - monolithicTopK!!) <= 1e-6f
            )
            if (totalCrops == 100) {
                assertEquals(listOf(20, 20, 20, 20, 20), chunkSizes)
            } else if (totalCrops == 53) {
                assertEquals(listOf(20, 20, 13), chunkSizes)
            }
        }
    }

    @Test
    fun legacyStrideFallbackWorksWhenDurationOrTimestampMissing() {
        val collector = MiniVarEvidenceCollector(maxCrops = 10, sampleStrideFrames = 5, videoDurationMs = 0L)
        assertTrue(collector.wantsCropAt(-1L))
        for (frame in 1..15) {
            val token = collector.evaluateCaptureAndRecordScale(
                frameTimestampMs = -1L,
                wristConfidence = 0.80f,
                scaleConf = 0.70f
            )
            if (token != MiniVarEvidenceCollector.CAPTURE_SKIP) {
                assertEquals(MiniVarEvidenceCollector.CAPTURE_STRIDE, token)
                assertTrue(collector.commitCapturedCrop(token, dummyPatch(frame)))
            }
        }
        // Stride=5 captures frame 1, 5, 10, 15 -> 4 crops
        assertEquals(4, collector.cropCount())
    }
}
