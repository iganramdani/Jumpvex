package com.jumpropeai.video

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.PoseFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class SidecarPoseCacheTest {

    @Test
    fun roundTripPreservesLandmarksAndFingerprint() {
        val dir = Files.createTempDirectory("jvxpose_test").toFile()
        try {
            val file = SidecarPoseCache.poseFileForVideo(dir, "sample_freestyle.mp4")
            val fp = VideoContentFingerprint(fileSizeBytes = 12_345L, durationMs = 41_200L, sampleHash64 = 987_654_321L)
            val poses = listOf(
                PoseFrame(
                    landmarks = mapOf(
                        BodyLandmark.LEFT_ANKLE to LandmarkPoint(120f, 340f, 0.92f, torsoNormalizedZ = -0.15f),
                        BodyLandmark.RIGHT_WRIST to LandmarkPoint(260f, 180f, 0.88f, torsoNormalizedZ = 0.08f)
                    ),
                    timestampMs = 33L,
                    imageWidth = 360,
                    imageHeight = 640,
                    isMirrored = false,
                    capabilities = PoseCapabilities(hasFootTriangle = true, hasWorld3D = true, maxFpsTarget = 60, backendName = "TEST")
                ),
                PoseFrame(
                    landmarks = mapOf(
                        BodyLandmark.LEFT_ANKLE to LandmarkPoint(124f, 310f, 0.95f, torsoNormalizedZ = -0.12f)
                    ),
                    timestampMs = 66L,
                    imageWidth = 360,
                    imageHeight = 640,
                    isMirrored = false,
                    capabilities = PoseCapabilities(hasFootTriangle = true, hasWorld3D = true, maxFpsTarget = 60, backendName = "TEST")
                )
            )

            val pipelineFp = 0x1234_5678_9ABC_DEF0L
            assertTrue(SidecarPoseCache.write(file, poses, fp, pipelineFingerprint = pipelineFp))
            val validBytes = file.readBytes()
            val loaded = SidecarPoseCache.read(
                file = file,
                expectedFingerprint = fp,
                expectedPipelineFingerprint = pipelineFp
            )
            assertNotNull(loaded)
            assertEquals(2, loaded!!.size)
            assertEquals(33L, loaded[0].timestampMs)
            assertEquals(360, loaded[0].imageWidth)
            assertEquals(640, loaded[0].imageHeight)
            assertTrue(loaded[0].capabilities.hasWorld3D)
            val lAnkle = loaded[0].landmarks[BodyLandmark.LEFT_ANKLE]
            assertNotNull(lAnkle)
            assertEquals(120f, lAnkle!!.x, 1e-4f)
            assertEquals(340f, lAnkle.y, 1e-4f)
            assertEquals(0.92f, lAnkle.confidence, 1e-4f)
            assertEquals(-0.15f, lAnkle.torsoNormalizedZ, 1e-4f)
            assertNull(loaded[1].landmarks[BodyLandmark.RIGHT_WRIST])

            // Pipeline fingerprint mismatch must reject & evict stale cache
            assertNull(
                SidecarPoseCache.read(
                    file = file,
                    expectedFingerprint = fp,
                    expectedPipelineFingerprint = pipelineFp xor 1L
                )
            )
            assertFalse("Stale .jvxpose must be evicted on pipeline fingerprint mismatch", file.exists())

            // Re-write and verify content fingerprint mismatch evicts stale cache
            file.writeBytes(validBytes)
            val wrongFp = fp.copy(sampleHash64 = fp.sampleHash64 + 1L)
            assertNull(SidecarPoseCache.read(file, expectedFingerprint = wrongFp))
            assertFalse("Stale .jvxpose must be evicted on content fingerprint mismatch", file.exists())

            // Legacy v1 header must return null and evict file
            val legacyBytes = validBytes.copyOf()
            legacyBytes[4] = 1
            legacyBytes[5] = 0
            legacyBytes[6] = 0
            legacyBytes[7] = 0
            val legacy = File(dir, "legacy_v1.jvxpose").apply { writeBytes(legacyBytes) }
            assertNull(SidecarPoseCache.read(legacy, expectedFingerprint = fp, expectedPipelineFingerprint = pipelineFp))
            assertFalse("Legacy v1 .jvxpose must be evicted", legacy.exists())

            // Truncated file must return null safely and be evicted
            val trunc = File(dir, "trunc.jvxpose")
            trunc.writeBytes(validBytes.copyOf(80))
            assertNull(SidecarPoseCache.read(trunc, expectedFingerprint = fp))
            assertFalse("Corrupt truncated .jvxpose must be evicted", trunc.exists())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun poseFileForVideoSanitizesSubpathsAndWriteCleansUpTempOnFailure() {
        val dir = Files.createTempDirectory("jvxpose_fail_test").toFile()
        try {
            val sanitized = SidecarPoseCache.poseFileForVideo(dir, "DCIM/Camera/clip.mp4")
            assertEquals(dir.canonicalPath, sanitized.parentFile!!.canonicalPath)
            assertEquals("clip.jvxpose", sanitized.name)

            // Non-empty directory at target path forces move/rename failure; .tmp must be cleaned up
            val targetDir = File(dir, "blocked.jvxpose")
            targetDir.mkdirs()
            File(targetDir, "keep.txt").writeText("occupied")
            val poses = listOf(
                PoseFrame(
                    landmarks = mapOf(BodyLandmark.LEFT_ANKLE to LandmarkPoint(10f, 20f, 0.9f)),
                    timestampMs = 33L,
                    imageWidth = 360,
                    imageHeight = 640,
                    isMirrored = false,
                    capabilities = PoseCapabilities(hasFootTriangle = true, hasWorld3D = false, maxFpsTarget = 60, backendName = "TEST")
                )
            )
            assertFalse(SidecarPoseCache.write(targetDir, poses))
            val tmp = File(dir, "blocked.jvxpose.tmp")
            assertFalse("Orphaned .tmp file leaked after failed write", tmp.exists())
        } finally {
            dir.deleteRecursively()
        }
    }
}
