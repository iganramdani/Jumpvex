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

            assertTrue(SidecarPoseCache.write(file, poses, fp))
            val loaded = SidecarPoseCache.read(file, expectedFingerprint = fp)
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

            // Fingerprint mismatch must reject stale cache
            val wrongFp = fp.copy(sampleHash64 = fp.sampleHash64 + 1L)
            assertNull(SidecarPoseCache.read(file, expectedFingerprint = wrongFp))

            // Truncated file must return null safely
            val trunc = File(dir, "trunc.jvxpose")
            trunc.writeBytes(file.readBytes().copyOf(80))
            assertNull(SidecarPoseCache.read(trunc, expectedFingerprint = fp))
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
