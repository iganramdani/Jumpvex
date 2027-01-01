package com.jumpropeai.ui

import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Deterministic JVM regression tests for Wave 5 Checkpoint 1:
 * - P1-09: SkeletonCoordinateMapper.computeTransform array size contract (size 5 succeeds, size 4 fails).
 * - P1-19: Live session start conflict guard against active background Studio analysis under camera modes.
 */
class Wave5Checkpoint1RegressionTest {

    @Test
    fun computeTransform_succeedsWithTransformArraySize5_andRejectsSize4() {
        val tooSmall = FloatArray(4)
        val rejected = SkeletonCoordinateMapper.computeTransform(
            imageWidth = 720,
            imageHeight = 1280,
            destLeft = 0f,
            destTop = 0f,
            destWidth = 1080f,
            destHeight = 1920f,
            fitCenter = true,
            outTransform = tooSmall
        )
        assertFalse("FloatArray(4) must be rejected by computeTransform", rejected)

        val valid = FloatArray(SkeletonCoordinateMapper.TRANSFORM_ARRAY_SIZE)
        assertEquals(5, valid.size)
        val accepted = SkeletonCoordinateMapper.computeTransform(
            imageWidth = 720,
            imageHeight = 1280,
            destLeft = 0f,
            destTop = 0f,
            destWidth = 1080f,
            destHeight = 1920f,
            fitCenter = true,
            outTransform = valid
        )
        assertTrue("FloatArray(TRANSFORM_ARRAY_SIZE) must succeed", accepted)
        assertEquals(1.5f, valid[SkeletonCoordinateMapper.IDX_SCALE], 1e-4f)
        assertEquals(1080f, valid[SkeletonCoordinateMapper.IDX_SCALED_WIDTH], 1e-2f)
        assertEquals(1920f, valid[SkeletonCoordinateMapper.IDX_SCALED_HEIGHT], 1e-2f)
        assertEquals(0f, valid[SkeletonCoordinateMapper.IDX_OFFSET_X], 1e-2f)
        assertEquals(0f, valid[SkeletonCoordinateMapper.IDX_OFFSET_Y], 1e-2f)
    }

    @Test
    fun liveStartConflictGuard_cancelsStudioForCameraModesOnly() {
        assertTrue(shouldCancelStudioForLiveStart(isAnalyzingVideo = true, sensorMode = SensorMode.FUSION))
        assertTrue(shouldCancelStudioForLiveStart(isAnalyzingVideo = true, sensorMode = SensorMode.CAMERA_ONLY))
        assertFalse(shouldCancelStudioForLiveStart(isAnalyzingVideo = true, sensorMode = SensorMode.AUDIO_ONLY))
        assertFalse(shouldCancelStudioForLiveStart(isAnalyzingVideo = true, sensorMode = SensorMode.POCKET_IMU))
        assertFalse(shouldCancelStudioForLiveStart(isAnalyzingVideo = false, sensorMode = SensorMode.FUSION))
        assertFalse(shouldCancelStudioForLiveStart(isAnalyzingVideo = false, sensorMode = SensorMode.CAMERA_ONLY))

        val conflicting = JumpRopeUiState(
            sensorMode = SensorMode.FUSION,
            isAnalyzingVideo = true,
            videoQueueIndex = 1,
            videoQueueTotal = 3,
            videoError = null
        )
        val resolved = applyStudioCancelForLiveStart(conflicting)
        assertFalse(resolved.isAnalyzingVideo)
        assertNull(resolved.videoProgress)
        assertEquals(0, resolved.videoQueueIndex)
        assertEquals(0, resolved.videoQueueTotal)
        assertNotNull(resolved.videoError)

        val audioOnlyState = conflicting.copy(sensorMode = SensorMode.AUDIO_ONLY)
        val preserved = applyStudioCancelForLiveStart(audioOnlyState)
        assertTrue(preserved.isAnalyzingVideo)
        assertEquals(1, preserved.videoQueueIndex)
        assertEquals(3, preserved.videoQueueTotal)
        assertNull(preserved.videoError)
    }
}
