package com.jumpropeai.system

import android.content.pm.ServiceInfo
import android.os.Build
import com.jumpropeai.ui.SensorMode
import org.junit.Assert.*
import org.junit.Test

class ThermalGovernorTest {
    @Test fun thermalTierReducesOnlySecondaryRenderCadence() {
        assertEquals(33.333f, ThermalTier.WARM.aiInferenceGridMs, .001f)
        assertEquals(33.333f, ThermalTier.HOT.aiInferenceGridMs, .001f)
        assertFalse(ThermalTier.WARM.shouldRenderSecondaryCanvas(33, 1))
        assertTrue(ThermalTier.WARM.shouldRenderSecondaryCanvas(68, 1))
        assertFalse(ThermalTier.HOT.shouldRenderSecondaryCanvas(68, 1))
        assertTrue(ThermalTier.HOT.shouldRenderSecondaryCanvas(101, 1))
    }

    @Test fun p0_07_workoutForegroundServiceResolveServiceTypeRespectsSensorMode() {
        // AUDIO_ONLY must NEVER declare CAMERA even when CAMERA permission is granted
        val audioOnlyType = WorkoutForegroundService.resolveServiceType(
            sensorMode = SensorMode.AUDIO_ONLY,
            hasCameraPermission = true,
            hasAudioPermission = true,
            sdkInt = Build.VERSION_CODES.UPSIDE_DOWN_CAKE
        )
        assertEquals(0, audioOnlyType and ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        assertNotEquals(0, audioOnlyType and ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)

        // POCKET_IMU must resolve cleanly to HEALTH on API 34+ without CAMERA or MICROPHONE
        val pocketImuType = WorkoutForegroundService.resolveServiceType(
            sensorMode = SensorMode.POCKET_IMU,
            hasCameraPermission = false,
            hasAudioPermission = false,
            sdkInt = Build.VERSION_CODES.UPSIDE_DOWN_CAKE
        )
        assertEquals(0, pocketImuType and ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        assertEquals(0, pocketImuType and ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        assertEquals(ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH, pocketImuType)
    }
}
