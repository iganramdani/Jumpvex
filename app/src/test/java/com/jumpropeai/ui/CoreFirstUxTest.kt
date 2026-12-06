package com.jumpropeai.ui

import com.jumpropeai.ui.components.SettingsCategory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [UI-06] Core-First UX & Peripheral Feature Freeze (Progressive Disclosure) unit tests.
 */
class CoreFirstUxTest {

    @Test
    fun primarySensorCycleExcludesPocketImu() {
        assertEquals(SensorMode.AUDIO_ONLY, SensorMode.nextCoreMode(SensorMode.FUSION))
        assertEquals(SensorMode.CAMERA_ONLY, SensorMode.nextCoreMode(SensorMode.AUDIO_ONLY))
        assertEquals(SensorMode.FUSION, SensorMode.nextCoreMode(SensorMode.CAMERA_ONLY))
    }

    @Test
    fun pocketImuExitsCleanlyToCoreFusionOnPrimaryCycle() {
        assertTrue(SensorMode.POCKET_IMU.isLabsOnly)
        assertFalse(SensorMode.FUSION.isLabsOnly)
        assertFalse(SensorMode.AUDIO_ONLY.isLabsOnly)
        assertFalse(SensorMode.CAMERA_ONLY.isLabsOnly)
        assertEquals(SensorMode.FUSION, SensorMode.nextCoreMode(SensorMode.POCKET_IMU))
    }

    @Test
    fun settingsSheetExposesLabsCategoryForPeripheralFeatures() {
        assertTrue(SettingsCategory.entries.contains(SettingsCategory.LABS))
        assertEquals("Labs", SettingsCategory.LABS.label)
    }
}
