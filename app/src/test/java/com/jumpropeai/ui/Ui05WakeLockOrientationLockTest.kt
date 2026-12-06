package com.jumpropeai.ui

import android.content.pm.ActivityInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Ui05WakeLockOrientationLockTest {

    private class FakeScreenLockTarget(
        initialOrientation: Int = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
    ) : ScreenLockTarget {
        var keepScreenOn: Boolean = false
        var addCalls: Int = 0
        var clearCalls: Int = 0
        var orientation: Int = initialOrientation

        override fun addKeepScreenOn() {
            keepScreenOn = true
            addCalls++
        }

        override fun clearKeepScreenOn() {
            keepScreenOn = false
            clearCalls++
        }

        override fun getRequestedOrientation(): Int = orientation

        override fun setRequestedOrientation(orientation: Int) {
            this.orientation = orientation
        }
    }

    @Test
    fun shouldLockScreenForWorkout_activeDuringCountdownOrRunning() {
        assertFalse(shouldLockScreenForWorkout(isCountingDown = false, isSessionRunning = false))
        assertTrue(shouldLockScreenForWorkout(isCountingDown = true, isSessionRunning = false))
        assertTrue(shouldLockScreenForWorkout(isCountingDown = false, isSessionRunning = true))
        assertTrue(shouldLockScreenForWorkout(isCountingDown = true, isSessionRunning = true))
    }

    @Test
    fun acquireAndRelease_setsKeepScreenOnAndLocksOrientationThenRestoresPrevious() {
        val target = FakeScreenLockTarget(initialOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT)
        val controller = WorkoutScreenLockController()

        controller.acquire(target)
        assertTrue(target.keepScreenOn)
        assertEquals(ActivityInfo.SCREEN_ORIENTATION_LOCKED, target.orientation)

        controller.release(target)
        assertFalse(target.keepScreenOn)
        assertEquals(ActivityInfo.SCREEN_ORIENTATION_PORTRAIT, target.orientation)
    }

    @Test
    fun repeatedAcquire_preservesOriginalOrientationForRestore() {
        val target = FakeScreenLockTarget(initialOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED)
        val controller = WorkoutScreenLockController()

        controller.acquire(target)
        controller.acquire(target)
        assertTrue(target.keepScreenOn)
        assertEquals(ActivityInfo.SCREEN_ORIENTATION_LOCKED, target.orientation)

        controller.release(target)
        assertFalse(target.keepScreenOn)
        assertEquals(ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED, target.orientation)
    }

    @Test
    fun releaseWhenNotLocked_isNoOp() {
        val target = FakeScreenLockTarget(initialOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT)
        val controller = WorkoutScreenLockController()

        controller.release(target)
        assertEquals(0, target.clearCalls)
        assertEquals(ActivityInfo.SCREEN_ORIENTATION_PORTRAIT, target.orientation)
    }
}
