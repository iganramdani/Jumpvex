package com.jumpropeai.ui

import android.app.Activity
import android.content.pm.ActivityInfo
import android.view.WindowManager

internal fun shouldLockScreenForWorkout(
    isCountingDown: Boolean,
    isSessionRunning: Boolean
): Boolean = isCountingDown || isSessionRunning

internal interface ScreenLockTarget {
    fun addKeepScreenOn()
    fun clearKeepScreenOn()
    fun getRequestedOrientation(): Int
    fun setRequestedOrientation(orientation: Int)
}

internal class ActivityScreenLockTarget(
    private val activity: Activity
) : ScreenLockTarget {
    override fun addKeepScreenOn() {
        activity.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    override fun clearKeepScreenOn() {
        activity.window?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    override fun getRequestedOrientation(): Int = activity.requestedOrientation

    override fun setRequestedOrientation(orientation: Int) {
        activity.requestedOrientation = orientation
    }
}

/**
 * Manages [WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON] and
 * [ActivityInfo.SCREEN_ORIENTATION_LOCKED] during the 3-2-1 pre-start countdown
 * and active workout session, restoring the previous orientation on release.
 */
internal class WorkoutScreenLockController {
    private var isLocked: Boolean = false
    private var previousOrientation: Int? = null

    fun acquire(target: ScreenLockTarget) {
        if (!isLocked) {
            previousOrientation = target.getRequestedOrientation()
            isLocked = true
        }
        target.addKeepScreenOn()
        target.setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_LOCKED)
    }

    fun release(target: ScreenLockTarget) {
        if (!isLocked) return
        target.clearKeepScreenOn()
        target.setRequestedOrientation(
            previousOrientation ?: ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        )
        previousOrientation = null
        isLocked = false
    }
}
