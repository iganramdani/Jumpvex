package com.jumpropeai.system

import com.jumpropeai.ai.FramingStatus
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Ui03TrackingLostFeedbackTest {

    @Test
    fun feetCutOff_requiresDebounce_thenEmitsStepBackVoiceCue() {
        val controller = TrackingLostFeedbackController(
            debounceMs = 600L,
            cooldownMs = 10_000L
        )

        assertTrue(TrackingLostFeedbackController.isTrackingLost(FramingStatus.FEET_CUT_OFF, isCameraActive = true))
        // Transient 1-frame flicker (< 600ms) must NOT trigger voice alert
        assertNull(controller.evaluateVoiceCue(1_000L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))
        assertNull(controller.evaluateVoiceCue(1_599L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))

        // Sustained >= 600ms triggers voice alert
        val cue = controller.evaluateVoiceCue(1_600L, FramingStatus.FEET_CUT_OFF, isCameraActive = true)
        assertEquals(TrackingLostFeedbackController.CUE_FEET_OUT_OF_FRAME, cue)
    }

    @Test
    fun cooldown_suppressesSpam_andFiresAgainAfterWindow() {
        val controller = TrackingLostFeedbackController(
            debounceMs = 600L,
            cooldownMs = 10_000L
        )

        assertNull(controller.evaluateVoiceCue(1_000L, FramingStatus.NO_PERSON, isCameraActive = true))
        assertEquals(
            TrackingLostFeedbackController.CUE_BODY_OUT_OF_FRAME,
            controller.evaluateVoiceCue(1_600L, FramingStatus.NO_PERSON, isCameraActive = true)
        )

        // Within 10s cooldown -> suppressed
        assertNull(controller.evaluateVoiceCue(5_000L, FramingStatus.NO_PERSON, isCameraActive = true))
        assertNull(controller.evaluateVoiceCue(11_599L, FramingStatus.NO_PERSON, isCameraActive = true))

        // After 10s cooldown -> fires again
        assertEquals(
            TrackingLostFeedbackController.CUE_BODY_OUT_OF_FRAME,
            controller.evaluateVoiceCue(11_600L, FramingStatus.NO_PERSON, isCameraActive = true)
        )
    }

    @Test
    fun nonCameraMode_andReadyFraming_neverTriggerTrackingLost() {
        val controller = TrackingLostFeedbackController(debounceMs = 600L, cooldownMs = 10_000L)

        assertFalse(TrackingLostFeedbackController.isTrackingLost(FramingStatus.FEET_CUT_OFF, isCameraActive = false))
        assertFalse(TrackingLostFeedbackController.isTrackingLost(FramingStatus.READY, isCameraActive = true))
        assertNull(controller.evaluateVoiceCue(1_000L, FramingStatus.FEET_CUT_OFF, isCameraActive = false))
        assertNull(controller.evaluateVoiceCue(2_000L, FramingStatus.FEET_CUT_OFF, isCameraActive = false))
    }

    @Test
    fun negativeOrNonMonotonicTimestamps_andRecoveryReset_areSafe() {
        val controller = TrackingLostFeedbackController(debounceMs = 600L, cooldownMs = 10_000L)

        // Negative timestamp is ignored
        assertNull(controller.evaluateVoiceCue(-100L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))

        // Start tracking lost at 2000ms, then recover to READY at 2400ms -> resets debounce
        assertNull(controller.evaluateVoiceCue(2_000L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))
        assertNull(controller.evaluateVoiceCue(2_400L, FramingStatus.READY, isCameraActive = true))

        // New loss at 2500ms must wait full 600ms (until 3100ms), not fire at 2600ms
        assertNull(controller.evaluateVoiceCue(2_500L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))
        assertNull(controller.evaluateVoiceCue(2_600L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))

        // Non-monotonic jump backwards resets debounce start safely
        assertNull(controller.evaluateVoiceCue(2_200L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))
        assertNull(controller.evaluateVoiceCue(2_799L, FramingStatus.FEET_CUT_OFF, isCameraActive = true))
        assertEquals(
            TrackingLostFeedbackController.CUE_FEET_OUT_OF_FRAME,
            controller.evaluateVoiceCue(2_800L, FramingStatus.FEET_CUT_OFF, isCameraActive = true)
        )
    }
}
