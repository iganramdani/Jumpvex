package com.jumpropeai.camera

/** Camera2 requests selected once at binding time, never in the frame callback. */
internal object Camera2Policy {
    data class Fps(val first: Int, val second: Int)
    data class Selection(val fps: Fps?, val evSteps: Int?, val shutterNs: Long?)

    fun choose(
        hardwareLevel: Int?, lowLight: Boolean,
        fpsPairs: IntArray, evMin: Int?, evMax: Int?, stepNumerator: Int?, stepDenominator: Int?,
        exposureMinNs: Long?, exposureMaxNs: Long?
    ): Selection {
        if (hardwareLevel == null || hardwareLevel == 2) return Selection(null, null, null)
        // Normal JumpRope sessions run at default 30 FPS on CameraX; only apply low-light AE compensation.
        // AE compensation preserves automatic exposure. Manual sensor time would require
        // disabling AE and setting ISO, which is unsafe across Camera2 devices.
        val ev = if (lowLight && evMin != null && evMax != null && evMin <= evMax &&
            stepNumerator != null && stepNumerator > 0 && stepDenominator != null && stepDenominator > 0 &&
            exposureMinNs != null && exposureMaxNs != null && exposureMinNs > 0 && exposureMinNs <= exposureMaxNs
        ) {
            val target = (-2L * stepDenominator / stepNumerator).toInt()
            if (target < 0 && evMin <= target) target.coerceAtMost(evMax) else null
        } else null
        return Selection(null, ev, null)
    }
}
