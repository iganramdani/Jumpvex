package com.jumpropeai.ai.signal

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * [SIG-04] Zero-GC Physical Scale Calibrator (Head-to-Ankle, Camera Pitch & Framing Distance).
 *
 * - Reads Android `TYPE_GRAVITY` vector `(gx, gy, gz)` at Live session start to compensate
 *   vertical projection distortion via `1 / cos(theta)` (clamped at 45° for numerical safety).
 * - Locks pixel-to-mm scale from a 1-second standing head-to-ankle observation window.
 * - Emits a pre-workout framing warning if body bounding box height is `< 35%` of frame height.
 */
class PhysicalScaleCalibrator {

    companion object {
        const val CALIBRATION_WINDOW_NS = 999_000_000L
        const val MIN_CALIBRATION_SAMPLES = 5
        const val DEFAULT_ATHLETE_HEIGHT_MM = 1700f
        const val HEAD_TO_ANKLE_HEIGHT_RATIO = 0.87f
        const val FRAMING_MIN_RATIO = 0.35f
        const val MAX_PITCH_RAD = (45.0 * PI / 180.0)
        const val MIN_HEAD_TO_ANKLE_PX = 24f
        const val FRAMING_WARNING_TEXT = "Move closer (2\u20133m) for best rope tracking"
    }

    var pitchRad: Float = 0f
        private set
    var pitchCompensationFactor: Float = 1.0f
        private set
    var mmPerPixel: Float = 3.5f
        private set
    var isLocked: Boolean = false
        private set
    var framingWarning: String? = null
        private set

    private var windowStartNs: Long = Long.MIN_VALUE
    private var sumHeadToAnklePx: Double = 0.0
    private var minHeadToAnklePx: Float = Float.POSITIVE_INFINITY
    private var maxHeadToAnklePx: Float = 0f
    private var sampleCount: Int = 0

    fun reset() {
        pitchRad = 0f
        pitchCompensationFactor = 1.0f
        mmPerPixel = 3.5f
        isLocked = false
        framingWarning = null
        windowStartNs = Long.MIN_VALUE
        sumHeadToAnklePx = 0.0
        minHeadToAnklePx = Float.POSITIVE_INFINITY
        maxHeadToAnklePx = 0f
        sampleCount = 0
    }

    /**
     * Updates camera pitch from Android `Sensor.TYPE_GRAVITY` (m/s²).
     * Assumes `gz` is perpendicular to the screen plane; upright phone has `gz ≈ 0`.
     */
    fun updateGravity(gx: Float, gy: Float, gz: Float) {
        val inPlane = hypot(gx.toDouble(), gy.toDouble())
        val rawPitch = if (inPlane < 1e-4 && abs(gz) < 1e-4f) {
            0.0
        } else {
            atan2(abs(gz.toDouble()), inPlane)
        }
        val clamped = min(rawPitch, MAX_PITCH_RAD)
        pitchRad = clamped.toFloat()
        pitchCompensationFactor = (1.0 / max(cos(clamped), 0.70710678)).toFloat()
    }

    /**
     * Observes a standing frame to check framing distance (`< 35%` warning) and lock
     * the pixel-to-mm scale factor after 1 second of stable standing frames.
     */
    fun observeStandingFrame(
        noseY: Float,
        ankleMidY: Float,
        imageHeightPx: Int,
        timestampNs: Long,
        athleteHeightMm: Float = DEFAULT_ATHLETE_HEIGHT_MM
    ) {
        if (!noseY.isFinite() || !ankleMidY.isFinite() || imageHeightPx <= 0) return

        val headToAnklePx = abs(ankleMidY - noseY)
        val bodyHeightRatio = headToAnklePx / imageHeightPx.toFloat()

        framingWarning = if (bodyHeightRatio < FRAMING_MIN_RATIO) FRAMING_WARNING_TEXT else null

        if (isLocked || headToAnklePx < MIN_HEAD_TO_ANKLE_PX) return

        if (windowStartNs == Long.MIN_VALUE) {
            windowStartNs = timestampNs
        }
        sumHeadToAnklePx += headToAnklePx.toDouble()
        if (headToAnklePx < minHeadToAnklePx) minHeadToAnklePx = headToAnklePx
        if (headToAnklePx > maxHeadToAnklePx) maxHeadToAnklePx = headToAnklePx
        sampleCount++

        val elapsedNs = timestampNs - windowStartNs
        if (elapsedNs >= CALIBRATION_WINDOW_NS && sampleCount >= MIN_CALIBRATION_SAMPLES) {
            val meanPx = (sumHeadToAnklePx / sampleCount.toDouble()).toFloat()
            // Require stable standing posture (<= 15% span) before permanently locking scale
            if (maxHeadToAnklePx - minHeadToAnklePx <= meanPx * 0.15f) {
                val physicalHeadToAnkleMm = max(athleteHeightMm, 500f) * HEAD_TO_ANKLE_HEIGHT_RATIO
                mmPerPixel = (physicalHeadToAnkleMm / max(meanPx, MIN_HEAD_TO_ANKLE_PX)) * pitchCompensationFactor
                isLocked = true
            } else {
                windowStartNs = timestampNs
                sumHeadToAnklePx = headToAnklePx.toDouble()
                minHeadToAnklePx = headToAnklePx
                maxHeadToAnklePx = headToAnklePx
                sampleCount = 1
            }
        }
    }

    fun pixelsToMm(deltaPx: Float): Float = deltaPx * mmPerPixel
}
