package com.jumpropeai.ui.shared

import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Camera view projection for the 3D catenary rope phase arc rendered by [SkeletonStyleRenderer].
 */
enum class RopeArcProjection(val label: String) {
    FRONT("Front"),
    SIDE("Side"),
    TOP("Top")
}

/**
 * Jumpvex Engine v19 ([UI-01]) — Zero-GC 2-State Kalman Phase Tracker for continuous 3D rope arc rendering.
 *
 * Tracks continuous rope phase angle [thetaRad] in `[0, 2*PI)` and angular velocity [omegaRadPerSec]
 * (rad/s) driven by live SPM cadence and jump-peak phase locks.
 */
class RopePhaseKalmanSolver {
    var thetaRad: Float = 0f
        private set
    var omegaRadPerSec: Float = 0f
        private set

    fun predict(dtSec: Float) {
        if (!dtSec.isFinite() || dtSec <= 0f) return
        val clampedDt = dtSec.coerceAtMost(0.25f)
        var next = thetaRad + omegaRadPerSec * clampedDt
        if (!next.isFinite()) return
        next %= TWO_PI
        if (next < 0f) next += TWO_PI
        thetaRad = next
    }

    fun updateFromSpm(spm: Float, gain: Float = 0.25f) {
        if (!spm.isFinite() || spm < 0f) return
        val targetOmega = (spm.coerceIn(0f, 600f) / 60f) * TWO_PI
        val alpha = gain.coerceIn(0.05f, 1.0f)
        omegaRadPerSec = if (omegaRadPerSec <= 1e-4f) {
            targetOmega
        } else {
            omegaRadPerSec + alpha * (targetOmega - omegaRadPerSec)
        }
    }

    /**
     * Soft phase-lock when a jump peak is detected (rope passes under feet at theta ~= PI/2).
     */
    fun updateFromJumpPeak(targetThetaRad: Float = HALF_PI, phaseGain: Float = 0.35f) {
        if (!targetThetaRad.isFinite()) return
        var err = (targetThetaRad - thetaRad) % TWO_PI
        if (err > PI_F) err -= TWO_PI
        if (err < -PI_F) err += TWO_PI
        var next = thetaRad + err * phaseGain.coerceIn(0.05f, 1.0f)
        next %= TWO_PI
        if (next < 0f) next += TWO_PI
        thetaRad = next
    }

    fun reset() {
        thetaRad = 0f
        omegaRadPerSec = 0f
    }

    companion object {
        private const val PI_F = PI.toFloat()
        private const val TWO_PI = (2.0 * PI).toFloat()
        private const val HALF_PI = (PI / 2.0).toFloat()
    }
}

/**
 * Jumpvex Engine v19 ([UI-01]) — Clean Athlete Telemetry HUD snapshot.
 *
 * Translates raw neural/DSP telemetry into athlete-readable metrics:
 * - `ON PACE FOR ...` (projected jump count for the active timed target)
 * - `RHYTHM %` (cadence consistency `0..100` from inter-jump interval CV)
 * - `Rope-to-Landing ms` (sub-frame `[CAM-05]` latency in ms)
 */
data class AthleteHudMetrics(
    val onPaceForLabel: String?,
    val rhythmPercent: Int,
    val ropeToLandingLabel: String
) {
    companion object {
        fun compute(
            jumpCount: Int,
            elapsedMs: Long,
            targetDurationMs: Long,
            recentIntervalsMs: FloatArray,
            ropeToLandingMs: Float?
        ): AthleteHudMetrics {
            val paceLabel = if (jumpCount > 0 && elapsedMs >= 1_000L && targetDurationMs > 0L) {
                val projected = (jumpCount.toDouble() * targetDurationMs.toDouble() / elapsedMs.toDouble())
                    .roundToInt()
                    .coerceAtLeast(jumpCount)
                "ON PACE FOR $projected"
            } else {
                null
            }

            var validCount = 0
            var sum = 0.0
            for (i in recentIntervalsMs.indices) {
                val v = recentIntervalsMs[i]
                if (v.isFinite() && v > 50f && v < 5_000f) {
                    sum += v.toDouble()
                    validCount++
                }
            }
            val rhythmPct = if (validCount >= 2 && sum > 0.0) {
                val mean = sum / validCount
                var sqDiff = 0.0
                for (i in recentIntervalsMs.indices) {
                    val v = recentIntervalsMs[i]
                    if (v.isFinite() && v > 50f && v < 5_000f) {
                        val d = v.toDouble() - mean
                        sqDiff += d * d
                    }
                }
                val stdDev = sqrt(sqDiff / validCount)
                val cv = stdDev / mean
                ((1.0 - cv) * 100.0).roundToInt().coerceIn(0, 100)
            } else {
                0
            }

            val rtlLabel = if (ropeToLandingMs != null && ropeToLandingMs.isFinite()) {
                "${ropeToLandingMs.roundToInt()} ms"
            } else {
                "--"
            }

            return AthleteHudMetrics(
                onPaceForLabel = paceLabel,
                rhythmPercent = rhythmPct,
                ropeToLandingLabel = rtlLabel
            )
        }
    }
}
