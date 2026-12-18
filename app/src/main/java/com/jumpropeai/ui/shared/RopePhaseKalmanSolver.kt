package com.jumpropeai.ui.shared

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin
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
 * Jumpvex Engine v20 ([AI-20]) - Zero-GC 2-State Wrapped-Phase Extended Kalman Filter (EKF)
 * for continuous 3D rope arc rendering and sub-frame Rope-to-Landing latency estimation.
 *
 * State vector: `x = [thetaRad, omegaRadPerSec]^T`
 * - `thetaRad` in `[0, 2*PI)` with wrapped phase innovation `atan2(sin(z - pred), cos(z - pred))`
 * - `omegaRadPerSec` in `[0, MAX_OMEGA_RAD_PER_SEC]` (rad/s)
 * - 2x2 symmetric error covariance matrix `P = [[p00, p01], [p10, p11]]` stored in primitives.
 * - Multi-modal fusion hooks: [updateFromWristOrbit], [updateFromOpticalRope], [updateFromAudioWhip],
 *   [updateFromSpm], and [updateFromJumpPeak].
 * - Running Rope-to-Landing tracking via [estimateRopeToLandingMs] and [recordLandingObservation].
 */
class RopePhaseKalmanSolver {

    @Volatile
    var thetaRad: Float = 0f
        private set

    @Volatile
    var omegaRadPerSec: Float = 0f
        private set

    // 2x2 symmetric EKF covariance matrix (Zero-GC primitives)
    private var p00: Float = INIT_P_PHASE
    private var p01: Float = 0f
    private var p10: Float = 0f
    private var p11: Float = INIT_P_OMEGA

    // Process noise Q parameters (continuous white-noise angular acceleration model)
    private var qPhaseNoise: Float = DEFAULT_Q_PHASE
    private var qOmegaNoise: Float = DEFAULT_Q_OMEGA
    private var qAccelVar: Float = DEFAULT_Q_ACCEL

    // Zero-GC running Rope-to-Landing latency tracker (ms)
    private var r2lSumMs: Double = 0.0
    private var r2lCount: Int = 0
    private var lastR2lMs: Float = Float.NaN

    @Volatile
    var meanRopeToLandingMs: Float = Float.NaN
        private set

    @Volatile
    var ropeToLandingSampleCount: Int = 0
        private set

    @Synchronized
    fun getPhaseVariance(): Float = p00

    @Synchronized
    fun getOmegaVariance(): Float = p11

    @Synchronized
    fun getLastRopeToLandingMs(): Float = lastR2lMs

    @Synchronized
    fun predict(dtSec: Float) {
        if (!dtSec.isFinite() || dtSec <= 0f) return
        val dt = dtSec.coerceAtMost(0.25f)

        val nextTheta = wrapToTwoPi(thetaRad + omegaRadPerSec * dt)
        if (!nextTheta.isFinite()) return
        thetaRad = nextTheta

        // Covariance propagation: P = F * P * F^T + Q, where F = [[1, dt], [0, 1]]
        val dt2 = dt * dt
        val dt3 = dt2 * dt
        val dt4 = dt2 * dt2
        val q00 = qPhaseNoise * dt + 0.25f * qAccelVar * dt4
        val q01 = 0.5f * qAccelVar * dt3
        val q11 = qOmegaNoise * dt + qAccelVar * dt2

        val nextP00 = p00 + dt * (p01 + p10) + dt2 * p11 + q00
        val nextP01 = p01 + dt * p11 + q01
        val nextP11 = p11 + q11

        if (nextP00.isFinite() && nextP01.isFinite() && nextP11.isFinite()) {
            p00 = nextP00.coerceIn(MIN_VAR, MAX_PHASE_VAR)
            val maxCov = sqrt(p00 * nextP11.coerceIn(MIN_VAR, MAX_OMEGA_VAR)) * 0.99f
            val clampedP01 = nextP01.coerceIn(-maxCov, maxCov)
            p01 = clampedP01
            p10 = clampedP01
            p11 = nextP11.coerceIn(MIN_VAR, MAX_OMEGA_VAR)
        }
    }

    /**
     * Updates angular velocity state from cadence SPM (measurement matrix `H = [0, 1]`).
     */
    @Synchronized
    fun updateFromSpm(spm: Float, gain: Float = 0.25f) {
        if (!spm.isFinite() || spm < 0f) return
        val targetOmega = (spm.coerceIn(0f, 600f) / 60f) * TWO_PI
        val safeGain = if (gain.isFinite()) gain else 0.25f
        val alpha = safeGain.coerceIn(0.05f, 1.0f)

        if (omegaRadPerSec <= 1e-4f) {
            omegaRadPerSec = targetOmega
            p11 = (1.5f / alpha).coerceIn(MIN_VAR, MAX_OMEGA_VAR)
            return
        }

        // Map gain to measurement variance R_omega so higher gain yields tighter tracking
        val rOmega = ((1f - alpha) / alpha).coerceIn(0.05f, 20f) * p11.coerceAtLeast(0.25f)
        updateOmegaMeasurement(targetOmega, rOmega)
    }

    /**
     * Soft phase-lock when a jump peak is detected (rope passes under feet at theta ~= PI/2).
     */
    @Synchronized
    fun updateFromJumpPeak(targetThetaRad: Float = HALF_PI, phaseGain: Float = 0.35f) {
        if (!targetThetaRad.isFinite()) return
        val safeGain = if (phaseGain.isFinite()) phaseGain else 0.35f
        val alpha = safeGain.coerceIn(0.05f, 1.0f)
        val rPhase = ((1f - alpha) / alpha).coerceIn(0.02f, 18f) * p00.coerceAtLeast(0.05f)
        updatePhaseMeasurement(targetThetaRad, rPhase)
    }

    /**
     * Multi-modal EKF fusion hook from 2D/3D wrist circular orbit phase angle (rad).
     */
    @Synchronized
    fun updateFromWristOrbit(wristPhaseRad: Float, confidence: Float = 0.80f) {
        if (!wristPhaseRad.isFinite() || !confidence.isFinite() || confidence <= 0.05f) return
        val c = confidence.coerceIn(0.10f, 1.0f)
        val rPhase = BASE_R_WRIST / (c * c)
        updatePhaseMeasurement(wristPhaseRad, rPhase)
    }

    /**
     * Multi-modal EKF fusion hook from optical sub-foot rope pass detection (rad, default PI/2).
     */
    @Synchronized
    fun updateFromOpticalRope(opticalPhaseRad: Float = HALF_PI, confidence: Float = 0.90f) {
        if (!opticalPhaseRad.isFinite() || !confidence.isFinite() || confidence <= 0.05f) return
        val c = confidence.coerceIn(0.10f, 1.0f)
        val rPhase = BASE_R_OPTICAL / (c * c)
        updatePhaseMeasurement(opticalPhaseRad, rPhase)
    }

    /**
     * Multi-modal EKF fusion hook from acoustic whip burst peak (rad, default PI/2).
     */
    @Synchronized
    fun updateFromAudioWhip(whipPhaseRad: Float = HALF_PI, confidence: Float = 0.85f) {
        if (!whipPhaseRad.isFinite() || !confidence.isFinite() || confidence <= 0.05f) return
        val c = confidence.coerceIn(0.10f, 1.0f)
        val rPhase = BASE_R_AUDIO / (c * c)
        updatePhaseMeasurement(whipPhaseRad, rPhase)
    }

    /**
     * Estimates signed time (in milliseconds) between current rope phase and the target
     * under-foot landing phase [landingPhaseRad] using wrapped phase error and EKF omega.
     * Positive values mean the rope will reach the landing phase after the current instant;
     * negative values mean the rope already passed under-foot.
     */
    @Synchronized
    fun estimateRopeToLandingMs(landingPhaseRad: Float = HALF_PI): Float {
        if (!landingPhaseRad.isFinite() || !omegaRadPerSec.isFinite() || omegaRadPerSec < MIN_OMEGA_FOR_R2L) {
            return Float.NaN
        }
        val deltaRad = wrapAngleSigned(landingPhaseRad - thetaRad)
        val ms = (deltaRad / omegaRadPerSec) * 1000f
        return if (ms.isFinite()) ms.coerceIn(-250f, 250f) else Float.NaN
    }

    /**
     * Samples [estimateRopeToLandingMs] at a detected jump/landing event and updates the
     * running [meanRopeToLandingMs] without allocating heap objects.
     */
    @Synchronized
    fun recordLandingObservation(landingPhaseRad: Float = HALF_PI): Float {
        val sampleMs = estimateRopeToLandingMs(landingPhaseRad)
        if (sampleMs.isFinite()) {
            lastR2lMs = sampleMs
            r2lSumMs += sampleMs.toDouble()
            r2lCount++
            ropeToLandingSampleCount = r2lCount
            meanRopeToLandingMs = (r2lSumMs / r2lCount.toDouble()).toFloat()
        }
        return sampleMs
    }

    @Synchronized
    fun reset() {
        thetaRad = 0f
        omegaRadPerSec = 0f
        p00 = INIT_P_PHASE
        p01 = 0f
        p10 = 0f
        p11 = INIT_P_OMEGA
        r2lSumMs = 0.0
        r2lCount = 0
        lastR2lMs = Float.NaN
        meanRopeToLandingMs = Float.NaN
        ropeToLandingSampleCount = 0
    }

    private fun updatePhaseMeasurement(zPhaseRad: Float, rPhase: Float) {
        if (!zPhaseRad.isFinite() || !rPhase.isFinite() || rPhase <= 0f) return
        // Wrapped phase innovation in [-PI, PI] via atan2(sin, cos)
        val innovation = wrapAngleSigned(zPhaseRad - thetaRad)
        val s = (p00 + rPhase).coerceAtLeast(1e-5f)
        val k0 = (p00 / s).coerceIn(0f, 1f)
        val k1 = (p10 / s).coerceIn(-MAX_OMEGA_GAIN, MAX_OMEGA_GAIN)

        val nextTheta = wrapToTwoPi(thetaRad + k0 * innovation)
        val nextOmega = (omegaRadPerSec + k1 * innovation).coerceIn(0f, MAX_OMEGA_RAD_PER_SEC)
        if (nextTheta.isFinite()) thetaRad = nextTheta
        if (nextOmega.isFinite()) omegaRadPerSec = nextOmega

        val oneMinusK0 = 1f - k0
        val nextP00 = (oneMinusK0 * p00).coerceIn(MIN_VAR, MAX_PHASE_VAR)
        val nextP01 = oneMinusK0 * p01
        val nextP11 = (p11 - k1 * p01).coerceIn(MIN_VAR, MAX_OMEGA_VAR)

        if (nextP00.isFinite() && nextP01.isFinite() && nextP11.isFinite()) {
            p00 = nextP00
            val maxCov = sqrt(nextP00 * nextP11) * 0.99f
            val clampedP01 = nextP01.coerceIn(-maxCov, maxCov)
            p01 = clampedP01
            p10 = clampedP01
            p11 = nextP11
        }
    }

    private fun updateOmegaMeasurement(zOmegaRadPerSec: Float, rOmega: Float) {
        if (!zOmegaRadPerSec.isFinite() || !rOmega.isFinite() || rOmega <= 0f) return
        val innovation = zOmegaRadPerSec - omegaRadPerSec
        val s = (p11 + rOmega).coerceAtLeast(1e-5f)
        val k0 = (p01 / s).coerceIn(-0.5f, 0.5f)
        val k1 = (p11 / s).coerceIn(0f, 1f)

        val nextTheta = wrapToTwoPi(thetaRad + k0 * innovation)
        val nextOmega = (omegaRadPerSec + k1 * innovation).coerceIn(0f, MAX_OMEGA_RAD_PER_SEC)
        if (nextTheta.isFinite()) thetaRad = nextTheta
        if (nextOmega.isFinite()) omegaRadPerSec = nextOmega

        val oneMinusK1 = 1f - k1
        val nextP00 = (p00 - k0 * p10).coerceIn(MIN_VAR, MAX_PHASE_VAR)
        val nextP01 = oneMinusK1 * p01
        val nextP11 = (oneMinusK1 * p11).coerceIn(MIN_VAR, MAX_OMEGA_VAR)

        if (nextP00.isFinite() && nextP01.isFinite() && nextP11.isFinite()) {
            p00 = nextP00
            val maxCov = sqrt(nextP00 * nextP11) * 0.99f
            val clampedP01 = nextP01.coerceIn(-maxCov, maxCov)
            p01 = clampedP01
            p10 = clampedP01
            p11 = nextP11
        }
    }

    companion object {
        private const val PI_F = PI.toFloat()
        private const val TWO_PI = (2.0 * PI).toFloat()
        private const val HALF_PI = (PI / 2.0).toFloat()

        private const val MAX_OMEGA_RAD_PER_SEC = 65.0f // ~620 RPM
        private const val MIN_OMEGA_FOR_R2L = 1.0f // ~9.5 RPM floor
        private const val MAX_OMEGA_GAIN = 6.0f

        private const val INIT_P_PHASE = 1.0f
        private const val INIT_P_OMEGA = 4.0f
        private const val MIN_VAR = 1e-4f
        private const val MAX_PHASE_VAR = 12.0f
        private const val MAX_OMEGA_VAR = 64.0f

        private const val DEFAULT_Q_PHASE = 0.04f
        private const val DEFAULT_Q_OMEGA = 0.65f
        private const val DEFAULT_Q_ACCEL = 8.0f

        private const val BASE_R_WRIST = 0.22f
        private const val BASE_R_OPTICAL = 0.08f
        private const val BASE_R_AUDIO = 0.14f

        /**
         * Wraps an angular difference onto `[-PI, PI]` using `atan2(sin(d), cos(d))`.
         */
        fun wrapAngleSigned(diffRad: Float): Float {
            if (!diffRad.isFinite()) return 0f
            return atan2(sin(diffRad.toDouble()), cos(diffRad.toDouble())).toFloat()
        }

        /**
         * Wraps an angle onto `[0, 2*PI)`.
         */
        fun wrapToTwoPi(rad: Float): Float {
            if (!rad.isFinite()) return 0f
            var next = rad % TWO_PI
            if (next < 0f) next += TWO_PI
            if (next >= TWO_PI || next == 0f) next = 0f
            return next
        }
    }
}

/**
 * Jumpvex Engine v19 ([UI-01]) - Clean Athlete Telemetry HUD snapshot.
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
