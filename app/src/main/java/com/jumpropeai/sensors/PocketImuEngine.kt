package com.jumpropeai.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

data class PocketJumpEvent(
    val timestampMs: Long,
    val flightTimeMs: Long,
    val peakImpactG: Float,
    val isDoubleUnder: Boolean,
    val groundContactTimeMs: Long = 0L,
    val jumpHeightCm: Float = 0f,
    val reactiveStrengthIndex: Float = 0f,
    val spinDegrees: Int = 0
)

/**
 * Jumpvex v4.2 / [SIG-12] - 100% Phone-Only World-Frame Pocket / Waistband 100 Hz IMU Engine (Zero-GC).
 *
 * Projects 3-axis linear acceleration into the world-vertical upward axis using
 * `TYPE_GAME_ROTATION_VECTOR` quaternion rotation (falling back seamlessly to `TYPE_GRAVITY`
 * unit-vector projection when unavailable), applies a Zero-GC 2nd-order Butterworth LPF (18 Hz @ 100 Hz),
 * extracts ballistic flight time, GCT, jump height, RSI, vertical velocity/jerk plyometrics,
 * and integrates world-vertical gyroscope yaw for 180/360 degree freestyle spin detection.
 */
class PocketImuEngine {

    private companion object {
        const val GRAVITY_MS2 = 9.80665f
        const val MIN_FLIGHT_MS = 115L
        const val MAX_FLIGHT_MS = 680L
        const val MIN_GCT_MS = 70L
        const val MAX_GCT_MS = 600L
        const val DOUBLE_UNDER_FLIGHT_MS = 260L
        const val MIN_LANDING_IMPULSE_MS2 = 8.5f
        const val ADAPTIVE_LANDING_MIN_MS2 = 6.5f
        const val ADAPTIVE_LANDING_MAX_MS2 = 11.5f
        const val FREEFALL_ENTER_MS2 = -3.2f
        const val REFRACTORY_MS = 190L
        const val GRAVITY_EMA_ALPHA = 0.08f
        const val DENORMAL_EPS = 1e-12f

        // 2nd-order Butterworth LPF coefficients (fc = 18 Hz, fs = 100 Hz)
        const val BIQUAD_B0 = 0.17510f
        const val BIQUAD_B1 = 0.35020f
        const val BIQUAD_B2 = 0.17510f
        const val BIQUAD_A1 = -0.51931f
        const val BIQUAD_A2 = 0.21970f

        const val RAD_TO_DEG = (180.0 / PI).toFloat()
        const val SPIN_180_MIN_DEG = 135f
        const val SPIN_360_MIN_DEG = 290f
    }

    // Fallback gravity vector (Android TYPE_GRAVITY points upward, opposite gravity)
    private var gx = 0f
    private var gy = 9.81f
    private var gz = 0f
    private var hasGravity = false

    // World-frame upward unit vector from TYPE_GAME_ROTATION_VECTOR quaternion (3rd row of R(q))
    private var worldUpX = 0f
    private var worldUpY = 1f
    private var worldUpZ = 0f
    private var hasQuaternion = false

    // 2nd-order Butterworth Direct Form II Transposed state (Zero-GC)
    private var biquadZ1 = 0f
    private var biquadZ2 = 0f
    private var hasBiquadInit = false

    private var smoothedVert = 0f
    private var prevFilteredVert = 0f
    private var prevAccelTsMs = -1L
    private var verticalVelocityMs = 0f
    private var verticalJerkMs3 = 0f

    private var inFreeFall = false
    private var freeFallStartMs = -1L
    private var minFreeFallAccel = 0f
    private var lastJumpMs = -10_000L
    private var pendingGctMs = 0L
    private var adaptiveLandingThreshold = MIN_LANDING_IMPULSE_MS2
    private var impactPeakEma = MIN_LANDING_IMPULSE_MS2

    // World-vertical gyroscope yaw integration for 180/360 freestyle spin detection
    private var prevGyroTsMs = -1L
    private var flightYawRad = 0f

    @Volatile
    var totalJumps: Int = 0
        private set

    @Volatile
    var doubleUnderCount: Int = 0
        private set

    @Volatile
    var spin180Count: Int = 0
        private set

    @Volatile
    var spin360Count: Int = 0
        private set

    @Volatile
    var lastVerticalAccelMs2: Float = 0f
        private set

    @Volatile
    var lastVerticalVelocityMs: Float = 0f
        private set

    @Volatile
    var lastVerticalJerkMs3: Float = 0f
        private set

    @Volatile
    var lastJumpHeightCm: Float = 0f
        private set

    @Volatile
    var lastGctMs: Long = 0L
        private set

    @Volatile
    var lastRsi: Float = 0f
        private set

    private fun flushDenormal(v: Float): Float = if (abs(v) < DENORMAL_EPS) 0f else v

    fun reset() {
        gx = 0f
        gy = 9.81f
        gz = 0f
        hasGravity = false
        worldUpX = 0f
        worldUpY = 1f
        worldUpZ = 0f
        hasQuaternion = false
        biquadZ1 = 0f
        biquadZ2 = 0f
        hasBiquadInit = false
        smoothedVert = 0f
        prevFilteredVert = 0f
        prevAccelTsMs = -1L
        verticalVelocityMs = 0f
        verticalJerkMs3 = 0f
        inFreeFall = false
        freeFallStartMs = -1L
        minFreeFallAccel = 0f
        lastJumpMs = -10_000L
        pendingGctMs = 0L
        adaptiveLandingThreshold = MIN_LANDING_IMPULSE_MS2
        impactPeakEma = MIN_LANDING_IMPULSE_MS2
        prevGyroTsMs = -1L
        flightYawRad = 0f
        totalJumps = 0
        doubleUnderCount = 0
        spin180Count = 0
        spin360Count = 0
        lastVerticalAccelMs2 = 0f
        lastVerticalVelocityMs = 0f
        lastVerticalJerkMs3 = 0f
        lastJumpHeightCm = 0f
        lastGctMs = 0L
        lastRsi = 0f
    }

    /**
     * Updates the world-frame upward unit vector from Android `TYPE_GAME_ROTATION_VECTOR`
     * quaternion components `(qx, qy, qz, qw)`. If [qw] is omitted/NaN, derives `qw = sqrt(1 - qx^2 - qy^2 - qz^2)`.
     */
    fun updateRotationQuaternion(qx: Float, qy: Float, qz: Float, qw: Float = Float.NaN) {
        if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite()) return
        val rawW = if (qw.isFinite()) {
            qw
        } else {
            sqrt(max(0f, 1f - qx * qx - qy * qy - qz * qz))
        }
        val norm = sqrt(rawW * rawW + qx * qx + qy * qy + qz * qz)
        if (!norm.isFinite() || norm < 1e-5f) return
        val inv = 1f / norm
        val nw = rawW * inv
        val nx = qx * inv
        val ny = qy * inv
        val nz = qz * inv

        // 3rd row of device-to-world rotation matrix R(q) maps device vector -> World +Z (upward)
        worldUpX = flushDenormal(2f * (nx * nz - nw * ny))
        worldUpY = flushDenormal(2f * (ny * nz + nw * nx))
        worldUpZ = flushDenormal(1f - 2f * (nx * nx + ny * ny))
        hasQuaternion = true
    }

    fun updateGravity(x: Float, y: Float, z: Float) {
        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return
        if (!hasGravity) {
            gx = flushDenormal(x)
            gy = flushDenormal(y)
            gz = flushDenormal(z)
            hasGravity = true
        } else {
            gx = flushDenormal(gx + GRAVITY_EMA_ALPHA * (x - gx))
            gy = flushDenormal(gy + GRAVITY_EMA_ALPHA * (y - gy))
            gz = flushDenormal(gz + GRAVITY_EMA_ALPHA * (z - gz))
        }
    }

    /**
     * Feeds 3-axis gyroscope angular velocity (rad/s) at [timestampMs] for world-frame
     * vertical-axis yaw integration (180/360 degree freestyle spin detection).
     */
    fun updateGyroscope(wx: Float, wy: Float, wz: Float, timestampMs: Long) {
        if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) return
        val prevTs = prevGyroTsMs
        prevGyroTsMs = timestampMs
        if (prevTs < 0L) return
        val dtMs = timestampMs - prevTs
        if (dtMs !in 1L..100L) return
        if (!inFreeFall) return

        val yawRate = projectToWorldUp(wx, wy, wz)
        if (yawRate.isFinite()) {
            flightYawRad = flushDenormal(flightYawRad + yawRate * (dtMs * 0.001f))
        }
    }

    private fun projectToWorldUp(vx: Float, vy: Float, vz: Float): Float {
        if (hasQuaternion) {
            return vx * worldUpX + vy * worldUpY + vz * worldUpZ
        }
        val gMag = sqrt(gx * gx + gy * gy + gz * gz).coerceAtLeast(0.1f)
        // Android TYPE_GRAVITY points upward (opposite gravity), so dot product yields free-fall < 0 and landing > 0
        return (vx * gx + vy * gy + vz * gz) / gMag
    }

    private fun filterButterworth(x: Float): Float {
        if (!hasBiquadInit) {
            hasBiquadInit = true
            // Steady-state initialization avoids startup transient step
            biquadZ1 = flushDenormal(x * (1f - BIQUAD_B0))
            biquadZ2 = flushDenormal(x * (BIQUAD_B2 - BIQUAD_A2))
            return flushDenormal(x)
        }
        val y = flushDenormal(BIQUAD_B0 * x + biquadZ1)
        biquadZ1 = flushDenormal(BIQUAD_B1 * x - BIQUAD_A1 * y + biquadZ2)
        biquadZ2 = flushDenormal(BIQUAD_B2 * x - BIQUAD_A2 * y)
        return y
    }

    /**
     * Feeds a linear acceleration sample (m/s^2, gravity removed) at [timestampMs].
     * Returns a [PocketJumpEvent] immediately upon confirmed ballistic landing, or null.
     */
    fun processLinearAcceleration(
        ax: Float,
        ay: Float,
        az: Float,
        timestampMs: Long
    ): PocketJumpEvent? {
        if (!ax.isFinite() || !ay.isFinite() || !az.isFinite()) return null
        val rawVert = projectToWorldUp(ax, ay, az)
        if (!rawVert.isFinite()) return null

        val filtered = filterButterworth(rawVert)
        if (!filtered.isFinite()) return null

        val prevTs = prevAccelTsMs
        prevAccelTsMs = timestampMs
        if (prevTs >= 0L) {
            val dtMs = timestampMs - prevTs
            if (dtMs in 1L..100L) {
                val dtSec = dtMs * 0.001f
                verticalJerkMs3 = flushDenormal((filtered - prevFilteredVert) / dtSec)
                verticalVelocityMs = flushDenormal(verticalVelocityMs * 0.94f + filtered * dtSec)
            } else {
                verticalJerkMs3 = 0f
                verticalVelocityMs = 0f
            }
        }
        prevFilteredVert = filtered
        smoothedVert = filtered
        lastVerticalAccelMs2 = smoothedVert
        lastVerticalVelocityMs = verticalVelocityMs
        lastVerticalJerkMs3 = verticalJerkMs3

        if (lastJumpMs > 0L && timestampMs < lastJumpMs) {
            lastJumpMs = -10_000L
            inFreeFall = false
            freeFallStartMs = -1L
            pendingGctMs = 0L
        }

        if (!inFreeFall) {
            if (smoothedVert <= FREEFALL_ENTER_MS2 && (timestampMs - lastJumpMs) >= REFRACTORY_MS) {
                inFreeFall = true
                freeFallStartMs = timestampMs
                minFreeFallAccel = smoothedVert
                flightYawRad = 0f
                val rawGct = if (lastJumpMs > 0L) timestampMs - lastJumpMs else 0L
                pendingGctMs = if (rawGct in MIN_GCT_MS..MAX_GCT_MS) rawGct else 0L
            }
            return null
        }

        if (smoothedVert < minFreeFallAccel) {
            minFreeFallAccel = smoothedVert
        }

        val elapsedFlight = timestampMs - freeFallStartMs
        if (elapsedFlight > MAX_FLIGHT_MS) {
            inFreeFall = false
            flightYawRad = 0f
            return null
        }

        // Landing impulse confirmation with adaptive post-warmup threshold (Zero-GC)
        val effLandingThresh = if (totalJumps >= 3) adaptiveLandingThreshold else MIN_LANDING_IMPULSE_MS2
        if (smoothedVert >= effLandingThresh) {
            inFreeFall = false
            val yawDeg = abs(flightYawRad * RAD_TO_DEG)
            flightYawRad = 0f
            if (elapsedFlight >= MIN_FLIGHT_MS && abs(minFreeFallAccel) >= 4.0f) {
                lastJumpMs = timestampMs
                totalJumps++
                impactPeakEma += 0.25f * (smoothedVert - impactPeakEma)
                adaptiveLandingThreshold = (impactPeakEma * 0.62f).coerceIn(ADAPTIVE_LANDING_MIN_MS2, ADAPTIVE_LANDING_MAX_MS2)
                val isDu = elapsedFlight >= DOUBLE_UNDER_FLIGHT_MS
                if (isDu) doubleUnderCount++

                val tfSec = elapsedFlight * 0.001f
                val heightCm = (0.125f * GRAVITY_MS2 * tfSec * tfSec * 100f).coerceIn(1.0f, 80.0f)
                val gctMs = pendingGctMs
                val rsi = if (gctMs > 0L) (tfSec / (gctMs * 0.001f)).coerceIn(0f, 6.0f) else 0f
                val spinDeg = when {
                    yawDeg >= SPIN_360_MIN_DEG -> {
                        spin360Count++
                        360
                    }
                    yawDeg >= SPIN_180_MIN_DEG -> {
                        spin180Count++
                        180
                    }
                    else -> 0
                }
                lastJumpHeightCm = heightCm
                lastGctMs = gctMs
                lastRsi = rsi

                return PocketJumpEvent(
                    timestampMs = timestampMs,
                    flightTimeMs = elapsedFlight,
                    peakImpactG = smoothedVert / GRAVITY_MS2,
                    isDoubleUnder = isDu,
                    groundContactTimeMs = gctMs,
                    jumpHeightCm = heightCm,
                    reactiveStrengthIndex = rsi,
                    spinDegrees = spinDeg
                )
            }
        }
        return null
    }

    /**
     * Convenience Android SensorManager controller that feeds [PocketImuEngine] at ~100 Hz
     * using `TYPE_GAME_ROTATION_VECTOR` (with `TYPE_GRAVITY` fallback) and optional `TYPE_GYROSCOPE`.
     */
    class AndroidSensorHost(
        context: Context,
        private val engine: PocketImuEngine,
        private val onJump: (PocketJumpEvent) -> Unit
    ) : SensorEventListener {

        private val appContext = context.applicationContext
        private val sensorManager = appContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        private val linearAccelSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
        private val gameRotationSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        private val gravitySensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GRAVITY)
        private val gyroSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        private val fallbackAccelSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

        @Volatile
        private var isRunning = false

        @Volatile
        private var hasActiveGravitySensor = false

        @Volatile
        private var hasActiveRotationSensor = false

        private var sensorThread: HandlerThread? = null
        private var sensorHandler: Handler? = null

        @Synchronized
        fun start(): Boolean {
            if (isRunning || sensorManager == null) return false
            val mainSensor = linearAccelSensor ?: fallbackAccelSensor ?: return false
            engine.reset()
            val thread = HandlerThread("JumpvexImuThread").apply { start() }
            val handler = Handler(thread.looper)
            sensorThread = thread
            sensorHandler = handler
            isRunning = true
            // [SIG-09] 10_000 us (100 Hz) avoids Android 12+ HIGH_SAMPLING_RATE_SENSORS SecurityException
            val safeRateUs = 10_000
            val mainRegistered = try {
                hasActiveRotationSensor = gameRotationSensor?.let {
                    sensorManager.registerListener(this, it, safeRateUs, handler)
                } == true
                hasActiveGravitySensor = gravitySensor?.let {
                    sensorManager.registerListener(this, it, safeRateUs, handler)
                } == true
                gyroSensor?.let {
                    sensorManager.registerListener(this, it, safeRateUs, handler)
                }
                sensorManager.registerListener(this, mainSensor, safeRateUs, handler)
            } catch (_: Throwable) {
                false
            }
            if (!mainRegistered) {
                isRunning = false
                hasActiveGravitySensor = false
                hasActiveRotationSensor = false
                runCatching { sensorManager?.unregisterListener(this) }
                sensorHandler = null
                thread.quitSafely()
                if (Thread.currentThread() !== thread) {
                    runCatching { thread.join(200L) }
                }
                sensorThread = null
                return false
            }
            return true
        }

        fun stop() {
            val threadToJoin: HandlerThread?
            synchronized(this) {
                if (!isRunning && sensorThread == null) return
                isRunning = false
                hasActiveGravitySensor = false
                hasActiveRotationSensor = false
                runCatching { sensorManager?.unregisterListener(this) }
                sensorHandler = null
                threadToJoin = sensorThread
                sensorThread = null
            }
            if (threadToJoin != null) {
                runCatching { threadToJoin.quitSafely() }
                if (Thread.currentThread() !== threadToJoin) {
                    runCatching { threadToJoin.join(200L) }
                }
            }
        }

        override fun onSensorChanged(event: SensorEvent) {
            if (!isRunning) return
            val nowMs = event.timestamp / 1_000_000L
            when (event.sensor.type) {
                Sensor.TYPE_GAME_ROTATION_VECTOR -> {
                    val qw = if (event.values.size >= 4) event.values[3] else Float.NaN
                    engine.updateRotationQuaternion(event.values[0], event.values[1], event.values[2], qw)
                }
                Sensor.TYPE_GRAVITY -> engine.updateGravity(event.values[0], event.values[1], event.values[2])
                Sensor.TYPE_GYROSCOPE -> engine.updateGyroscope(event.values[0], event.values[1], event.values[2], nowMs)
                Sensor.TYPE_LINEAR_ACCELERATION -> {
                    engine.processLinearAcceleration(
                        event.values[0],
                        event.values[1],
                        event.values[2],
                        nowMs
                    )?.let(onJump)
                }
                Sensor.TYPE_ACCELEROMETER -> {
                    // Fallback when device lacks dedicated linear accel sensor
                    if (!hasActiveGravitySensor) {
                        engine.updateGravity(event.values[0], event.values[1], event.values[2])
                    }
                    val linX = event.values[0] - engine.gx
                    val linY = event.values[1] - engine.gy
                    val linZ = event.values[2] - engine.gz
                    engine.processLinearAcceleration(linX, linY, linZ, nowMs)?.let(onJump)
                }
            }
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }
}
