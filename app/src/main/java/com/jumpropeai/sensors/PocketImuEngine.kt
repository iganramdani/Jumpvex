package com.jumpropeai.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import kotlin.math.abs
import kotlin.math.sqrt

data class PocketJumpEvent(
    val timestampMs: Long,
    val flightTimeMs: Long,
    val peakImpactG: Float,
    val isDoubleUnder: Boolean
)

/**
 * Jumpvex v4.2 - 100% Phone-Only Pocket / Waistband 100 Hz IMU Jump Counter (Zero-GC).
 *
 * Projects 3-axis linear acceleration onto the live gravity unit vector:
 *   a_vert(t) = a_lin(t) . (g(t) / ||g(t)||)
 * so phone orientation inside a pocket or running belt never degrades accuracy.
 * Detects ballistic free-fall followed by landing impulse while rejecting walking gait.
 */
class PocketImuEngine {

    private companion object {
        const val MIN_FLIGHT_MS = 115L
        const val MAX_FLIGHT_MS = 680L
        const val DOUBLE_UNDER_FLIGHT_MS = 260L
        const val MIN_LANDING_IMPULSE_MS2 = 8.5f
        const val ADAPTIVE_LANDING_MIN_MS2 = 6.5f
        const val ADAPTIVE_LANDING_MAX_MS2 = 11.5f
        const val FREEFALL_ENTER_MS2 = -3.2f
        const val REFRACTORY_MS = 190L
        const val GRAVITY_EMA_ALPHA = 0.08f
        const val VERT_EMA_ALPHA = 0.35f
        const val DENORMAL_EPS = 1e-12f
    }

    private var gx = 0f
    private var gy = 9.81f
    private var gz = 0f
    private var hasGravity = false

    private var smoothedVert = 0f
    private var inFreeFall = false
    private var freeFallStartMs = -1L
    private var minFreeFallAccel = 0f
    private var lastJumpMs = -10_000L
    private var adaptiveLandingThreshold = MIN_LANDING_IMPULSE_MS2
    private var impactPeakEma = MIN_LANDING_IMPULSE_MS2

    @Volatile
    var totalJumps: Int = 0
        private set

    @Volatile
    var doubleUnderCount: Int = 0
        private set

    @Volatile
    var lastVerticalAccelMs2: Float = 0f
        private set

    private fun flushDenormal(v: Float): Float = if (abs(v) < DENORMAL_EPS) 0f else v

    fun reset() {
        gx = 0f
        gy = 9.81f
        gz = 0f
        hasGravity = false
        smoothedVert = 0f
        inFreeFall = false
        freeFallStartMs = -1L
        minFreeFallAccel = 0f
        lastJumpMs = -10_000L
        adaptiveLandingThreshold = MIN_LANDING_IMPULSE_MS2
        impactPeakEma = MIN_LANDING_IMPULSE_MS2
        totalJumps = 0
        doubleUnderCount = 0
        lastVerticalAccelMs2 = 0f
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
        val gMag = sqrt(gx * gx + gy * gy + gz * gz).coerceAtLeast(0.1f)
        // Android TYPE_GRAVITY points upward (opposite gravity), so dot product yields free-fall < 0 and landing > 0
        val rawVert = (ax * gx + ay * gy + az * gz) / gMag
        if (!rawVert.isFinite()) return null
        smoothedVert += VERT_EMA_ALPHA * (rawVert - smoothedVert)
        smoothedVert = flushDenormal(smoothedVert)
        lastVerticalAccelMs2 = smoothedVert

        if (!inFreeFall) {
            if (smoothedVert <= FREEFALL_ENTER_MS2 && (timestampMs - lastJumpMs) >= REFRACTORY_MS) {
                inFreeFall = true
                freeFallStartMs = timestampMs
                minFreeFallAccel = smoothedVert
            }
            return null
        }

        if (smoothedVert < minFreeFallAccel) {
            minFreeFallAccel = smoothedVert
        }

        val elapsedFlight = timestampMs - freeFallStartMs
        if (elapsedFlight > MAX_FLIGHT_MS) {
            inFreeFall = false
            return null
        }

        // Landing impulse confirmation with adaptive post-warmup threshold (Zero-GC)
        val effLandingThresh = if (totalJumps >= 3) adaptiveLandingThreshold else MIN_LANDING_IMPULSE_MS2
        if (smoothedVert >= effLandingThresh) {
            inFreeFall = false
            if (elapsedFlight >= MIN_FLIGHT_MS && abs(minFreeFallAccel) >= 4.0f) {
                lastJumpMs = timestampMs
                totalJumps++
                impactPeakEma += 0.25f * (smoothedVert - impactPeakEma)
                adaptiveLandingThreshold = (impactPeakEma * 0.62f).coerceIn(ADAPTIVE_LANDING_MIN_MS2, ADAPTIVE_LANDING_MAX_MS2)
                val isDu = elapsedFlight >= DOUBLE_UNDER_FLIGHT_MS
                if (isDu) doubleUnderCount++
                return PocketJumpEvent(
                    timestampMs = timestampMs,
                    flightTimeMs = elapsedFlight,
                    peakImpactG = smoothedVert / 9.81f,
                    isDoubleUnder = isDu
                )
            }
        }
        return null
    }

    /**
     * Convenience Android SensorManager controller that feeds [PocketImuEngine] at ~100 Hz.
     */
    class AndroidSensorHost(
        context: Context,
        private val engine: PocketImuEngine,
        private val onJump: (PocketJumpEvent) -> Unit
    ) : SensorEventListener {

        private val appContext = context.applicationContext
        private val sensorManager = appContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        private val linearAccelSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
        private val gravitySensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GRAVITY)
        private val fallbackAccelSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

        @Volatile
        private var isRunning = false

        @Volatile
        private var hasActiveGravitySensor = false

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
                hasActiveGravitySensor = gravitySensor?.let {
                    sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, handler)
                } == true
                sensorManager.registerListener(this, mainSensor, safeRateUs, handler)
            } catch (_: SecurityException) {
                false
            }
            if (!mainRegistered) {
                isRunning = false
                hasActiveGravitySensor = false
                runCatching { sensorManager?.unregisterListener(this) }
                sensorHandler = null
                thread.quitSafely()
                sensorThread = null
                return false
            }
            return true
        }

        @Synchronized
        fun stop() {
            if (!isRunning) return
            isRunning = false
            hasActiveGravitySensor = false
            runCatching { sensorManager?.unregisterListener(this) }
            sensorHandler = null
            sensorThread?.quitSafely()
            sensorThread = null
        }

        override fun onSensorChanged(event: SensorEvent) {
            if (!isRunning) return
            val nowMs = event.timestamp / 1_000_000L
            when (event.sensor.type) {
                Sensor.TYPE_GRAVITY -> engine.updateGravity(event.values[0], event.values[1], event.values[2])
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
