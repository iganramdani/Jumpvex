package com.jumpropeai.metrics

import kotlin.math.max
import kotlin.math.roundToInt

enum class RopeType(val label: String, val metMultiplier: Double) {
    SPEED_CABLE("Speed Cable", 1.00),
    PVC_FREESTYLE("PVC Freestyle", 1.04),
    BEADED("Beaded Rope", 1.08),
    WEIGHTED_HALF_LB("Weighted 0.5 lb", 1.18),
    WEIGHTED_ONE_LB("Weighted 1.0 lb", 1.32),
    CORDLESS("Cordless", 0.92)
}

/**
 * Thread-safe live jump rope metrics tracker: duration, rolling RPM, peak RPM,
 * unbroken jump streak, best streak, and athlete-weight + rope-weighted MET calorie estimation.
 */
class MetricsTracker(
    userWeightKg: Double = 65.0,
    rpmWindowMs: Long = 10_000L,
    streakTimeoutMs: Long = 2_200L
) {
    private val rpmWindowMs: Long = rpmWindowMs.coerceAtLeast(1_000L)
    private val streakTimeoutMs: Long = streakTimeoutMs.coerceAtLeast(100L)
    private val jumpTimestamps = ArrayDeque<Long>()

    private fun sanitizeWeightKg(raw: Double): Double =
        if (raw.isFinite()) raw.coerceIn(30.0, 200.0) else 65.0

    @Volatile
    private var weightKg: Double = sanitizeWeightKg(userWeightKg)
    @Volatile
    private var ropeType: RopeType = RopeType.SPEED_CABLE

    @get:Synchronized
    var jumpCount: Int = 0
        private set

    @get:Synchronized
    var currentStreak: Int = 0
        private set

    @get:Synchronized
    var bestStreak: Int = 0
        private set

    @get:Synchronized
    var peakRpm: Int = 0
        private set

    @get:Synchronized
    var estimatedCalories: Double = 0.0
        private set

    private var lastJumpMs: Long? = null
    private var accumulatedElapsedMs: Long = 0L
    private var activeSegmentStartMs: Long? = null

    @Synchronized
    fun updateAthleteProfile(newWeightKg: Double, newRopeType: RopeType) {
        weightKg = sanitizeWeightKg(newWeightKg)
        ropeType = newRopeType
    }

    @Synchronized
    fun start(nowMs: Long) {
        if (activeSegmentStartMs == null) {
            activeSegmentStartMs = nowMs
        }
    }

    @Synchronized
    fun pause(nowMs: Long) {
        activeSegmentStartMs?.let { start ->
            accumulatedElapsedMs += max(0L, nowMs - start)
            activeSegmentStartMs = null
        }
    }

    @Synchronized
    fun reset() {
        jumpTimestamps.clear()
        jumpCount = 0
        currentStreak = 0
        bestStreak = 0
        peakRpm = 0
        estimatedCalories = 0.0
        lastJumpMs = null
        accumulatedElapsedMs = 0L
        activeSegmentStartMs = null
    }

    @Synchronized
    fun recordJump(timestampMs: Long) {
        val prevJumpMs = lastJumpMs
        // Enforce monotonic timestamps so pruneOldJumps() and rolling RPM windows never corrupt.
        val ts = if (prevJumpMs != null && timestampMs <= prevJumpMs) prevJumpMs + 1L else timestampMs
        jumpCount++

        if (prevJumpMs != null && (ts - prevJumpMs) <= streakTimeoutMs) {
            currentStreak++
        } else {
            currentStreak = 1
        }
        if (currentStreak > bestStreak) {
            bestStreak = currentStreak
        }

        jumpTimestamps.addLast(ts)
        pruneOldJumps(ts)
        val rpm = computeCurrentRpm(ts)
        val windowSpanMs = if (jumpTimestamps.size >= 2) ts - jumpTimestamps.first() else 0L
        if (jumpCount >= 4 && windowSpanMs >= 2_500L && rpm > peakRpm) {
            peakRpm = rpm
        }

        // 2024 Adult Compendium of Physical Activities (jump rope MET by cadence)
        val baseMet = when {
            rpm >= 160 -> 13.2
            rpm >= 120 -> 12.3
            rpm >= 100 -> 11.8
            else -> 8.3
        }
        val effectiveMet = baseMet * ropeType.metMultiplier
        val deltaSec = if (prevJumpMs != null) {
            ((ts - prevJumpMs) / 1000.0).coerceIn(0.18, 1.5)
        } else {
            0.55
        }
        val kcalPerSec = (effectiveMet * 3.5 * weightKg / 200.0) / 60.0
        estimatedCalories += kcalPerSec * deltaSec

        lastJumpMs = ts
    }

    @Synchronized
    fun getElapsedMs(nowMs: Long): Long {
        val activeDelta = activeSegmentStartMs?.let { max(0L, nowMs - it) } ?: 0L
        return accumulatedElapsedMs + activeDelta
    }

    @Synchronized
    fun getCurrentRpm(nowMs: Long): Int {
        pruneOldJumps(nowMs)
        val last = lastJumpMs ?: return 0
        if ((nowMs - last) > 3_000L) {
            return 0
        }
        return computeCurrentRpm(nowMs)
    }

    @Synchronized
    fun getActiveStreak(nowMs: Long): Int {
        val last = lastJumpMs ?: return 0
        if ((nowMs - last) > streakTimeoutMs) {
            return 0
        }
        return currentStreak
    }

    /**
     * Atomically captures all live workout metrics under a single lock so UI / persistence
     * consumers never observe torn values across concurrent jump/pause/reset updates.
     */
    @Synchronized
    fun snapshot(nowMs: Long): MetricsSnapshot {
        val activeDelta = activeSegmentStartMs?.let { max(0L, nowMs - it) } ?: 0L
        val elapsedMs = accumulatedElapsedMs + activeDelta
        pruneOldJumps(nowMs)
        val last = lastJumpMs
        val rpm = if (last == null || (nowMs - last) > 3_000L) 0 else computeCurrentRpm(nowMs)
        val activeStreak = if (last == null || (nowMs - last) > streakTimeoutMs) 0 else currentStreak
        return MetricsSnapshot(
            jumpCount = jumpCount,
            elapsedMs = elapsedMs,
            currentRpm = rpm,
            peakRpm = peakRpm,
            estimatedCalories = estimatedCalories,
            currentStreak = activeStreak,
            bestStreak = bestStreak
        )
    }

    private fun pruneOldJumps(nowMs: Long) {
        val cutoff = nowMs - rpmWindowMs
        while (jumpTimestamps.isNotEmpty() && jumpTimestamps.first() < cutoff) {
            jumpTimestamps.removeFirst()
        }
    }

    private fun computeCurrentRpm(nowMs: Long): Int {
        val count = jumpTimestamps.size
        if (count < 2) return 0
        val spanMs = max(nowMs - jumpTimestamps.first(), 1_000L)
        val effectiveWindowMs = spanMs.coerceAtMost(rpmWindowMs)
        return ((count - 1) * 60_000.0 / effectiveWindowMs).roundToInt()
    }
}

data class MetricsSnapshot(
    val jumpCount: Int,
    val elapsedMs: Long,
    val currentRpm: Int,
    val peakRpm: Int,
    val estimatedCalories: Double,
    val currentStreak: Int,
    val bestStreak: Int
)
