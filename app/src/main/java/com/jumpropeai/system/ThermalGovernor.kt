package com.jumpropeai.system

import android.content.Context
import android.os.Build
import android.os.PowerManager

enum class ThermalTier(
    val label: String,
    val recommendEcoFps: Boolean,
    val disableGlowEffects: Boolean,
    val secondaryRenderHz: Int,
    val aiInferenceGridMs: Float = 33.333f
) {
    COOL("Cool", false, false, secondaryRenderHz = 30),
    WARM("Warm (Auto-Eco)", true, false, secondaryRenderHz = 15),
    HOT("Hot (Thermal Guard)", true, true, secondaryRenderHz = 10);

    val secondaryRenderIntervalMs: Long
        get() = (1_000L / secondaryRenderHz.coerceAtLeast(1))

    /**
     * Zero-GC gate for secondary UI canvases (graphs, HUD trails, glow overlays).
     * Never skips AI temporal grid frames (locked at 33.333 ms).
     */
    fun shouldRenderSecondaryCanvas(nowMs: Long, lastRenderMs: Long): Boolean {
        if (lastRenderMs <= 0L || nowMs < lastRenderMs) return true
        return (nowMs - lastRenderMs) >= secondaryRenderIntervalMs
    }
}

/**
 * Jumpvex v6.0 — Pre-Throttling Thermal Governor.
 *
 * Listens to Android's thermal headroom / status (API 29+) so long 30-min outdoor HIIT sessions
 * proactively dial down visual shader glow & analysis FPS BEFORE the OS throttles CPU clocks.
 */
class ThermalGovernor(context: Context?) {

    private val powerManager = context?.getSystemService(Context.POWER_SERVICE) as? PowerManager

    @Volatile
    private var listener: PowerManager.OnThermalStatusChangedListener? = null

    @Volatile
    var currentTier: ThermalTier = ThermalTier.COOL
        private set

    @Synchronized
    fun start(onTierChanged: (ThermalTier) -> Unit) {
        stop()
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val pm = powerManager ?: return
        currentTier = mapAndroidThermalStatus(pm.currentThermalStatus)
        onTierChanged(currentTier)
        lateinit var registered: PowerManager.OnThermalStatusChangedListener
        registered = PowerManager.OnThermalStatusChangedListener { status ->
            if (listener !== registered) return@OnThermalStatusChangedListener
            val mapped = mapAndroidThermalStatus(status)
            if (mapped != currentTier) {
                currentTier = mapped
                onTierChanged(mapped)
            }
        }
        listener = registered
        val added = runCatching { pm.addThermalStatusListener(registered) }.isSuccess
        if (!added) {
            listener = null
        }
    }

    @Synchronized
    fun stop() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val pm = powerManager ?: return
        val active = listener
        listener = null
        active?.let { runCatching { pm.removeThermalStatusListener(it) } }
    }

    companion object {
        fun mapAndroidThermalStatus(status: Int): ThermalTier = when {
            status >= PowerManager.THERMAL_STATUS_SEVERE -> ThermalTier.HOT
            status >= PowerManager.THERMAL_STATUS_MODERATE -> ThermalTier.WARM
            else -> ThermalTier.COOL
        }
    }
}
