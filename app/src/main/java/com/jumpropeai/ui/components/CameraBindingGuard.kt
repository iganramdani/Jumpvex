package com.jumpropeai.ui.components

/** Main-thread CameraX callback ownership across asynchronous provider acquisition. */
internal class CameraBindingGuard {
    private var generation = 0
    private var disposed = false
    fun next(): Int = ++generation
    fun isCurrent(token: Int): Boolean = !disposed && token == generation
    fun dispose() { disposed = true; generation++ }
}
