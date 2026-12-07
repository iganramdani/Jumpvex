package com.jumpropeai.audio

import java.util.concurrent.atomic.AtomicLong

/** Generation ownership is checked after blocking reads and before touching DSP state.
 * The engine additionally serializes worker lifetimes with its worker lock.
 */
internal class CaptureGeneration {
    private val generation = AtomicLong(0L)
    fun start(): Long = generation.incrementAndGet()
    fun stop() { generation.incrementAndGet() }
    fun isCurrent(token: Long): Boolean = generation.get() == token

    companion object {
        fun isTerminalRead(result: Int): Boolean = result < 0
    }
}
