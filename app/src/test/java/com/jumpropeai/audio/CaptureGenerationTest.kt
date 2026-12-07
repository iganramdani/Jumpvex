package com.jumpropeai.audio

import org.junit.Assert.*
import org.junit.Test

class CaptureGenerationTest {
    @Test fun stoppedWorkerCannotResumeAfterRestart() {
        val owner = CaptureGeneration()
        val old = owner.start()
        owner.stop()
        val current = owner.start()
        assertFalse(owner.isCurrent(old))
        assertTrue(owner.isCurrent(current))
        owner.stop()
        assertFalse(owner.isCurrent(current))
    }

    @Test fun terminalReadsExitButZeroMayRetry() {
        for (error in intArrayOf(-1, -2, -3, -6)) {
            assertTrue(CaptureGeneration.isTerminalRead(error))
        }
        assertFalse(CaptureGeneration.isTerminalRead(0))
        assertFalse(CaptureGeneration.isTerminalRead(80))
    }
}
