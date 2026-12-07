package com.jumpropeai.ui.components

import org.junit.Assert.*
import org.junit.Test

class CameraBindingGuardTest {
    @Test fun olderCallbackCannotBindAfterReplacementOrDisposal() {
        val guard = CameraBindingGuard()
        val first = guard.next()
        val second = guard.next()
        assertFalse(guard.isCurrent(first))
        assertTrue(guard.isCurrent(second))
        guard.dispose()
        assertFalse(guard.isCurrent(second))
    }
}
