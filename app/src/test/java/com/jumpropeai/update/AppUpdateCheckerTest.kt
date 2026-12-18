package com.jumpropeai.update

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AppUpdateCheckerTest {

    @Test
    fun isNewerVersion_stableReleaseBeatsSameVersionPreRelease() {
        assertTrue(AppUpdateChecker.isNewerVersion("9.0.0", "9.0.0-bench"))
        assertTrue(AppUpdateChecker.isNewerVersion("v9.0.0", "9.0.0-rc1"))
        assertTrue(AppUpdateChecker.isNewerVersion("8.3.2", "8.3.2-debug"))
        assertFalse(AppUpdateChecker.isNewerVersion("9.0.0-rc1", "9.0.0"))
        assertFalse(AppUpdateChecker.isNewerVersion("9.0.0", "9.0.0"))
        assertFalse(AppUpdateChecker.isNewerVersion("9.0.0-rc2", "9.0.0-rc1"))
    }

    @Test
    fun isNewerVersion_standardSemVerOrdering() {
        assertTrue(AppUpdateChecker.isNewerVersion("9.0.0", "8.3.2"))
        assertTrue(AppUpdateChecker.isNewerVersion("8.10.0", "8.3.2"))
        assertTrue(AppUpdateChecker.isNewerVersion("8.3.3", "8.3.2"))
        assertFalse(AppUpdateChecker.isNewerVersion("8.3.1", "8.3.2"))
        assertFalse(AppUpdateChecker.isNewerVersion("8.3.2", "8.3.2"))
    }

    @Test
    fun isTrustedHttpsUrl_enforcesHttpsScheme() {
        assertTrue(AppUpdateChecker.isTrustedHttpsUrl("https://github.com/iganramdani/Jumpvex/releases/download/v9.0.0/app-release.apk"))
        assertFalse(AppUpdateChecker.isTrustedHttpsUrl("http://github.com/app-release.apk"))
        assertFalse(AppUpdateChecker.isTrustedHttpsUrl("javascript:alert(1)"))
        assertFalse(AppUpdateChecker.isTrustedHttpsUrl(""))
    }
}
