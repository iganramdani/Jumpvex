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

    @Test
    fun p1_12_validateUrlsRejectsSchemesEvilHostsUserInfoAndAcceptsGitHubReleases() {
        // Release page URL validation
        org.junit.Assert.assertEquals(
            "https://github.com/iganramdani/Jumpvex/releases/tag/v10.0.0",
            AppUpdateChecker.validateReleasePageUrl("  https://github.com/iganramdani/Jumpvex/releases/tag/v10.0.0  ")
        )
        org.junit.Assert.assertNull(AppUpdateChecker.validateReleasePageUrl("intent://evil/#Intent;end"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateReleasePageUrl("http://github.com/iganramdani/Jumpvex/releases/latest"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateReleasePageUrl("https://evil.example.com/iganramdani/Jumpvex/releases/latest"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateReleasePageUrl("https://user@github.com/iganramdani/Jumpvex/releases/latest"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateReleasePageUrl("https://github.com/other/repo/releases/latest"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateReleasePageUrl("https://objects.githubusercontent.com/some-asset.apk"))

        // APK download URL validation
        org.junit.Assert.assertEquals(
            "https://github.com/iganramdani/Jumpvex/releases/download/v10.0.0/Jumpvex-v10.0.0-release.apk",
            AppUpdateChecker.validateApkDownloadUrl(" https://github.com/iganramdani/Jumpvex/releases/download/v10.0.0/Jumpvex-v10.0.0-release.apk ")
        )
        org.junit.Assert.assertNotNull(
            AppUpdateChecker.validateApkDownloadUrl("https://objects.githubusercontent.com/github-production-release-asset/Jumpvex.apk")
        )
        org.junit.Assert.assertNotNull(
            AppUpdateChecker.validateApkDownloadUrl("https://release-assets.githubusercontent.com/github-production-release-asset/Jumpvex.apk")
        )
        org.junit.Assert.assertNull(AppUpdateChecker.validateApkDownloadUrl("intent://download"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateApkDownloadUrl("http://objects.githubusercontent.com/a.apk"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateApkDownloadUrl("https://evil.com/Jumpvex-release.apk"))
        org.junit.Assert.assertNull(AppUpdateChecker.validateApkDownloadUrl("https://attacker:pw@github.com/iganramdani/Jumpvex/releases/download/v10.0.0/a.apk"))
    }

    @Test
    fun p1_12_selectBestApkAssetExcludesDebugDevBenchAndRejectsLiteralNullBody() {
        val fallback = AppUpdateChecker.RELEASES_PAGE_URL
        val onlyExcluded = listOf(
            AppUpdateChecker.ApkAssetCandidate(
                name = "Jumpvex-v10.0.0-debug.apk",
                downloadUrl = "https://github.com/iganramdani/Jumpvex/releases/download/v10.0.0/Jumpvex-v10.0.0-debug.apk"
            ),
            AppUpdateChecker.ApkAssetCandidate(
                name = "Jumpvex-v10.0.0-devRelease.apk",
                downloadUrl = "https://github.com/iganramdani/Jumpvex/releases/download/v10.0.0/Jumpvex-v10.0.0-devRelease.apk"
            ),
            AppUpdateChecker.ApkAssetCandidate(
                name = "Jumpvex-v10.0.0-bench.apk",
                downloadUrl = "https://github.com/iganramdani/Jumpvex/releases/download/v10.0.0/Jumpvex-v10.0.0-bench.apk"
            )
        )
        val fallbackRes = AppUpdateChecker.selectBestApkAssetFromCandidates(onlyExcluded, fallback)
        org.junit.Assert.assertEquals(fallback, fallbackRes.downloadUrl)

        val withRelease = onlyExcluded + AppUpdateChecker.ApkAssetCandidate(
            name = "Jumpvex-v10.0.0-release.apk",
            downloadUrl = "  https://github.com/iganramdani/Jumpvex/releases/download/v10.0.0/Jumpvex-v10.0.0-release.apk  ",
            sizeBytes = 20L * 1024L * 1024L,
            digest = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        )
        val selected = AppUpdateChecker.selectBestApkAssetFromCandidates(withRelease, fallback)
        org.junit.Assert.assertEquals(
            "https://github.com/iganramdani/Jumpvex/releases/download/v10.0.0/Jumpvex-v10.0.0-release.apk",
            selected.downloadUrl
        )
        org.junit.Assert.assertEquals(
            "0123456789ab...89abcdef",
            AppUpdateChecker.formatTruncatedSha256(selected.sha256)
        )

        // Literal "null" or null body must render clean fallback text, never "null"
        assertFalse(AppUpdateChecker.cleanReleaseNotes("null").equals("null", ignoreCase = true))
        assertFalse(AppUpdateChecker.cleanReleaseNotes(null).equals("null", ignoreCase = true))

        // Bounded response read rejects payloads > 256 KB
        val oversized = ByteArray(AppUpdateChecker.MAX_RESPONSE_BYTES + 1) { 'a'.code.toByte() }
        var threw = false
        try {
            AppUpdateChecker.readBoundedUtf8(java.io.ByteArrayInputStream(oversized))
        } catch (_: java.io.IOException) {
            threw = true
        }
        assertTrue("Expected IOException for response exceeding 256 KB", threw)
    }
}
