package com.jumpropeai.update

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.util.Locale

data class AppReleaseInfo(
    val versionName: String,
    val apkDownloadUrl: String,
    val releasePageUrl: String,
    val releaseNotes: String,
    val apkSizeMb: Float = 0f,
    val sha256Digest: String? = null
)

sealed interface UpdateCheckResult {
    data class UpdateAvailable(val release: AppReleaseInfo) : UpdateCheckResult
    data class UpToDate(val currentVersion: String) : UpdateCheckResult
    data class Error(val message: String) : UpdateCheckResult
}

/**
 * Lightweight, zero-dependency GitHub Releases update checker for Jumpvex.
 * Enforces HTTPS + strict host/path allowlists, excludes debug/dev/bench APKs,
 * caps response size at 256 KB, disables automatic redirects, and extracts SHA-256 metadata.
 */
object AppUpdateChecker {

    private const val LATEST_RELEASE_API =
        "https://api.github.com/repos/iganramdani/Jumpvex/releases/latest"
    const val RELEASES_PAGE_URL =
        "https://github.com/iganramdani/Jumpvex/releases/latest"
    private const val REPO_RELEASES_PATH_PREFIX = "/iganramdani/Jumpvex/releases/"
    internal const val MAX_RESPONSE_BYTES = 256 * 1024

    private val ALLOWED_ASSET_CDN_HOSTS = setOf(
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com"
    )

    internal data class ApkAssetCandidate(
        val name: String,
        val downloadUrl: String,
        val sizeBytes: Long = 0L,
        val digest: String? = null
    )

    internal data class SelectedApkAsset(
        val downloadUrl: String,
        val sizeMb: Float,
        val sha256: String?
    )

    suspend fun checkForUpdate(currentVersion: String): UpdateCheckResult =
        withContext(Dispatchers.IO) {
            var connection: HttpURLConnection? = null
            try {
                val url = URL(LATEST_RELEASE_API)
                connection = (url.openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    instanceFollowRedirects = false
                    connectTimeout = 6_000
                    readTimeout = 6_000
                    setRequestProperty("Accept", "application/vnd.github+json")
                    setRequestProperty("User-Agent", "Jumpvex-Android/$currentVersion")
                }

                val code = connection.responseCode
                if (code !in 200..299) {
                    return@withContext UpdateCheckResult.Error("Server returned HTTP $code")
                }

                val responseBody = connection.inputStream.use { stream ->
                    readBoundedUtf8(stream, MAX_RESPONSE_BYTES)
                }
                val json = JSONObject(responseBody)

                val rawTag = json.optNonNullString("tag_name")
                val latestVersion = rawTag.removePrefix("v").removePrefix("V")
                val releasePageUrl = validateReleasePageUrl(json.optNonNullString("html_url"))
                    ?: RELEASES_PAGE_URL
                val rawNotes = json.optNonNullString("body")

                val selectedAsset = selectBestApkAsset(json.optJSONArray("assets"), releasePageUrl)

                if (latestVersion.isNotBlank() && isNewerVersion(latestVersion, currentVersion)) {
                    UpdateCheckResult.UpdateAvailable(
                        AppReleaseInfo(
                            versionName = latestVersion,
                            apkDownloadUrl = selectedAsset.downloadUrl,
                            releasePageUrl = releasePageUrl,
                            releaseNotes = cleanReleaseNotes(rawNotes),
                            apkSizeMb = selectedAsset.sizeMb,
                            sha256Digest = selectedAsset.sha256
                        )
                    )
                } else {
                    UpdateCheckResult.UpToDate(currentVersion)
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                UpdateCheckResult.Error(e.localizedMessage ?: "No internet connection")
            } finally {
                connection?.disconnect()
            }
        }

    internal fun readBoundedUtf8(input: InputStream, maxBytes: Int = MAX_RESPONSE_BYTES): String {
        val out = ByteArrayOutputStream()
        val buf = ByteArray(8192)
        var total = 0
        while (true) {
            val read = input.read(buf)
            if (read <= 0) break
            total += read
            if (total > maxBytes) {
                throw IOException("Update response exceeded $maxBytes bytes")
            }
            out.write(buf, 0, read)
        }
        return String(out.toByteArray(), Charsets.UTF_8)
    }

    internal fun selectBestApkAsset(assets: JSONArray?, fallbackUrl: String): SelectedApkAsset {
        val safeFallback = validateReleasePageUrl(fallbackUrl)
            ?: validateApkDownloadUrl(fallbackUrl)
            ?: RELEASES_PAGE_URL
        if (assets == null || assets.length() == 0) {
            return SelectedApkAsset(safeFallback, 0f, null)
        }
        val candidates = ArrayList<ApkAssetCandidate>(assets.length())
        for (i in 0 until assets.length()) {
            val asset = assets.optJSONObject(i) ?: continue
            candidates.add(
                ApkAssetCandidate(
                    name = asset.optNonNullString("name"),
                    downloadUrl = asset.optNonNullString("browser_download_url"),
                    sizeBytes = asset.optLong("size", 0L),
                    digest = asset.optNonNullString("digest").ifBlank { null }
                )
            )
        }
        return selectBestApkAssetFromCandidates(candidates, safeFallback)
    }

    internal fun selectBestApkAssetFromCandidates(
        candidates: List<ApkAssetCandidate>,
        fallbackUrl: String
    ): SelectedApkAsset {
        val safeFallback = validateReleasePageUrl(fallbackUrl)
            ?: validateApkDownloadUrl(fallbackUrl)
            ?: RELEASES_PAGE_URL
        if (candidates.isEmpty()) {
            return SelectedApkAsset(safeFallback, 0f, null)
        }
        var releaseMatch: Pair<ApkAssetCandidate, String>? = null
        var nonExcludedMatch: Pair<ApkAssetCandidate, String>? = null

        for (candidate in candidates) {
            val name = candidate.name.trim()
            if (!name.endsWith(".apk", ignoreCase = true)) continue
            if (isExcludedApkVariantName(name)) continue
            val validatedUrl = validateApkDownloadUrl(candidate.downloadUrl) ?: continue

            val isRelease = name.contains("release", ignoreCase = true)
            if (isRelease && releaseMatch == null) {
                releaseMatch = candidate to validatedUrl
            }
            if (nonExcludedMatch == null) {
                nonExcludedMatch = candidate to validatedUrl
            }
        }

        val chosenPair = releaseMatch ?: nonExcludedMatch
            ?: return SelectedApkAsset(safeFallback, 0f, null)
        val (chosen, validatedUrl) = chosenPair
        val sizeMb = if (chosen.sizeBytes > 0L) (chosen.sizeBytes / (1024f * 1024f)) else 0f
        val rawDigest = chosen.digest?.trim()?.removePrefix("sha256:")?.takeIf { it.length >= 16 }
        return SelectedApkAsset(
            downloadUrl = validatedUrl,
            sizeMb = sizeMb,
            sha256 = rawDigest
        )
    }

    private fun isExcludedApkVariantName(name: String): Boolean =
        name.contains("debug", ignoreCase = true) ||
            name.contains("dev", ignoreCase = true) ||
            name.contains("bench", ignoreCase = true)

    fun validateReleasePageUrl(rawUrl: String?): String? {
        val trimmed = rawUrl?.trim() ?: return null
        if (trimmed.isEmpty()) return null
        val uri = runCatching { URI(trimmed) }.getOrNull() ?: return null
        if (!"https".equals(uri.scheme, ignoreCase = true)) return null
        if (uri.userInfo != null || uri.rawUserInfo != null) return null
        if (uri.rawAuthority?.contains('@') == true) return null
        val host = uri.host?.lowercase(Locale.US) ?: return null
        if (host != "github.com") return null
        val path = uri.normalize().path ?: return null
        if (!path.startsWith(REPO_RELEASES_PATH_PREFIX)) return null
        return trimmed
    }

    fun validateApkDownloadUrl(rawUrl: String?): String? {
        val trimmed = rawUrl?.trim() ?: return null
        if (trimmed.isEmpty()) return null
        val uri = runCatching { URI(trimmed) }.getOrNull() ?: return null
        if (!"https".equals(uri.scheme, ignoreCase = true)) return null
        if (uri.userInfo != null || uri.rawUserInfo != null) return null
        if (uri.rawAuthority?.contains('@') == true) return null
        val host = uri.host?.lowercase(Locale.US) ?: return null
        val normalizedPath = uri.normalize().path ?: return null
        if (normalizedPath.isEmpty()) return null
        return when {
            host == "github.com" && normalizedPath.startsWith(REPO_RELEASES_PATH_PREFIX) -> trimmed
            host in ALLOWED_ASSET_CDN_HOSTS && normalizedPath.startsWith("/") && normalizedPath.length > 1 -> trimmed
            else -> null
        }
    }

    fun formatTruncatedSha256(digest: String?): String? {
        val clean = digest?.trim()?.removePrefix("sha256:")?.trim() ?: return null
        if (clean.length < 16) return null
        return if (clean.length <= 20) clean else "${clean.take(12)}...${clean.takeLast(8)}"
    }

    internal fun isTrustedHttpsUrl(url: String): Boolean =
        validateApkDownloadUrl(url) != null

    internal fun isNewerVersion(candidate: String, current: String): Boolean {
        val candParts = parseSemVer(candidate)
        val currParts = parseSemVer(current)
        val maxLen = maxOf(candParts.size, currParts.size)
        for (i in 0 until maxLen) {
            val c = candParts.getOrElse(i) { 0 }
            val cur = currParts.getOrElse(i) { 0 }
            if (c != cur) return c > cur
        }
        val candPreRelease = candidate.trim().contains("-")
        val currPreRelease = current.trim().contains("-")
        return currPreRelease && !candPreRelease
    }

    private fun parseSemVer(version: String): List<Int> {
        return version
            .trim()
            .removePrefix("v")
            .removePrefix("V")
            .substringBefore("-")
            .split(".")
            .map { it.filter(Char::isDigit).toIntOrNull() ?: 0 }
    }

    internal fun cleanReleaseNotes(raw: String?): String {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty() || trimmed.equals("null", ignoreCase = true)) {
            return "New features, improvements, and bug fixes."
        }
        val lines = trimmed.lines()
            .map { it.trim() }
            .filter { it.isNotBlank() && !it.startsWith("![") && !it.startsWith("---") }
            .take(6)
        return lines.joinToString("\n").take(360)
            .ifBlank { "New features, improvements, and bug fixes." }
    }

    private fun JSONObject.optNonNullString(key: String): String {
        if (!has(key) || isNull(key)) return ""
        return optString(key, "").trim()
    }
}
