package com.jumpropeai.debug

import android.content.ClipData
import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import com.jumpropeai.ai.signal.FeatureFrame
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream
import kotlin.math.abs

enum class CorrectionLabel(
    val code: Int,
    val fileTag: String,
    val displayName: String
) {
    MISSED_JUMP(1, "missed_jump", "Missed Jump"),
    FALSE_POSITIVE(2, "false_positive", "False Positive");

    companion object {
        fun fromCode(code: Int): CorrectionLabel? = entries.firstOrNull { it.code == code }
    }
}

data class DecodedJvxFix(
    val schemaVersion: Int,
    val label: CorrectionLabel,
    val centerTimestampMs: Long,
    val numChannels: Int,
    val features: List<FeatureFrame>
)

/**
 * [SIG-08] Privacy-preserving Active Learning exporter (`.jvxfix`).
 *
 * Slices telemetry strictly to `+-1.5s` (`+-1500 ms`) around a flagged timestamp and serializes
 * ONLY anonymous 20-channel normalized numeric features + timestamps (GZIP-compressed, `~3 KB`),
 * with zero video pixels, zero facial landmarks, zero file paths, and zero user identifiers.
 * Writing or sharing ALWAYS requires explicit `userConsentConfirmed == true`.
 */
object ActiveLearningFixExporter {

    const val SCHEMA_VERSION = 1
    const val WINDOW_HALF_MS = 1_500L
    const val HEADER_BYTES = 32
    const val RECORD_BYTES = 8 + FeatureFrame.NUM_CHANNELS * 4

    private const val MAGIC_0 = 'J'.code.toByte()
    private const val MAGIC_1 = 'V'.code.toByte()
    private const val MAGIC_2 = 'X'.code.toByte()
    private const val MAGIC_3 = 'F'.code.toByte()
    private const val MAX_DECOMPRESSED_BYTES = 256 * 1024

    fun encodeJvxFixBytes(
        features: List<FeatureFrame>,
        centerTimestampMs: Long,
        label: CorrectionLabel
    ): ByteArray? {
        val numChannels = FeatureFrame.NUM_CHANNELS
        val schemaPrefix = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX
        if (schemaPrefix.size < 4) return null

        val sliced = features.filter { frame ->
            frame.channels.size == numChannels &&
                abs(frame.timestampMs - centerTimestampMs) <= WINDOW_HALF_MS
        }
        if (sliced.isEmpty()) return null

        val rawSize = HEADER_BYTES + sliced.size * RECORD_BYTES
        val buf = ByteBuffer.allocate(rawSize).order(ByteOrder.LITTLE_ENDIAN)

        // Header (32 bytes)
        buf.put(MAGIC_0)
        buf.put(MAGIC_1)
        buf.put(MAGIC_2)
        buf.put(MAGIC_3)
        buf.putInt(SCHEMA_VERSION)
        buf.putInt(label.code)
        buf.putInt(numChannels)
        buf.putInt(sliced.size)
        buf.putLong(centerTimestampMs)
        buf.put(schemaPrefix, 0, 4)

        // Records (88 bytes each: timestampMs + 20 Floats)
        for (frame in sliced) {
            buf.putLong(frame.timestampMs)
            val ch = frame.channels
            for (c in 0 until numChannels) {
                buf.putFloat(ch[c])
            }
        }

        val baos = ByteArrayOutputStream(rawSize / 2)
        GZIPOutputStream(baos).use { gzip ->
            gzip.write(buf.array())
        }
        return baos.toByteArray()
    }

    fun decodeJvxFixBytes(compressedBytes: ByteArray): DecodedJvxFix? {
        if (compressedBytes.isEmpty()) return null
        return runCatching {
            val raw = GZIPInputStream(ByteArrayInputStream(compressedBytes)).use { gzip ->
                val out = ByteArrayOutputStream()
                val chunk = ByteArray(4096)
                var total = 0
                while (true) {
                    val read = gzip.read(chunk)
                    if (read <= 0) break
                    total += read
                    if (total > MAX_DECOMPRESSED_BYTES) return@runCatching null
                    out.write(chunk, 0, read)
                }
                out.toByteArray()
            }

            if (raw.size < HEADER_BYTES) return@runCatching null
            val buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)

            if (buf.get() != MAGIC_0 ||
                buf.get() != MAGIC_1 ||
                buf.get() != MAGIC_2 ||
                buf.get() != MAGIC_3
            ) {
                return@runCatching null
            }

            val version = buf.getInt()
            if (version != SCHEMA_VERSION) return@runCatching null

            val label = CorrectionLabel.fromCode(buf.getInt()) ?: return@runCatching null
            val numChannels = buf.getInt()
            if (numChannels != FeatureFrame.NUM_CHANNELS) return@runCatching null

            val frameCount = buf.getInt()
            if (frameCount <= 0) return@runCatching null

            val expectedSize = HEADER_BYTES.toLong() + frameCount.toLong() * RECORD_BYTES.toLong()
            if (expectedSize != raw.size.toLong()) return@runCatching null

            val centerTimestampMs = buf.getLong()
            val expectedPrefix = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX
            if (expectedPrefix.size < 4) return@runCatching null
            for (i in 0 until 4) {
                if (buf.get() != expectedPrefix[i]) return@runCatching null
            }

            val decodedFrames = ArrayList<FeatureFrame>(frameCount)
            for (i in 0 until frameCount) {
                val ts = buf.getLong()
                val ch = FloatArray(numChannels)
                for (c in 0 until numChannels) {
                    ch[c] = buf.getFloat()
                }
                decodedFrames.add(
                    FeatureFrame(
                        timestampMs = ts,
                        channels = ch,
                        torsoScalePx = 0f,
                        legScalePx = 0f,
                        meanDistalConf = 1f,
                        hasWorld3D = false,
                        isFrontFacing = false
                    )
                )
            }

            DecodedJvxFix(
                schemaVersion = version,
                label = label,
                centerTimestampMs = centerTimestampMs,
                numChannels = numChannels,
                features = decodedFrames
            )
        }.getOrNull()
    }

    fun writeJvxFixToDirectory(
        outputDir: File,
        features: List<FeatureFrame>,
        centerTimestampMs: Long,
        label: CorrectionLabel,
        userConsentConfirmed: Boolean
    ): File? {
        if (!userConsentConfirmed) return null
        val encoded = encodeJvxFixBytes(features, centerTimestampMs, label) ?: return null
        return runCatching {
            if (!outputDir.exists()) outputDir.mkdirs()
            val safeCenter = centerTimestampMs.coerceAtLeast(0L)
            val file = File(outputDir, "Jumpvex_Fix_${label.fileTag}_${safeCenter}.jvxfix")
            try {
                file.writeBytes(encoded)
                file
            } catch (t: Throwable) {
                runCatching { file.delete() }
                throw t
            }
        }.getOrNull()
    }

    fun exportAndShare(
        context: Context,
        features: List<FeatureFrame>,
        centerTimestampMs: Long,
        label: CorrectionLabel,
        userConsentConfirmed: Boolean
    ): File? {
        if (!userConsentConfirmed) return null
        val sharedDir = File(context.cacheDir, "shared_cards")
        val outFile = writeJvxFixToDirectory(
            outputDir = sharedDir,
            features = features,
            centerTimestampMs = centerTimestampMs,
            label = label,
            userConsentConfirmed = true
        ) ?: return null

        runCatching {
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                outFile
            )
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "application/octet-stream"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "Jumpvex Active Learning Fix (${label.displayName})")
                putExtra(
                    Intent.EXTRA_TEXT,
                    "Anonymous ${FeatureFrame.NUM_CHANNELS}-channel +-1.5s keypoint tensor (${outFile.length()} bytes, zero video/face). Label: ${label.displayName}."
                )
                clipData = ClipData.newRawUri(null, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            val chooser = Intent.createChooser(intent, "Share Anonymous Telemetry (.jvxfix)").apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(chooser)
        }
        return outFile
    }
}
