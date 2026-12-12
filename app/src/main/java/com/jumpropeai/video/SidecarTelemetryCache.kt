package com.jumpropeai.video

import android.content.Context
import android.net.Uri
import com.jumpropeai.ai.signal.FeatureFrame
import java.io.File
import java.io.FileInputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * [SIG-11] Content-addressed fingerprint for validating `.jvxsidecar` freshness against
 * the source video without hashing the entire file.
 */
data class VideoContentFingerprint(
    val fileSizeBytes: Long = 0L,
    val durationMs: Long = 0L,
    val sampleHash64: Long = 0L
) {
    val isPopulated: Boolean
        get() = fileSizeBytes > 0L || durationMs > 0L || sampleHash64 != 0L
}

data class SidecarReadResult(
    val schemaVersion: Int,
    val numChannels: Int,
    val meanDtMs: Float,
    val flags: Int,
    val features: List<FeatureFrame>,
    val fingerprint: VideoContentFingerprint = VideoContentFingerprint()
)

/**
 * [SIG-07]/[SIG-11] Flat binary sidecar cache (`.jvxsidecar`) for extracted 24-channel pose/audio telemetry.
 *
 * Binary layout (Little Endian):
 * - Header (56 bytes):
 *   - 0..3   : Magic "JVXS"
 *   - 4..7   : schemaVersion (Int = 3)
 *   - 8..11  : numChannels (Int = FeatureFrame.NUM_CHANNELS = 24)
 *   - 12..15 : frameCount (Int)
 *   - 16..23 : FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX (8 bytes)
 *   - 24..27 : meanDtMs (Float)
 *   - 28..31 : flags (Int; bit 0 = hasWorld3D, bit 1 = isFrontFacing)
 *   - 32..39 : sourceFileSizeBytes (Long)
 *   - 40..47 : sourceDurationMs (Long)
 *   - 48..55 : sourceSampleHash64 (Long; 64-bit FNV-1a over size + duration + first/last 4 KB)
 * - Records (`frameCount * RECORD_BYTES` bytes):
 *   - 0..7   : timestampMs (Long)
 *   - 8..11  : dtMs (Float)
 *   - 12..15 : torsoScalePx (Float)
 *   - 16..19 : legScalePx (Float)
 *   - 20..23 : meanDistalConf (Float)
 *   - 24..end: channels[0..NUM_CHANNELS-1] (`NUM_CHANNELS` Floats)
 */
object SidecarTelemetryCache {

    const val SCHEMA_VERSION = 3
    const val HEADER_BYTES = 56
    const val RECORD_HEADER_BYTES = 24
    const val RECORD_BYTES = RECORD_HEADER_BYTES + FeatureFrame.NUM_CHANNELS * 4
    const val FLAG_HAS_WORLD_3D = 1 shl 0
    const val FLAG_IS_FRONT_FACING = 1 shl 1

    private const val MAGIC_0 = 'J'.code.toByte()
    private const val MAGIC_1 = 'V'.code.toByte()
    private const val MAGIC_2 = 'X'.code.toByte()
    private const val MAGIC_3 = 'S'.code.toByte()
    private const val DEFAULT_DT_MS = 33.333332f
    private const val SAMPLE_WINDOW_BYTES = 4096
    private const val FNV64_OFFSET_BASIS = -3750763034362895579L // 0xcbf29ce484222325
    private const val FNV64_PRIME = 1099511628211L             // 0x100000001b3

    fun sidecarFileForVideo(directory: File, videoFileName: String): File {
        val cleanName = File(videoFileName).name
        val baseName = cleanName.substringBeforeLast('.').ifBlank { cleanName }
        return File(directory, "$baseName.jvxsidecar")
    }

    /**
     * Computes a fast O(1)-I/O content-addressed fingerprint from a video [Uri]
     * (file size + duration + first/last 4 KB sample hash).
     */
    fun computeFingerprint(
        context: Context,
        uri: Uri,
        durationMs: Long = 0L
    ): VideoContentFingerprint {
        val safeDur = durationMs.coerceAtLeast(0L)
        return runCatching {
            val afd = context.contentResolver.openAssetFileDescriptor(uri, "r")
            if (afd != null) {
                afd.use { desc ->
                    val fileSize = desc.length.coerceAtLeast(0L)
                    FileInputStream(desc.fileDescriptor).use { fis ->
                        val ch = fis.channel
                        val effectiveSize = if (fileSize > 0L) fileSize else runCatching { ch.size() }.getOrDefault(0L)
                        val hash = hashChannelHeadTail(ch, effectiveSize, safeDur)
                        VideoContentFingerprint(
                            fileSizeBytes = effectiveSize,
                            durationMs = safeDur,
                            sampleHash64 = hash
                        )
                    }
                }
            } else {
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    val head = ByteArray(SAMPLE_WINDOW_BYTES)
                    val readHead = stream.read(head).coerceAtLeast(0)
                    var hash = foldLongFnv64(FNV64_OFFSET_BASIS, safeDur)
                    hash = foldBytesFnv64(hash, head, readHead)
                    VideoContentFingerprint(
                        fileSizeBytes = 0L,
                        durationMs = safeDur,
                        sampleHash64 = hash
                    )
                } ?: VideoContentFingerprint(durationMs = safeDur)
            }
        }.getOrDefault(VideoContentFingerprint(durationMs = safeDur))
    }

    /**
     * Computes a fast O(1)-I/O content-addressed fingerprint from a local [File].
     */
    fun computeFingerprint(file: File, durationMs: Long = 0L): VideoContentFingerprint {
        val safeDur = durationMs.coerceAtLeast(0L)
        if (!file.exists() || !file.isFile) {
            return VideoContentFingerprint(durationMs = safeDur)
        }
        return runCatching {
            val fileSize = file.length().coerceAtLeast(0L)
            RandomAccessFile(file, "r").use { raf ->
                val hash = hashChannelHeadTail(raf.channel, fileSize, safeDur)
                VideoContentFingerprint(
                    fileSizeBytes = fileSize,
                    durationMs = safeDur,
                    sampleHash64 = hash
                )
            }
        }.getOrDefault(VideoContentFingerprint(fileSizeBytes = file.length().coerceAtLeast(0L), durationMs = safeDur))
    }

    private fun hashChannelHeadTail(channel: FileChannel, fileSize: Long, durationMs: Long): Long {
        var hash = foldLongFnv64(FNV64_OFFSET_BASIS, fileSize)
        hash = foldLongFnv64(hash, durationMs)
        val buf = ByteBuffer.allocate(SAMPLE_WINDOW_BYTES)

        val headRead = runCatching {
            channel.position(0L)
            buf.clear()
            channel.read(buf).coerceAtLeast(0)
        }.getOrDefault(0)
        if (headRead > 0) {
            hash = foldBytesFnv64(hash, buf.array(), headRead)
        }

        if (fileSize > SAMPLE_WINDOW_BYTES.toLong()) {
            val tailPos = (fileSize - SAMPLE_WINDOW_BYTES.toLong()).coerceAtLeast(0L)
            val tailRead = runCatching {
                channel.position(tailPos)
                buf.clear()
                channel.read(buf).coerceAtLeast(0)
            }.getOrDefault(0)
            if (tailRead > 0) {
                hash = foldBytesFnv64(hash, buf.array(), tailRead)
            }
        }
        return hash
    }

    private fun foldLongFnv64(seed: Long, value: Long): Long {
        var h = seed
        var v = value
        for (i in 0 until 8) {
            h = (h xor (v and 0xFFL)) * FNV64_PRIME
            v = v ushr 8
        }
        return h
    }

    private fun foldBytesFnv64(seed: Long, data: ByteArray, length: Int): Long {
        var h = seed
        val safeLen = length.coerceIn(0, data.size)
        for (i in 0 until safeLen) {
            h = (h xor (data[i].toLong() and 0xFFL)) * FNV64_PRIME
        }
        return h
    }

    fun writeSidecar(
        targetFile: File,
        features: List<FeatureFrame>,
        fingerprint: VideoContentFingerprint = VideoContentFingerprint()
    ): Boolean {
        if (features.isEmpty()) return false
        val numChannels = FeatureFrame.NUM_CHANNELS
        for (i in features.indices) {
            if (features[i].channels.size != numChannels) return false
        }

        val schemaPrefix = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX
        if (schemaPrefix.size != 8) return false

        return runCatching {
            targetFile.parentFile?.mkdirs()

            var dtSum = 0.0
            var dtCount = 0
            for (i in 1 until features.size) {
                val delta = features[i].timestampMs - features[i - 1].timestampMs
                if (delta > 0L) {
                    dtSum += delta.toDouble()
                    dtCount++
                }
            }
            val meanDtMs = if (dtCount > 0) (dtSum / dtCount).toFloat() else DEFAULT_DT_MS

            var flags = 0
            val first = features[0]
            if (first.hasWorld3D) flags = flags or FLAG_HAS_WORLD_3D
            if (first.isFrontFacing) flags = flags or FLAG_IS_FRONT_FACING

            val totalBytes = HEADER_BYTES + features.size * RECORD_BYTES
            val buf = ByteBuffer.allocate(totalBytes).order(ByteOrder.LITTLE_ENDIAN)

            buf.put(MAGIC_0)
            buf.put(MAGIC_1)
            buf.put(MAGIC_2)
            buf.put(MAGIC_3)
            buf.putInt(SCHEMA_VERSION)
            buf.putInt(numChannels)
            buf.putInt(features.size)
            buf.put(schemaPrefix, 0, 8)
            buf.putFloat(meanDtMs)
            buf.putInt(flags)
            buf.putLong(fingerprint.fileSizeBytes)
            buf.putLong(fingerprint.durationMs)
            buf.putLong(fingerprint.sampleHash64)

            for (i in features.indices) {
                val f = features[i]
                val dtMs = if (i > 0) {
                    (f.timestampMs - features[i - 1].timestampMs).coerceAtLeast(0L).toFloat()
                } else {
                    meanDtMs
                }
                buf.putLong(f.timestampMs)
                buf.putFloat(dtMs)
                buf.putFloat(f.torsoScalePx)
                buf.putFloat(f.legScalePx)
                buf.putFloat(f.meanDistalConf)
                val ch = f.channels
                for (c in 0 until numChannels) {
                    buf.putFloat(ch[c])
                }
            }

            val parent = targetFile.parentFile ?: File(".")
            val tempFile = File(parent, "${targetFile.name}.tmp")
            RandomAccessFile(tempFile, "rw").use { raf ->
                raf.setLength(0L)
                buf.flip()
                raf.channel.use { ch ->
                    while (buf.hasRemaining()) {
                        ch.write(buf)
                    }
                    ch.force(true)
                }
            }

            runCatching {
                Files.move(
                    tempFile.toPath(),
                    targetFile.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING
                )
            }.onFailure {
                if (!tempFile.renameTo(targetFile)) {
                    tempFile.copyTo(targetFile, overwrite = true)
                    tempFile.delete()
                }
            }
            true
        }.getOrDefault(false)
    }

    fun readSidecarMapped(
        sidecarFile: File,
        expectedFingerprint: VideoContentFingerprint? = null
    ): SidecarReadResult? {
        if (!sidecarFile.exists() || !sidecarFile.isFile) return null
        return runCatching {
            val fileLength = sidecarFile.length()
            if (fileLength < HEADER_BYTES.toLong() || fileLength > Int.MAX_VALUE.toLong()) {
                return@runCatching null
            }

            RandomAccessFile(sidecarFile, "r").use { raf ->
                raf.channel.use { channel ->
                    val mapped = channel.map(FileChannel.MapMode.READ_ONLY, 0L, fileLength)
                    mapped.order(ByteOrder.LITTLE_ENDIAN)

                    if (mapped.get() != MAGIC_0 ||
                        mapped.get() != MAGIC_1 ||
                        mapped.get() != MAGIC_2 ||
                        mapped.get() != MAGIC_3
                    ) {
                        return@runCatching null
                    }

                    val version = mapped.getInt()
                    if (version != SCHEMA_VERSION) return@runCatching null

                    val numChannels = mapped.getInt()
                    if (numChannels != FeatureFrame.NUM_CHANNELS) return@runCatching null

                    val frameCount = mapped.getInt()
                    if (frameCount <= 0) return@runCatching null

                    val expectedSize = HEADER_BYTES.toLong() + frameCount.toLong() * RECORD_BYTES.toLong()
                    if (expectedSize != fileLength) return@runCatching null

                    val hashBytes = ByteArray(8)
                    mapped.get(hashBytes, 0, 8)
                    if (!hashBytes.contentEquals(FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX)) {
                        return@runCatching null
                    }

                    val meanDtMs = mapped.getFloat()
                    if (!meanDtMs.isFinite() || meanDtMs <= 0f) return@runCatching null

                    val flags = mapped.getInt()
                    val storedFileSize = mapped.getLong()
                    val storedDurationMs = mapped.getLong()
                    val storedSampleHash = mapped.getLong()
                    val storedFingerprint = VideoContentFingerprint(
                        fileSizeBytes = storedFileSize,
                        durationMs = storedDurationMs,
                        sampleHash64 = storedSampleHash
                    )

                    if (expectedFingerprint != null && expectedFingerprint.isPopulated) {
                        if (!storedFingerprint.isPopulated || storedFingerprint != expectedFingerprint) {
                            return@runCatching null
                        }
                    }

                    val hasWorld3D = (flags and FLAG_HAS_WORLD_3D) != 0
                    val isFrontFacing = (flags and FLAG_IS_FRONT_FACING) != 0

                    val frames = ArrayList<FeatureFrame>(frameCount)
                    for (i in 0 until frameCount) {
                        val ts = mapped.getLong()
                        @Suppress("UNUSED_VARIABLE")
                        val dtMs = mapped.getFloat()
                        val torsoScale = mapped.getFloat()
                        val legScale = mapped.getFloat()
                        val meanConf = mapped.getFloat()
                        val channels = FloatArray(numChannels)
                        for (c in 0 until numChannels) {
                            channels[c] = mapped.getFloat()
                        }
                        frames.add(
                            FeatureFrame(
                                timestampMs = ts,
                                channels = channels,
                                torsoScalePx = torsoScale,
                                legScalePx = legScale,
                                meanDistalConf = meanConf,
                                hasWorld3D = hasWorld3D,
                                isFrontFacing = isFrontFacing
                            )
                        )
                    }

                    SidecarReadResult(
                        schemaVersion = version,
                        numChannels = numChannels,
                        meanDtMs = meanDtMs,
                        flags = flags,
                        features = frames,
                        fingerprint = storedFingerprint
                    )
                }
            }
        }.getOrNull()
    }
}
