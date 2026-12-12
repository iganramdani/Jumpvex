package com.jumpropeai.video

import com.jumpropeai.ai.signal.FeatureFrame
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.StandardCopyOption

data class SidecarReadResult(
    val schemaVersion: Int,
    val numChannels: Int,
    val meanDtMs: Float,
    val flags: Int,
    val features: List<FeatureFrame>
)

/**
 * [SIG-07] Flat binary sidecar cache (`.jvxsidecar`) for extracted 20-channel pose/audio telemetry.
 *
 * Binary layout (Little Endian):
 * - Header (32 bytes):
 *   - 0..3   : Magic "JVXS"
 *   - 4..7   : schemaVersion (Int = 1)
 *   - 8..11  : numChannels (Int = 20)
 *   - 12..15 : frameCount (Int)
 *   - 16..23 : FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX (8 bytes)
 *   - 24..27 : meanDtMs (Float)
 *   - 28..31 : flags (Int; bit 0 = hasWorld3D, bit 1 = isFrontFacing)
 * - Records (`frameCount * 104` bytes):
 *   - 0..7   : timestampMs (Long)
 *   - 8..11  : dtMs (Float)
 *   - 12..15 : torsoScalePx (Float)
 *   - 16..19 : legScalePx (Float)
 *   - 20..23 : meanDistalConf (Float)
 *   - 24..103: channels[0..19] (20 Floats)
 */
object SidecarTelemetryCache {

    const val SCHEMA_VERSION = 2
    const val HEADER_BYTES = 32
    const val RECORD_HEADER_BYTES = 24
    const val RECORD_BYTES = RECORD_HEADER_BYTES + FeatureFrame.NUM_CHANNELS * 4
    const val FLAG_HAS_WORLD_3D = 1 shl 0
    const val FLAG_IS_FRONT_FACING = 1 shl 1

    private const val MAGIC_0 = 'J'.code.toByte()
    private const val MAGIC_1 = 'V'.code.toByte()
    private const val MAGIC_2 = 'X'.code.toByte()
    private const val MAGIC_3 = 'S'.code.toByte()
    private const val DEFAULT_DT_MS = 33.333332f

    fun sidecarFileForVideo(directory: File, videoFileName: String): File {
        val cleanName = File(videoFileName).name
        val baseName = cleanName.substringBeforeLast('.').ifBlank { cleanName }
        return File(directory, "$baseName.jvxsidecar")
    }

    fun writeSidecar(targetFile: File, features: List<FeatureFrame>): Boolean {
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

    fun readSidecarMapped(sidecarFile: File): SidecarReadResult? {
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
                        features = frames
                    )
                }
            }
        }.getOrNull()
    }
}
