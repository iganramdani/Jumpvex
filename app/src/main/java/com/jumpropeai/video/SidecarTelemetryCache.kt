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
 * - Header (64 bytes):
 *   - 0..3   : Magic "JVXS"
 *   - 4..7   : schemaVersion (Int = 4)
 *   - 8..11  : numChannels (Int = FeatureFrame.NUM_CHANNELS = 24)
 *   - 12..15 : frameCount (Int)
 *   - 16..23 : FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX (8 bytes)
 *   - 24..27 : meanDtMs (Float)
 *   - 28..31 : flags (Int; bit 0 = hasWorld3D, bit 1 = isFrontFacing)
 *   - 32..39 : sourceFileSizeBytes (Long)
 *   - 40..47 : sourceDurationMs (Long)
 *   - 48..55 : sourceSampleHash64 (Long; 64-bit FNV-1a over size + duration + first/last 4 KB)
 *   - 56..63 : pipelineFingerprint64 (Long; 64-bit FNV-1a over pose model, Halpe26/ch12 flags, Ref2/cEyes versions, mode)
 * - Records (`frameCount * RECORD_BYTES` bytes):
 *   - 0..7   : timestampMs (Long)
 *   - 8..11  : dtMs (Float)
 *   - 12..15 : torsoScalePx (Float)
 *   - 16..19 : legScalePx (Float)
 *   - 20..23 : meanDistalConf (Float)
 *   - 24..end: channels[0..NUM_CHANNELS-1] (`NUM_CHANNELS` Floats)
 */
object SidecarTelemetryCache {

    const val SCHEMA_VERSION = 4
    const val HEADER_BYTES = 64
    const val MAX_FRAME_COUNT = 120_000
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

    /**
     * Computes a deterministic 64-bit FNV-1a pipeline fingerprint covering pose backend/model,
     * Halpe26/ch12 feature flags, Mini-VAR Ref 2 / cEyes versions, and analysis mode/downsample.
     */
    fun computePipelineFingerprint(
        poseBackendName: String,
        modelAssetName: String,
        modelAssetSizeBytes: Long,
        isHalpe26Pipeline: Boolean,
        enableCh12WristOrbit: Boolean,
        ref2Version: String,
        cEyesFormulaVersion: String,
        analysisModeTag: String,
        downsamplePolicyTag: String = "360x640"
    ): Long {
        var h = FNV64_OFFSET_BASIS
        h = foldStringFnv64(h, poseBackendName)
        h = foldStringFnv64(h, modelAssetName)
        h = foldLongFnv64(h, modelAssetSizeBytes.coerceAtLeast(0L))
        h = foldLongFnv64(h, if (isHalpe26Pipeline) 1L else 0L)
        h = foldLongFnv64(h, if (enableCh12WristOrbit) 1L else 0L)
        h = foldStringFnv64(h, ref2Version)
        h = foldStringFnv64(h, cEyesFormulaVersion)
        h = foldStringFnv64(h, analysisModeTag)
        h = foldStringFnv64(h, downsamplePolicyTag)
        return h
    }

    private fun foldStringFnv64(seed: Long, text: String): Long {
        val bytes = text.toByteArray(Charsets.UTF_8)
        var h = foldLongFnv64(seed, bytes.size.toLong())
        h = foldBytesFnv64(h, bytes, bytes.size)
        return h
    }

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

    private const val CHUNK_RECORDS = 512
    private const val CHUNK_BYTES = CHUNK_RECORDS * RECORD_BYTES

    private fun writeFully(channel: FileChannel, buf: ByteBuffer) {
        while (buf.hasRemaining()) {
            channel.write(buf)
        }
    }

    private fun readFully(channel: FileChannel, buf: ByteBuffer, byteCount: Int): Boolean {
        buf.clear()
        buf.limit(byteCount)
        while (buf.hasRemaining()) {
            val n = channel.read(buf)
            if (n < 0) return false
        }
        buf.flip()
        return true
    }

    fun writeSidecar(
        targetFile: File,
        features: List<FeatureFrame>,
        fingerprint: VideoContentFingerprint = VideoContentFingerprint(),
        pipelineFingerprint: Long = 0L
    ): Boolean {
        if (features.isEmpty() || features.size > MAX_FRAME_COUNT) return false
        val numChannels = FeatureFrame.NUM_CHANNELS
        for (i in features.indices) {
            val f = features[i]
            if (f.channels.size != numChannels) return false
            if (!f.torsoScalePx.isFinite() || !f.legScalePx.isFinite() || !f.meanDistalConf.isFinite()) {
                return false
            }
            val chArr = f.channels
            for (c in 0 until numChannels) {
                if (!chArr[c].isFinite()) return false
            }
        }

        val schemaPrefix = FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX
        if (schemaPrefix.size != 8) return false

        val parent = targetFile.parentFile ?: File(".")
        val tempFile = File(parent, "${targetFile.name}.tmp")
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
            if (!meanDtMs.isFinite() || meanDtMs <= 0f) return false

            var flags = 0
            val first = features[0]
            if (first.hasWorld3D) flags = flags or FLAG_HAS_WORLD_3D
            if (first.isFrontFacing) flags = flags or FLAG_IS_FRONT_FACING

            val headerBuf = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            headerBuf.put(MAGIC_0)
            headerBuf.put(MAGIC_1)
            headerBuf.put(MAGIC_2)
            headerBuf.put(MAGIC_3)
            headerBuf.putInt(SCHEMA_VERSION)
            headerBuf.putInt(numChannels)
            headerBuf.putInt(features.size)
            headerBuf.put(schemaPrefix, 0, 8)
            headerBuf.putFloat(meanDtMs)
            headerBuf.putInt(flags)
            headerBuf.putLong(fingerprint.fileSizeBytes)
            headerBuf.putLong(fingerprint.durationMs)
            headerBuf.putLong(fingerprint.sampleHash64)
            headerBuf.putLong(pipelineFingerprint)
            headerBuf.flip()

            val chunkBuf = ByteBuffer.allocate(CHUNK_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            RandomAccessFile(tempFile, "rw").use { raf ->
                raf.setLength(0L)
                raf.channel.use { ch ->
                    writeFully(ch, headerBuf)
                    var idx = 0
                    val total = features.size
                    while (idx < total) {
                        chunkBuf.clear()
                        val end = minOf(total, idx + CHUNK_RECORDS)
                        while (idx < end) {
                            val f = features[idx]
                            val dtMs = if (idx > 0) {
                                (f.timestampMs - features[idx - 1].timestampMs).coerceAtLeast(0L).toFloat()
                            } else {
                                meanDtMs
                            }
                            chunkBuf.putLong(f.timestampMs)
                            chunkBuf.putFloat(dtMs)
                            chunkBuf.putFloat(f.torsoScalePx)
                            chunkBuf.putFloat(f.legScalePx)
                            chunkBuf.putFloat(f.meanDistalConf)
                            val chArr = f.channels
                            for (c in 0 until numChannels) {
                                chunkBuf.putFloat(chArr[c])
                            }
                            idx++
                        }
                        chunkBuf.flip()
                        writeFully(ch, chunkBuf)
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
        }.onFailure {
            runCatching { if (tempFile.exists()) tempFile.delete() }
        }.getOrDefault(false)
    }

    private fun evictStaleSidecarAndOrphanVar(sidecarFile: File) {
        runCatching { if (sidecarFile.exists()) sidecarFile.delete() }
        val parent = sidecarFile.parentFile ?: return
        val baseName = sidecarFile.name.substringBeforeLast('.')
        if (baseName.isNotBlank()) {
            val pairedVar = File(parent, "$baseName.jvxvar")
            runCatching { if (pairedVar.exists()) pairedVar.delete() }
        }
    }

    fun readSidecarMapped(
        sidecarFile: File,
        expectedFingerprint: VideoContentFingerprint? = null,
        expectedPipelineFingerprint: Long? = null,
        deleteOnMismatch: Boolean = true
    ): SidecarReadResult? {
        if (!sidecarFile.exists() || !sidecarFile.isFile) return null
        val result = runCatching {
            val fileLength = sidecarFile.length()
            if (fileLength < HEADER_BYTES.toLong() || fileLength > Int.MAX_VALUE.toLong()) {
                return@runCatching null
            }

            RandomAccessFile(sidecarFile, "r").use { raf ->
                raf.channel.use { channel ->
                    val headerBuf = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
                    if (!readFully(channel, headerBuf, HEADER_BYTES)) {
                        return@runCatching null
                    }

                    if (headerBuf.get() != MAGIC_0 ||
                        headerBuf.get() != MAGIC_1 ||
                        headerBuf.get() != MAGIC_2 ||
                        headerBuf.get() != MAGIC_3
                    ) {
                        return@runCatching null
                    }

                    val version = headerBuf.getInt()
                    if (version != SCHEMA_VERSION) return@runCatching null

                    val numChannels = headerBuf.getInt()
                    if (numChannels != FeatureFrame.NUM_CHANNELS) return@runCatching null

                    val frameCount = headerBuf.getInt()
                    if (frameCount <= 0 || frameCount > MAX_FRAME_COUNT) return@runCatching null

                    val expectedSize = HEADER_BYTES.toLong() + frameCount.toLong() * RECORD_BYTES.toLong()
                    if (expectedSize != fileLength) return@runCatching null

                    val hashBytes = ByteArray(8)
                    headerBuf.get(hashBytes, 0, 8)
                    if (!hashBytes.contentEquals(FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX)) {
                        return@runCatching null
                    }

                    val meanDtMs = headerBuf.getFloat()
                    if (!meanDtMs.isFinite() || meanDtMs <= 0f) return@runCatching null

                    val flags = headerBuf.getInt()
                    val storedFileSize = headerBuf.getLong()
                    val storedDurationMs = headerBuf.getLong()
                    val storedSampleHash = headerBuf.getLong()
                    val storedPipelineFingerprint = headerBuf.getLong()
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
                    if (expectedPipelineFingerprint != null && storedPipelineFingerprint != expectedPipelineFingerprint) {
                        return@runCatching null
                    }

                    val hasWorld3D = (flags and FLAG_HAS_WORLD_3D) != 0
                    val isFrontFacing = (flags and FLAG_IS_FRONT_FACING) != 0

                    // Bounded chunked FileChannel reads eliminate native MappedByteBuffer mmap leaks & SIGBUS risks.
                    val chunkBuf = ByteBuffer.allocate(CHUNK_BYTES).order(ByteOrder.LITTLE_ENDIAN)
                    val frames = ArrayList<FeatureFrame>(frameCount)
                    var remaining = frameCount
                    while (remaining > 0) {
                        val batchCount = minOf(remaining, CHUNK_RECORDS)
                        val batchBytes = batchCount * RECORD_BYTES
                        if (!readFully(channel, chunkBuf, batchBytes)) {
                            return@runCatching null
                        }
                        for (i in 0 until batchCount) {
                            val ts = chunkBuf.getLong()
                            val dtMs = chunkBuf.getFloat()
                            val torsoScale = chunkBuf.getFloat()
                            val legScale = chunkBuf.getFloat()
                            val meanConf = chunkBuf.getFloat()
                            if (!dtMs.isFinite() || !torsoScale.isFinite() || !legScale.isFinite() || !meanConf.isFinite()) {
                                return@runCatching null
                            }
                            val channels = FloatArray(numChannels)
                            for (c in 0 until numChannels) {
                                val chVal = chunkBuf.getFloat()
                                if (!chVal.isFinite()) return@runCatching null
                                channels[c] = chVal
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
                        remaining -= batchCount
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
        if (result == null && deleteOnMismatch) {
            evictStaleSidecarAndOrphanVar(sidecarFile)
        }
        return result
    }
}
