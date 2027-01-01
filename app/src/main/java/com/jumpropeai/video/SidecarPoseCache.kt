package com.jumpropeai.video

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.PoseFrame
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.EnumMap

/**
 * Companion binary pose cache (`.jvxpose`) stored alongside `.jvxsidecar` so Sidecar Fast-Path
 * restores full skeleton landmarks, Bot PiP, trick markers, and pose export parity on repeat picks.
 *
 * Binary layout (Little Endian):
 * - Header (64 bytes):
 *   - 0..3   : Magic "JVXP"
 *   - 4..7   : version (Int = 2)
 *   - 8..11  : frameCount (Int)
 *   - 12..15 : landmarkCount (Int = BodyLandmark.entries.size)
 *   - 16..19 : imageWidth (Int)
 *   - 20..23 : imageHeight (Int)
 *   - 24..27 : flags (Int; bit 0 = hasWorld3D, bit 1 = isMirrored, bit 2 = hasFootTriangle)
 *   - 28..31 : reserved (Int = 0)
 *   - 32..39 : sourceFileSizeBytes (Long)
 *   - 40..47 : sourceDurationMs (Long)
 *   - 48..55 : sourceSampleHash64 (Long)
 *   - 56..63 : pipelineFingerprint64 (Long)
 * - Records (`frameCount * (8 + landmarkCount * 16)` bytes):
 *   - 0..7   : timestampMs (Long)
 *   - per landmark in BodyLandmark.entries:
 *     - x (Float; NaN if landmark absent)
 *     - y (Float)
 *     - confidence (Float)
 *     - torsoNormalizedZ (Float)
 */
object SidecarPoseCache {

    const val VERSION = 2
    const val HEADER_BYTES = 64
    const val MAX_FRAME_COUNT = 20_000

    private const val MAGIC_0 = 'J'.code.toByte()
    private const val MAGIC_1 = 'V'.code.toByte()
    private const val MAGIC_2 = 'X'.code.toByte()
    private const val MAGIC_3 = 'P'.code.toByte()

    private const val FLAG_HAS_WORLD_3D = 1 shl 0
    private const val FLAG_IS_MIRRORED = 1 shl 1
    private const val FLAG_HAS_FOOT_TRIANGLE = 1 shl 2
    private const val CHUNK_FRAMES = 64

    fun poseFileForVideo(directory: File, videoFileName: String): File {
        val cleanName = File(videoFileName).name
        val baseName = cleanName.substringBeforeLast('.').ifBlank { cleanName }
        return File(directory, "$baseName.jvxpose")
    }

    fun write(
        targetFile: File,
        poses: List<PoseFrame>,
        fingerprint: VideoContentFingerprint = VideoContentFingerprint(),
        pipelineFingerprint: Long = 0L
    ): Boolean {
        if (poses.isEmpty() || poses.size > MAX_FRAME_COUNT) return false
        val first = poses.firstOrNull { it.imageWidth > 0 && it.imageHeight > 0 } ?: return false
        val entries = BodyLandmark.entries
        val lmCount = entries.size
        val recordBytes = 8 + lmCount * 16

        val parent = targetFile.parentFile ?: File(".")
        val tmpFile = File(parent, "${targetFile.name}.tmp")
        return runCatching {
            targetFile.parentFile?.mkdirs()
            var flags = 0
            if (first.capabilities.hasWorld3D) flags = flags or FLAG_HAS_WORLD_3D
            if (first.isMirrored) flags = flags or FLAG_IS_MIRRORED
            if (first.capabilities.hasFootTriangle) flags = flags or FLAG_HAS_FOOT_TRIANGLE

            val header = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            header.put(MAGIC_0).put(MAGIC_1).put(MAGIC_2).put(MAGIC_3)
            header.putInt(VERSION)
            header.putInt(poses.size)
            header.putInt(lmCount)
            header.putInt(first.imageWidth)
            header.putInt(first.imageHeight)
            header.putInt(flags)
            header.putInt(0)
            header.putLong(fingerprint.fileSizeBytes)
            header.putLong(fingerprint.durationMs)
            header.putLong(fingerprint.sampleHash64)
            header.putLong(pipelineFingerprint)
            header.flip()

            val chunkBuf = ByteBuffer.allocate(CHUNK_FRAMES * recordBytes).order(ByteOrder.LITTLE_ENDIAN)
            RandomAccessFile(tmpFile, "rw").use { raf ->
                raf.setLength(0L)
                val ch = raf.channel
                writeFully(ch, header)
                var idx = 0
                while (idx < poses.size) {
                    val batchEnd = minOf(idx + CHUNK_FRAMES, poses.size)
                    chunkBuf.clear()
                    while (idx < batchEnd) {
                        val pf = poses[idx]
                        chunkBuf.putLong(pf.timestampMs)
                        val map = pf.landmarks
                        for (i in 0 until lmCount) {
                            val pt = map[entries[i]]
                            if (pt != null && pt.x.isFinite() && pt.y.isFinite() && pt.confidence.isFinite()) {
                                chunkBuf.putFloat(pt.x)
                                chunkBuf.putFloat(pt.y)
                                chunkBuf.putFloat(pt.confidence)
                                chunkBuf.putFloat(if (pt.torsoNormalizedZ.isFinite()) pt.torsoNormalizedZ else 0f)
                            } else {
                                chunkBuf.putFloat(Float.NaN)
                                chunkBuf.putFloat(0f)
                                chunkBuf.putFloat(0f)
                                chunkBuf.putFloat(0f)
                            }
                        }
                        idx++
                    }
                    chunkBuf.flip()
                    writeFully(ch, chunkBuf)
                }
                ch.force(true)
            }

            runCatching {
                Files.move(
                    tmpFile.toPath(),
                    targetFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE
                )
            }.onFailure {
                if (!tmpFile.renameTo(targetFile)) {
                    tmpFile.copyTo(targetFile, overwrite = true)
                    tmpFile.delete()
                }
            }
            true
        }.onFailure {
            runCatching { if (tmpFile.exists()) tmpFile.delete() }
        }.getOrDefault(false)
    }

    fun read(
        file: File,
        expectedFingerprint: VideoContentFingerprint? = null,
        expectedPipelineFingerprint: Long? = null,
        deleteOnMismatch: Boolean = true
    ): List<PoseFrame>? {
        if (!file.exists() || !file.isFile) return null
        val entries = BodyLandmark.entries
        val expectedLmCount = entries.size

        val result = runCatching {
            val fileLen = file.length()
            if (fileLen < HEADER_BYTES.toLong()) return@runCatching null

            RandomAccessFile(file, "r").use { raf ->
                val ch = raf.channel
                val header = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
                if (!readFully(ch, header, HEADER_BYTES)) return@runCatching null

                if (header.get() != MAGIC_0 || header.get() != MAGIC_1 ||
                    header.get() != MAGIC_2 || header.get() != MAGIC_3
                ) {
                    return@runCatching null
                }
                val version = header.getInt()
                val frameCount = header.getInt()
                val lmCount = header.getInt()
                val imgW = header.getInt()
                val imgH = header.getInt()
                val flags = header.getInt()
                header.getInt() // reserved
                val storedSize = header.getLong()
                val storedDur = header.getLong()
                val storedHash = header.getLong()
                val storedPipelineFingerprint = header.getLong()

                if (version != VERSION) return@runCatching null
                if (frameCount <= 0 || frameCount > MAX_FRAME_COUNT) return@runCatching null
                if (lmCount != expectedLmCount) return@runCatching null
                if (imgW <= 0 || imgH <= 0) return@runCatching null

                val recordBytes = 8 + lmCount * 16
                val expectedBytes = HEADER_BYTES.toLong() + frameCount.toLong() * recordBytes.toLong()
                if (fileLen != expectedBytes) return@runCatching null

                val storedFp = VideoContentFingerprint(
                    fileSizeBytes = storedSize,
                    durationMs = storedDur,
                    sampleHash64 = storedHash
                )
                if (expectedFingerprint != null && expectedFingerprint.isPopulated) {
                    if (!storedFp.isPopulated || storedFp != expectedFingerprint) {
                        return@runCatching null
                    }
                }
                if (expectedPipelineFingerprint != null && storedPipelineFingerprint != expectedPipelineFingerprint) {
                    return@runCatching null
                }

                val hasWorld3D = (flags and FLAG_HAS_WORLD_3D) != 0
                val isMirrored = (flags and FLAG_IS_MIRRORED) != 0
                val hasFootTriangle = (flags and FLAG_HAS_FOOT_TRIANGLE) != 0
                val caps = PoseCapabilities(
                    hasFootTriangle = hasFootTriangle,
                    hasWorld3D = hasWorld3D,
                    maxFpsTarget = 60,
                    backendName = "SIDECAR_CACHE_FASTPATH"
                )
                val invW = 1f / imgW.toFloat()
                val invH = 1f / imgH.toFloat()

                val chunkBuf = ByteBuffer.allocate(CHUNK_FRAMES * recordBytes).order(ByteOrder.LITTLE_ENDIAN)
                val poses = ArrayList<PoseFrame>(frameCount)
                var remaining = frameCount
                while (remaining > 0) {
                    val batch = minOf(remaining, CHUNK_FRAMES)
                    val batchBytes = batch * recordBytes
                    if (!readFully(ch, chunkBuf, batchBytes)) return@runCatching null
                    for (f in 0 until batch) {
                        val ts = chunkBuf.getLong()
                        val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
                        for (i in 0 until lmCount) {
                            val x = chunkBuf.getFloat()
                            val y = chunkBuf.getFloat()
                            val conf = chunkBuf.getFloat()
                            val tz = chunkBuf.getFloat()
                            if (x.isFinite() && y.isFinite() && conf.isFinite()) {
                                map[entries[i]] = LandmarkPoint(
                                    x = x,
                                    y = y,
                                    confidence = conf,
                                    z = 0f,
                                    normalizedX = (x * invW).coerceIn(0f, 1f),
                                    normalizedY = (y * invH).coerceIn(0f, 1f),
                                    torsoNormalizedZ = if (tz.isFinite()) tz else 0f
                                )
                            }
                        }
                        poses.add(
                            PoseFrame(
                                landmarks = map,
                                timestampMs = ts,
                                imageWidth = imgW,
                                imageHeight = imgH,
                                isMirrored = isMirrored,
                                capabilities = caps
                            )
                        )
                    }
                    remaining -= batch
                }
                poses
            }
        }.getOrNull()
        if (result == null && deleteOnMismatch) {
            runCatching { if (file.exists()) file.delete() }
        }
        return result
    }

    private fun writeFully(channel: FileChannel, buf: ByteBuffer) {
        while (buf.hasRemaining()) {
            channel.write(buf)
        }
    }

    private fun readFully(channel: FileChannel, buf: ByteBuffer, byteCount: Int): Boolean {
        buf.clear()
        buf.limit(byteCount)
        while (buf.hasRemaining()) {
            val read = channel.read(buf)
            if (read <= 0) return false
        }
        buf.flip()
        return true
    }
}
