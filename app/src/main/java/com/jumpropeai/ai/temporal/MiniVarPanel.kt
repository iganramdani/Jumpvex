package com.jumpropeai.ai.temporal

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.video.VideoContentFingerprint
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Verdict emitted by the on-device Video Studio Mini-VAR 3-Sense Panel
 * (Pose 24-ch + Optional Wrist-Crop Handle Vision + Optional Audio Whip CNN).
 */
enum class MiniVarStatus {
    VERIFIED,
    ROPELESS_VETO,
    POSE_ONLY
}

/**
 * Compact, immutable telemetry snapshot produced by Mini-VAR for both
 * Newbie-Friendly (`Simple`) and Technical (`Expert`) Video Studio indicators.
 */
data class MiniVarSummary(
    val status: MiniVarStatus = MiniVarStatus.POSE_ONLY,
    val poseProb: Float = 0f,
    val handleProb: Float? = null,
    val eyeScaleConfidence: Float = 0f,
    val whipProb: Float? = null,
    val audioConfidence: Float = 0f,
    val fusedProb: Float = 0f,
    val activeReferees: Int = 1,
    val ropelessVeto: Boolean = false,
    val cropsSampled: Int = 0,
    val audioWindowsSampled: Int = 0,
    val usedCache: Boolean = false,
    val vetoReason: String = "",
    val globalGateProb: Float? = null
) {
    val hasEyes: Boolean get() = handleProb != null && handleProb.isFinite()
    val hasEars: Boolean get() = whipProb != null && whipProb.isFinite() && audioConfidence > 0.05f
}

/**
 * Bridge 2: In-pass, zero-extra-decode evidence collector for Video Studio Mini-VAR.
 *
 * - Samples up to [MAX_WRIST_CROPS] tiny 96x96 RGB crops around MediaPipe wrists (landmarks 15/16)
 *   directly from the already-decoded `poseBmp` without allocating intermediate Bitmaps
 *   (`16 * 3 * 96 * 96` bytes = ~442 KB total RAM ceiling).
 * - Computes `eyeScaleConfidence` for Wide-Shot Protection.
 * - Extracts optional 2-ch 64-mel STFT spectrograms for Referee 3 (`jgt_v13_referee3.onnx`)
 *   plus `audioConfidence` for BGM/Mute Protection.
 */
class MiniVarEvidenceCollector(
    private val maxCrops: Int = MAX_WRIST_CROPS,
    private val sampleStrideFrames: Int = DEFAULT_SAMPLE_STRIDE_FRAMES
) {
    private val lock = Any()
    private val cropsRgbU8 = ArrayList<ByteArray>(maxCrops)
    private var observedActiveFrames = 0
    private var sumScaleConf = 0f
    private var scaleConfCount = 0

    private val audioSpecs = ArrayList<FloatArray>(MAX_AUDIO_WINDOWS)
    private var cachedAudioConfidence = 0f

    fun observePoseFrame(
        unrotatedBmp: Bitmap?,
        poseFrame: PoseFrame,
        rotationDegrees: Int
    ) {
        if (unrotatedBmp == null || unrotatedBmp.isRecycled) return
        val wBmp = unrotatedBmp.width
        val hBmp = unrotatedBmp.height
        if (wBmp < 32 || hBmp < 32) return

        val lSh = poseFrame.landmarks[BodyLandmark.LEFT_SHOULDER]
        val rSh = poseFrame.landmarks[BodyLandmark.RIGHT_SHOULDER]
        val lHip = poseFrame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = poseFrame.landmarks[BodyLandmark.RIGHT_HIP]
        val lWr = poseFrame.landmarks[BodyLandmark.LEFT_WRIST]
        val rWr = poseFrame.landmarks[BodyLandmark.RIGHT_WRIST]

        val bestWrist = when {
            lWr != null && rWr != null -> if (lWr.confidence >= rWr.confidence) lWr else rWr
            lWr != null -> lWr
            rWr != null -> rWr
            else -> null
        } ?: return
        if (bestWrist.confidence < 0.35f) return

        val effW = max(1, poseFrame.imageWidth).toFloat()
        val effH = max(1, poseFrame.imageHeight).toFloat()
        val torsoPx = estimateTorsoPx(lSh, rSh, lHip, rHip, effW, effH)
        val scaleConf = ((torsoPx - 48f) / 140f).coerceIn(0f, 1f)

        val shouldCapture: Boolean
        synchronized(lock) {
            observedActiveFrames++
            sumScaleConf += scaleConf
            scaleConfCount++
            shouldCapture = cropsRgbU8.size < maxCrops &&
                (observedActiveFrames == 1 || (observedActiveFrames % sampleStrideFrames) == 0)
        }
        if (!shouldCapture) return

        val normX = (bestWrist.x / effW).coerceIn(0f, 1f)
        val normY = (bestWrist.y / effH).coerceIn(0f, 1f)
        val (rawX, rawY) = mapUprightNormToRawBitmap(normX, normY, wBmp, hBmp, rotationDegrees)

        val scaleToBmp = min(wBmp.toFloat() / effW, hBmp.toFloat() / effH).coerceAtLeast(0.25f)
        val sidePx = (torsoPx * scaleToBmp * 0.42f).coerceIn(24f, min(wBmp, hBmp) * 0.45f)
        val patch = cropSquareRgbU8(unrotatedBmp, rawX, rawY, sidePx, CROP_SIZE) ?: return

        synchronized(lock) {
            if (cropsRgbU8.size < maxCrops) {
                cropsRgbU8.add(patch)
            }
        }
    }

    fun observeAudioSamples16k(pcm16k: FloatArray?, hadAudioTrack: Boolean) {
        if (!hadAudioTrack || pcm16k == null || pcm16k.size < AUDIO_SR / 2) {
            synchronized(lock) { cachedAudioConfidence = 0f }
            return
        }
        val (specs, conf) = extractAudioSpecsAndConfidence(pcm16k)
        synchronized(lock) {
            audioSpecs.clear()
            audioSpecs.addAll(specs)
            cachedAudioConfidence = conf
        }
    }

    fun observeAudioEnvelopeFallback(rmsPeak: Float, crestFactor: Float, hadAudioTrack: Boolean) {
        if (!hadAudioTrack || rmsPeak < 1e-3f) {
            synchronized(lock) { cachedAudioConfidence = 0f }
            return
        }
        // Loud constant BGM has low crest factor (~1.5..2.5); sharp rope whips have high crest (> 4.0)
        val conf = ((crestFactor - 2.0f) / 4.0f).coerceIn(0f, 1f)
        synchronized(lock) {
            if (audioSpecs.isEmpty()) {
                cachedAudioConfidence = conf
            }
        }
    }

    fun snapshotCrops(): List<ByteArray> = synchronized(lock) { cropsRgbU8.toList() }

    fun snapshotAudioSpecs(): List<FloatArray> = synchronized(lock) { audioSpecs.toList() }

    fun meanEyeScaleConfidence(): Float = synchronized(lock) {
        if (scaleConfCount <= 0) 0f else (sumScaleConf / scaleConfCount).coerceIn(0f, 1f)
    }

    fun audioConfidence(): Float = synchronized(lock) { cachedAudioConfidence }

    fun cropCount(): Int = synchronized(lock) { cropsRgbU8.size }

    fun audioWindowCount(): Int = synchronized(lock) { audioSpecs.size }

    companion object {
        const val CROP_SIZE = 96
        const val MAX_WRIST_CROPS = 16
        const val DEFAULT_SAMPLE_STRIDE_FRAMES = 6

        const val AUDIO_SR = 16000
        const val AUDIO_WINDOW_SAMPLES = 24000 // 1.5s matching jgt_referee3_audio_whip.py
        const val AUDIO_N_FFT = 512
        const val AUDIO_HOP = 372
        const val AUDIO_N_MELS = 64
        const val AUDIO_SPEC_TIME_BINS = 64
        const val MAX_AUDIO_WINDOWS = 12

        internal fun mapUprightNormToRawBitmap(
            normX: Float,
            normY: Float,
            rawW: Int,
            rawH: Int,
            rotationDegrees: Int
        ): Pair<Float, Float> {
            val rot = ((rotationDegrees % 360) + 360) % 360
            val rx: Float
            val ry: Float
            when (rot) {
                90 -> {
                    rx = normY
                    ry = 1f - normX
                }
                180 -> {
                    rx = 1f - normX
                    ry = 1f - normY
                }
                270 -> {
                    rx = 1f - normY
                    ry = normX
                }
                else -> {
                    rx = normX
                    ry = normY
                }
            }
            return Pair(rx * (rawW - 1).coerceAtLeast(1), ry * (rawH - 1).coerceAtLeast(1))
        }

        private fun estimateTorsoPx(
            lSh: com.jumpropeai.ai.LandmarkPoint?,
            rSh: com.jumpropeai.ai.LandmarkPoint?,
            lHip: com.jumpropeai.ai.LandmarkPoint?,
            rHip: com.jumpropeai.ai.LandmarkPoint?,
            effW: Float,
            effH: Float
        ): Float {
            val shY = when {
                lSh != null && rSh != null -> 0.5f * (lSh.y + rSh.y)
                lSh != null -> lSh.y
                rSh != null -> rSh.y
                else -> effH * 0.25f
            }
            val hipY = when {
                lHip != null && rHip != null -> 0.5f * (lHip.y + rHip.y)
                lHip != null -> lHip.y
                rHip != null -> rHip.y
                else -> effH * 0.55f
            }
            val shSpan = if (lSh != null && rSh != null) abs(lSh.x - rSh.x) else effW * 0.18f
            return max(abs(hipY - shY), shSpan * 1.15f).coerceAtLeast(32f)
        }

        /**
         * Extracts a CHW `[3, outSize, outSize]` uint8 RGB patch centered on `(cx, cy)` with
         * edge-clamped padding and nearest/bilinear sampling, avoiding intermediate Bitmaps.
         */
        internal fun cropSquareRgbU8(
            bmp: Bitmap,
            cx: Float,
            cy: Float,
            sidePx: Float,
            outSize: Int
        ): ByteArray? {
            val w = bmp.width
            val h = bmp.height
            if (w <= 0 || h <= 0 || outSize <= 0) return null
            val half = sidePx * 0.5f
            val x0 = cx - half
            val y0 = cy - half
            val step = sidePx / outSize.toFloat()

            val minX = x0.toInt().coerceIn(0, w - 1)
            val minY = y0.toInt().coerceIn(0, h - 1)
            val maxX = (x0 + sidePx).roundToInt().coerceIn(minX + 1, w)
            val maxY = (y0 + sidePx).roundToInt().coerceIn(minY + 1, h)
            val roiW = maxX - minX
            val roiH = maxY - minY
            if (roiW <= 0 || roiH <= 0) return null

            val roiPixels = IntArray(roiW * roiH)
            try {
                bmp.getPixels(roiPixels, 0, roiW, minX, minY, roiW, roiH)
            } catch (_: Exception) {
                return null
            }

            val plane = outSize * outSize
            val out = ByteArray(3 * plane)
            for (oy in 0 until outSize) {
                val sy = (y0 + (oy + 0.5f) * step).toInt().coerceIn(minY, maxY - 1) - minY
                val srcRow = sy * roiW
                val dstRow = oy * outSize
                for (ox in 0 until outSize) {
                    val sx = (x0 + (ox + 0.5f) * step).toInt().coerceIn(minX, maxX - 1) - minX
                    val argb = roiPixels[srcRow + sx]
                    val idx = dstRow + ox
                    out[idx] = ((argb ushr 16) and 0xFF).toByte()
                    out[plane + idx] = ((argb ushr 8) and 0xFF).toByte()
                    out[2 * plane + idx] = (argb and 0xFF).toByte()
                }
            }
            return out
        }

        internal fun extractAudioSpecsAndConfidence(pcm16k: FloatArray): Pair<List<FloatArray>, Float> {
            var sumSq = 0.0
            var peak = 0f
            for (v in pcm16k) {
                val a = abs(v)
                if (a > peak) peak = a
                sumSq += v.toDouble() * v.toDouble()
            }
            val rms = sqrt(sumSq / pcm16k.size.coerceAtLeast(1)).toFloat()
            if (rms < 1e-4f || peak < 1e-3f) return Pair(emptyList(), 0f)
            val crest = peak / max(rms, 1e-5f)
            val audioConf = ((crest - 2.0f) / 4.5f).coerceIn(0f, 1f)

            val nWin = min(MAX_AUDIO_WINDOWS, max(1, pcm16k.size / AUDIO_WINDOW_SAMPLES))
            val specs = ArrayList<FloatArray>(nWin)
            val stride = if (nWin == 1) 0 else (pcm16k.size - AUDIO_WINDOW_SAMPLES).coerceAtLeast(0) / (nWin - 1)
            for (w in 0 until nWin) {
                val start = (w * stride).coerceIn(0, (pcm16k.size - AUDIO_WINDOW_SAMPLES).coerceAtLeast(0))
                val winLen = min(AUDIO_WINDOW_SAMPLES, pcm16k.size - start)
                if (winLen < AUDIO_N_FFT) continue
                specs.add(computeLogMel2Ch(pcm16k, start, winLen))
            }
            return Pair(specs, audioConf)
        }

        private fun computeLogMel2Ch(pcm: FloatArray, offset: Int, length: Int): FloatArray {
            val out = FloatArray(2 * AUDIO_N_MELS * AUDIO_SPEC_TIME_BINS)
            val nFrames = min(AUDIO_SPEC_TIME_BINS, max(1, (length - AUDIO_N_FFT) / AUDIO_HOP + 1))
            val hann = FloatArray(AUDIO_N_FFT) { i ->
                (0.5 * (1.0 - cos(2.0 * PI * i / (AUDIO_N_FFT - 1)))).toFloat()
            }
            val nBins = AUDIO_N_FFT / 2 + 1
            val melLow = 2595.0 * ln(1.0 + 60.0 / 700.0) / ln(10.0)
            val melHigh = 2595.0 * ln(1.0 + (AUDIO_SR * 0.5) / 700.0) / ln(10.0)
            val binEdges = IntArray(AUDIO_N_MELS + 2) { m ->
                val mel = melLow + (melHigh - melLow) * m / (AUDIO_N_MELS + 1)
                val hz = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)
                ((hz * AUDIO_N_FFT) / AUDIO_SR).roundToInt().coerceIn(0, nBins - 1)
            }

            // Lightweight coarse band energy + temporal flux proxy matching [2, 64, T] contract
            val melGrid = FloatArray(AUDIO_N_MELS * AUDIO_SPEC_TIME_BINS)
            val frameBuf = FloatArray(AUDIO_N_FFT)
            for (t in 0 until nFrames) {
                val base = offset + t * AUDIO_HOP
                var prev = 0f
                for (i in 0 until AUDIO_N_FFT) {
                    val s = if (base + i < pcm.size) pcm[base + i] else 0f
                    // Simple 1st-order high-pass pre-emphasis matching 60 Hz HPF intent
                    frameBuf[i] = (s - 0.95f * prev) * hann[i]
                    prev = s
                }
                for (m in 0 until AUDIO_N_MELS) {
                    val b0 = binEdges[m]
                    val b1 = max(b0 + 1, binEdges[m + 2])
                    val kCenter = ((b0 + b1) * 0.5f).coerceIn(1f, (nBins - 1).toFloat())
                    val omega = (2.0 * PI * kCenter / AUDIO_N_FFT).toFloat()
                    var re = 0.0
                    var im = 0.0
                    var n = 0
                    while (n < AUDIO_N_FFT) {
                        val v = frameBuf[n].toDouble()
                        val ang = omega * n
                        re += v * cos(ang.toDouble())
                        im -= v * kotlin.math.sin(ang.toDouble())
                        n += 2
                    }
                    val mag = sqrt(re * re + im * im).toFloat() / (AUDIO_N_FFT * 0.5f)
                    melGrid[m * AUDIO_SPEC_TIME_BINS + t] = ln(max(mag, 1e-6f))
                }
            }

            // Standardize channel 0 (log-mel) and compute channel 1 (positive temporal flux)
            var sum = 0.0
            for (v in melGrid) sum += v
            val mean = (sum / melGrid.size).toFloat()
            var varSum = 0.0
            for (v in melGrid) {
                val d = v - mean
                varSum += d * d
            }
            val std = sqrt(varSum / melGrid.size).toFloat().coerceAtLeast(1e-4f)
            val plane = AUDIO_N_MELS * AUDIO_SPEC_TIME_BINS
            for (m in 0 until AUDIO_N_MELS) {
                val rowOff = m * AUDIO_SPEC_TIME_BINS
                for (t in 0 until AUDIO_SPEC_TIME_BINS) {
                    val z = ((melGrid[rowOff + t] - mean) / std).coerceIn(-6f, 6f)
                    out[rowOff + t] = z
                    val prevZ = if (t > 0) ((melGrid[rowOff + t - 1] - mean) / std).coerceIn(-6f, 6f) else z
                    out[plane + rowOff + t] = max(0f, z - prevZ)
                }
            }
            return out
        }
    }
}

/**
 * Bridge 3: Sequential, anti-OOM ONNX runner for optional Referee 2 v2 (Wrist-Crop Eyes)
 * and Referee 3 (Audio Whip Ears). Always closes each OrtSession immediately after inference
 * to preserve the Helio G85 4 GB RAM ceiling.
 */
object MiniVarOnnxRunner {
    const val REFEREE2_ONNX_NAME = "jgt_v13_referee2_v2.onnx"
    const val REFEREE3_ONNX_NAME = "jgt_v13_referee3.onnx"

    fun hasAnyModelAsset(context: Context): Boolean {
        val names = arrayOf(REFEREE2_ONNX_NAME, REFEREE3_ONNX_NAME)
        val localDir = File(context.filesDir, "models")
        for (name in names) {
            val localFile = File(localDir, name)
            if (localFile.isFile && localFile.length() > 1024L) return true
            val inAssets = runCatching {
                context.assets.open("models/$name").use { true }
            }.getOrDefault(false)
            if (inAssets) return true
        }
        return false
    }

    private fun readOptionalModelBytes(context: Context, fileName: String): ByteArray? {
        val localFile = File(File(context.filesDir, "models"), fileName)
        if (localFile.isFile && localFile.length() > 1024L) {
            return runCatching { localFile.readBytes() }.getOrNull()
        }
        return runCatching {
            context.assets.open("models/$fileName").use { it.readBytes() }
        }.getOrNull()
    }

    fun inferHandleProb(
        context: Context,
        cropsRgbU8: List<ByteArray>,
        intraOpThreads: Int = 2
    ): Float? {
        if (cropsRgbU8.isEmpty()) return null
        val modelBytes = readOptionalModelBytes(context, REFEREE2_ONNX_NAME) ?: return null
        return runCatching {
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(intraOpThreads.coerceIn(1, 2))
                setInterOpNumThreads(1)
                setMemoryPatternOptimization(true)
                setCPUArenaAllocator(false)
            }
            opts.use { sessionOpts ->
                env.createSession(modelBytes, sessionOpts).use { session ->
                    val b = cropsRgbU8.size
                    val perCrop = 3 * MiniVarEvidenceCollector.CROP_SIZE * MiniVarEvidenceCollector.CROP_SIZE
                    val flat = FloatArray(b * perCrop)
                    for (i in 0 until b) {
                        val src = cropsRgbU8[i]
                        val off = i * perCrop
                        val len = min(src.size, perCrop)
                        for (k in 0 until len) {
                            flat[off + k] = (src[k].toInt() and 0xFF) * (1f / 255f)
                        }
                    }
                    val shape = longArrayOf(
                        b.toLong(),
                        3L,
                        MiniVarEvidenceCollector.CROP_SIZE.toLong(),
                        MiniVarEvidenceCollector.CROP_SIZE.toLong()
                    )
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), shape).use { tensor ->
                        session.run(mapOf("wrist_crop_rgb01" to tensor)).use { res ->
                            val outTensor = res[0] as? OnnxTensor ?: return@use null
                            val outBuf = outTensor.floatBuffer ?: return@use null
                            val probs = FloatArray(outBuf.remaining())
                            outBuf.get(probs)
                            trimmedMeanProb(probs)
                        }
                    }
                }
            }
        }.getOrNull()
    }

    fun inferAudioWhipProb(
        context: Context,
        audioSpecs: List<FloatArray>,
        intraOpThreads: Int = 2
    ): Float? {
        if (audioSpecs.isEmpty()) return null
        val modelBytes = readOptionalModelBytes(context, REFEREE3_ONNX_NAME) ?: return null
        return runCatching {
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(intraOpThreads.coerceIn(1, 2))
                setInterOpNumThreads(1)
                setMemoryPatternOptimization(true)
                setCPUArenaAllocator(false)
            }
            opts.use { sessionOpts ->
                env.createSession(modelBytes, sessionOpts).use { session ->
                    val b = audioSpecs.size
                    val perSpec = 2 * MiniVarEvidenceCollector.AUDIO_N_MELS * MiniVarEvidenceCollector.AUDIO_SPEC_TIME_BINS
                    val flat = FloatArray(b * perSpec)
                    for (i in 0 until b) {
                        val src = audioSpecs[i]
                        System.arraycopy(src, 0, flat, i * perSpec, min(src.size, perSpec))
                    }
                    val shape = longArrayOf(
                        b.toLong(),
                        2L,
                        MiniVarEvidenceCollector.AUDIO_N_MELS.toLong(),
                        MiniVarEvidenceCollector.AUDIO_SPEC_TIME_BINS.toLong()
                    )
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), shape).use { tensor ->
                        session.run(mapOf("audio_spec_2ch" to tensor)).use { res ->
                            val outTensor = res[0] as? OnnxTensor ?: return@use null
                            val outBuf = outTensor.floatBuffer ?: return@use null
                            val probs = FloatArray(outBuf.remaining())
                            outBuf.get(probs)
                            trimmedMeanProb(probs)
                        }
                    }
                }
            }
        }.getOrNull()
    }

    internal fun trimmedMeanProb(values: FloatArray): Float? {
        val valid = values.filter { it.isFinite() }.map { it.coerceIn(0f, 1f) }.sorted()
        if (valid.isEmpty()) return null
        if (valid.size <= 3) return valid.average().toFloat()
        val trim = max(1, valid.size / 6)
        val sub = valid.subList(trim, (valid.size - trim).coerceAtLeast(trim + 1))
        return sub.average().toFloat().coerceIn(0f, 1f)
    }
}

/**
 * Bridge 4: Pure-Kotlin mirror of `jgt_v13_var_3referee_panel.py`.
 * Applies Wide-Shot Protection, BGM/Mute Protection, and conservative Ropeless Veto Guard.
 */
object MiniVarDecisionGate {
    private const val BASE_W_POSE = 0.45f
    private const val BASE_W_EYES = 0.35f
    private const val BASE_W_EARS = 0.20f
    private const val MIN_EYES_FLOOR = 0.20f

    fun evaluate(
        poseProb: Float,
        handleProb: Float?,
        eyeScaleConfidence: Float,
        whipProb: Float?,
        audioConfidence: Float,
        meta: ModelCalibrationMeta,
        cropsSampled: Int = 0,
        audioWindowsSampled: Int = 0,
        usedCache: Boolean = false,
        globalGateProb: Float? = null
    ): MiniVarSummary {
        val pPose = if (poseProb.isFinite()) poseProb.coerceIn(0f, 1f) else 0.5f
        val validGate = globalGateProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f)
        val globalGateVeto = validGate != null && validGate < meta.studioGlobalGateThreshold
        val hasEyes = handleProb != null && handleProb.isFinite()
        val cEyes = if (eyeScaleConfidence.isFinite()) eyeScaleConfidence.coerceIn(0f, 1f) else 0f
        val cEars = if (audioConfidence.isFinite()) audioConfidence.coerceIn(0f, 1f) else 0f
        val hasAudibleEars = whipProb != null && whipProb.isFinite() && cEars > 0.05f

        val activeRefs = 1 + (if (hasEyes) 1 else 0) + (if (hasAudibleEars) 1 else 0)
        if (!meta.miniVarEnabled || (!hasEyes && !hasAudibleEars)) {
            return MiniVarSummary(
                status = if (globalGateVeto) MiniVarStatus.ROPELESS_VETO else MiniVarStatus.POSE_ONLY,
                poseProb = pPose,
                handleProb = handleProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f),
                eyeScaleConfidence = cEyes,
                whipProb = whipProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f),
                audioConfidence = cEars,
                fusedProb = if (globalGateVeto) min(pPose, validGate!!) else pPose,
                activeReferees = 1,
                ropelessVeto = globalGateVeto,
                cropsSampled = cropsSampled,
                audioWindowsSampled = audioWindowsSampled,
                usedCache = usedCache,
                vetoReason = if (globalGateVeto) {
                    "Global Gatekeeper Veto: clip-level motion does not match active jump rope"
                } else {
                    ""
                },
                globalGateProb = validGate
            )
        }

        val pEyes = if (hasEyes) handleProb!!.coerceIn(0f, 1f) else 0.5f
        val pEars = if (hasAudibleEars) whipProb!!.coerceIn(0f, 1f) else 0.5f

        val wPose = BASE_W_POSE
        val wEyes = if (hasEyes) BASE_W_EYES * max(MIN_EYES_FLOOR, cEyes) else 0f
        val wEars = if (hasAudibleEars) BASE_W_EARS * cEars else 0f
        val totalW = max(1e-5f, wPose + wEyes + wEars)
        val fused = ((wPose * pPose + wEyes * pEyes + wEars * pEars) / totalW).coerceIn(0f, 1f)

        val eyesClearRopeless = hasEyes &&
            pEyes <= meta.miniVarRopelessVetoThreshold &&
            cEyes >= meta.miniVarMinEyeScaleConfidence
        val earsAgreeOrUnavailable = !hasAudibleEars || pEars <= meta.miniVarMaxEarsForVeto
        val strongEyesOverride = hasEyes &&
            pEyes <= meta.miniVarStrongEyesOverrideThreshold &&
            cEyes >= meta.miniVarStrongEyesOverrideMinScale
        val eyesVeto = eyesClearRopeless && (earsAgreeOrUnavailable || strongEyesOverride)
        val triggerVeto = globalGateVeto || eyesVeto

        val status = if (triggerVeto) MiniVarStatus.ROPELESS_VETO else MiniVarStatus.VERIFIED
        val reason = if (triggerVeto) {
            when {
                globalGateVeto && eyesVeto ->
                    "Dual Veto: clip-level gatekeeper and wrist vision confirm non-skipping clip"
                globalGateVeto ->
                    "Global Gatekeeper Veto: clip-level motion does not match active jump rope"
                hasAudibleEars && !earsAgreeOrUnavailable && strongEyesOverride ->
                    "Ropeless Veto: strong close-up eyes confirm no handle (overrides audio)"
                hasAudibleEars ->
                    "Ropeless Veto: no handle visible and no rope whip audio"
                else ->
                    "Ropeless Veto: no rope handle visible at wrists"
            }
        } else {
            ""
        }
        return MiniVarSummary(
            status = status,
            poseProb = pPose,
            handleProb = if (hasEyes) pEyes else null,
            eyeScaleConfidence = cEyes,
            whipProb = if (hasAudibleEars) pEars else null,
            audioConfidence = cEars,
            fusedProb = if (globalGateVeto) min(fused, validGate!!) else fused,
            activeReferees = activeRefs,
            ropelessVeto = triggerVeto,
            cropsSampled = cropsSampled,
            audioWindowsSampled = audioWindowsSampled,
            usedCache = usedCache,
            vetoReason = reason,
            globalGateProb = validGate
        )
    }
}

/**
 * Bridge 5: Lightweight companion `.jvxvar` cache paired with `.jvxsidecar` so Video Studio
 * Sidecar Fast-Path preserves Mini-VAR verdicts without decoding video bitmaps again.
 */
object MiniVarCacheStore {
    private const val CACHE_VERSION = 2

    fun cacheFileForVideo(directory: File, videoFileName: String): File {
        val cleanName = File(videoFileName).name
        val base = cleanName.substringBeforeLast('.').ifBlank { cleanName }
        return File(directory, "$base.jvxvar")
    }

    private fun currentSchemaHex(): String =
        FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }

    fun write(
        file: File,
        summary: MiniVarSummary,
        fingerprint: VideoContentFingerprint = VideoContentFingerprint()
    ): Boolean {
        val parent = file.parentFile ?: File(".")
        val tmp = File(parent, "${file.name}.tmp")
        return runCatching {
            file.parentFile?.mkdirs()
            val content = buildString {
                append("version=").append(CACHE_VERSION).append('\n')
                append("schema=").append(currentSchemaHex()).append('\n')
                append("fpSize=").append(fingerprint.fileSizeBytes).append('\n')
                append("fpDur=").append(fingerprint.durationMs).append('\n')
                append("fpHash=").append(fingerprint.sampleHash64).append('\n')
                append("handleProb=").append(summary.handleProb?.toString() ?: "null").append('\n')
                append("eyeScaleConfidence=").append(summary.eyeScaleConfidence).append('\n')
                append("whipProb=").append(summary.whipProb?.toString() ?: "null").append('\n')
                append("audioConfidence=").append(summary.audioConfidence).append('\n')
                append("cropsSampled=").append(summary.cropsSampled).append('\n')
                append("audioWindowsSampled=").append(summary.audioWindowsSampled).append('\n')
            }
            tmp.writeText(content, Charsets.UTF_8)
            if (!tmp.renameTo(file)) {
                tmp.copyTo(file, overwrite = true)
                tmp.delete()
            }
            true
        }.onFailure {
            runCatching { if (tmp.exists()) tmp.delete() }
        }.getOrDefault(false)
    }

    fun read(
        file: File,
        poseProb: Float,
        meta: ModelCalibrationMeta,
        globalGateProb: Float? = null,
        expectedFingerprint: VideoContentFingerprint? = null
    ): MiniVarSummary? {
        if (!file.isFile) return null
        return runCatching {
            val map = HashMap<String, String>()
            file.readLines(Charsets.UTF_8).forEach { line ->
                val idx = line.indexOf('=')
                if (idx > 0) {
                    map[line.substring(0, idx).trim()] = line.substring(idx + 1).trim()
                }
            }
            if (map["version"]?.toIntOrNull() != CACHE_VERSION) return@runCatching null
            if (map["schema"] != currentSchemaHex()) return@runCatching null
            val storedFp = VideoContentFingerprint(
                fileSizeBytes = map["fpSize"]?.toLongOrNull() ?: 0L,
                durationMs = map["fpDur"]?.toLongOrNull() ?: 0L,
                sampleHash64 = map["fpHash"]?.toLongOrNull() ?: 0L
            )
            if (expectedFingerprint != null && expectedFingerprint.isPopulated) {
                if (!storedFp.isPopulated || storedFp != expectedFingerprint) {
                    return@runCatching null
                }
            }
            val handleProb = map["handleProb"]?.takeUnless { it == "null" }?.toFloatOrNull()
            val eyeScale = map["eyeScaleConfidence"]?.toFloatOrNull() ?: 0f
            val whipProb = map["whipProb"]?.takeUnless { it == "null" }?.toFloatOrNull()
            val audioConf = map["audioConfidence"]?.toFloatOrNull() ?: 0f
            val crops = map["cropsSampled"]?.toIntOrNull() ?: 0
            val audioWins = map["audioWindowsSampled"]?.toIntOrNull() ?: 0
            MiniVarDecisionGate.evaluate(
                poseProb = poseProb,
                handleProb = handleProb,
                eyeScaleConfidence = eyeScale,
                whipProb = whipProb,
                audioConfidence = audioConf,
                meta = meta,
                cropsSampled = crops,
                audioWindowsSampled = audioWins,
                usedCache = true,
                globalGateProb = globalGateProb
            )
        }.getOrNull()
    }
}
