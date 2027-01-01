package com.jumpropeai.ai.temporal

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.debug.DevBlackBox
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import com.jumpropeai.video.VideoContentFingerprint
import java.io.File
import java.io.RandomAccessFile
import java.nio.FloatBuffer
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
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
 *   directly from the already-decoded frame bitmap without allocating intermediate Bitmaps
 *   (`100 * 3 * 96 * 96` bytes = ~2.76 MB total RAM ceiling).
 * - Uses uniform anti-gap time buckets across [videoDurationMs] when available, falling back to
 *   frame-stride sampling when duration or timestamp is unknown.
 * - Computes `eyeScaleConfidence` for Wide-Shot Protection.
 * - Extracts optional 2-ch 64-mel STFT spectrograms for Referee 3 (`jgt_v13_referee3.onnx`)
 *   plus `audioConfidence` for BGM/Mute Protection.
 */
class MiniVarEvidenceCollector(
    private val maxCrops: Int = MAX_WRIST_CROPS,
    private val sampleStrideFrames: Int = DEFAULT_SAMPLE_STRIDE_FRAMES,
    private val videoDurationMs: Long = 0L
) {
    private val lock = Any()
    private val safeMaxCrops: Int = maxCrops.coerceAtLeast(1)
    private val safeSampleStride: Int = sampleStrideFrames.coerceAtLeast(1)
    private val cropsRgbU8 = ArrayList<ByteArray>(safeMaxCrops)
    private val filledBuckets = BooleanArray(safeMaxCrops)
    private var observedActiveFrames = 0
    private var sumScaleConf = 0f
    private var scaleConfCount = 0

    private val audioSpecs = ArrayList<FloatArray>(MAX_AUDIO_WINDOWS)
    private var cachedAudioConfidence = 0f

    internal fun bucketIndexFor(frameTimestampMs: Long): Int {
        if (videoDurationMs <= 0L || frameTimestampMs < 0L) return -1
        return ((frameTimestampMs * safeMaxCrops.toLong()) / videoDurationMs)
            .toInt()
            .coerceIn(0, safeMaxCrops - 1)
    }

    fun wantsCropAt(frameTimestampMs: Long): Boolean = synchronized(lock) {
        if (cropsRgbU8.size >= safeMaxCrops) return false
        val bucketIdx = bucketIndexFor(frameTimestampMs)
        if (bucketIdx >= 0) {
            !filledBuckets[bucketIdx]
        } else {
            true
        }
    }

    private var lastPendingScaleConf = 0f

    /**
     * Evaluates whether a frame with a valid wrist should capture a crop without polluting
     * `sumScaleConf`/`scaleConfCount` on skipped frames. Scale confidence is recorded strictly
     * when a crop is actually committed via [commitCapturedCrop] or [commitSecondaryWristCrop].
     * Returns bucket index (`>= 0`) for time-bucket mode, [CAPTURE_STRIDE] for legacy stride mode,
     * or [CAPTURE_SKIP] if no crop should be captured on this frame.
     */
    internal fun evaluateCaptureAndRecordScale(
        frameTimestampMs: Long,
        wristConfidence: Float,
        scaleConf: Float
    ): Int {
        if (!wristConfidence.isFinite() || wristConfidence < MIN_WRIST_CONFIDENCE) return CAPTURE_SKIP
        if (!scaleConf.isFinite()) return CAPTURE_SKIP
        val bucketIdx = bucketIndexFor(frameTimestampMs)
        return synchronized(lock) {
            observedActiveFrames++
            val token = if (cropsRgbU8.size >= safeMaxCrops) {
                CAPTURE_SKIP
            } else if (bucketIdx >= 0) {
                if (!filledBuckets[bucketIdx]) bucketIdx else CAPTURE_SKIP
            } else {
                val strideHit = observedActiveFrames == 1 || (observedActiveFrames % safeSampleStride) == 0
                if (strideHit) CAPTURE_STRIDE else CAPTURE_SKIP
            }
            if (token != CAPTURE_SKIP) {
                lastPendingScaleConf = scaleConf
            }
            token
        }
    }

    internal fun commitCapturedCrop(
        captureToken: Int,
        patch: ByteArray,
        scaleConf: Float = Float.NaN
    ): Boolean {
        if (captureToken == CAPTURE_SKIP) return false
        return synchronized(lock) {
            if (cropsRgbU8.size >= safeMaxCrops) return false
            if (captureToken >= 0) {
                if (captureToken >= filledBuckets.size || filledBuckets[captureToken]) return false
                filledBuckets[captureToken] = true
            }
            cropsRgbU8.add(patch)
            val effectiveScale = if (scaleConf.isFinite()) scaleConf else lastPendingScaleConf
            if (effectiveScale.isFinite()) {
                sumScaleConf += effectiveScale
                scaleConfCount++
            }
            true
        }
    }

    internal fun commitSecondaryWristCrop(patch: ByteArray, scaleConf: Float): Boolean {
        return synchronized(lock) {
            if (cropsRgbU8.size >= safeMaxCrops) return false
            cropsRgbU8.add(patch)
            if (scaleConf.isFinite()) {
                sumScaleConf += scaleConf
                scaleConfCount++
            }
            true
        }
    }

    fun observePoseFrame(
        unrotatedBmp: Bitmap?,
        poseFrame: PoseFrame,
        rotationDegrees: Int,
        frameTimestampMs: Long = -1L
    ) {
        if (unrotatedBmp == null || unrotatedBmp.isRecycled) return
        val wBmp = unrotatedBmp.width
        val hBmp = unrotatedBmp.height
        if (wBmp < 64 || hBmp < 64) return

        val lSh = poseFrame.landmarks[BodyLandmark.LEFT_SHOULDER]
        val rSh = poseFrame.landmarks[BodyLandmark.RIGHT_SHOULDER]
        val lHip = poseFrame.landmarks[BodyLandmark.LEFT_HIP]
        val rHip = poseFrame.landmarks[BodyLandmark.RIGHT_HIP]
        val lEl = poseFrame.landmarks[BodyLandmark.LEFT_ELBOW]
        val rEl = poseFrame.landmarks[BodyLandmark.RIGHT_ELBOW]
        val lWr = poseFrame.landmarks[BodyLandmark.LEFT_WRIST]
        val rWr = poseFrame.landmarks[BodyLandmark.RIGHT_WRIST]

        val validLWr = lWr?.takeIf {
            it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() && it.confidence >= MIN_WRIST_CONFIDENCE
        }
        val validRWr = rWr?.takeIf {
            it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() && it.confidence >= MIN_WRIST_CONFIDENCE
        }
        val primaryWrist: com.jumpropeai.ai.LandmarkPoint
        val primaryElbow: com.jumpropeai.ai.LandmarkPoint?
        val secondaryWrist: com.jumpropeai.ai.LandmarkPoint?
        val secondaryElbow: com.jumpropeai.ai.LandmarkPoint?
        when {
            validLWr != null && validRWr != null -> {
                if (validLWr.confidence >= validRWr.confidence) {
                    primaryWrist = validLWr
                    primaryElbow = lEl
                    secondaryWrist = validRWr
                    secondaryElbow = rEl
                } else {
                    primaryWrist = validRWr
                    primaryElbow = rEl
                    secondaryWrist = validLWr
                    secondaryElbow = lEl
                }
            }
            validLWr != null -> {
                primaryWrist = validLWr
                primaryElbow = lEl
                secondaryWrist = null
                secondaryElbow = null
            }
            validRWr != null -> {
                primaryWrist = validRWr
                primaryElbow = rEl
                secondaryWrist = null
                secondaryElbow = null
            }
            else -> return
        }

        val effW = max(1, poseFrame.imageWidth).toFloat()
        val effH = max(1, poseFrame.imageHeight).toFloat()
        val rotNorm = ((rotationDegrees % 360) + 360) % 360
        val isRot90or270 = rotNorm == 90 || rotNorm == 270
        val rawUprightW = if (isRot90or270) hBmp.toFloat() else wBmp.toFloat()
        val rawUprightH = if (isRot90or270) wBmp.toFloat() else hBmp.toFloat()
        val torsoPx = estimateTorsoPx(lSh, rSh, lHip, rHip, effW, effH)
        val scaleToBmp = min(rawUprightW / effW, rawUprightH / effH).coerceAtLeast(0.25f)
        val torsoPxInBmp = torsoPx * scaleToBmp
        val sidePx = computeCropSidePx(torsoPxInBmp, wBmp, hBmp)
        val scaleConf = computeResolutionAwareEyeScaleConfidence(
            torsoPx = torsoPxInBmp,
            frameHeightPx = rawUprightH,
            rawBitmapMinDimPx = min(wBmp, hBmp),
            rawCropSidePx = sidePx
        )
        if (!torsoPx.isFinite() || !scaleConf.isFinite()) return

        val captureToken = evaluateCaptureAndRecordScale(
            frameTimestampMs = frameTimestampMs,
            wristConfidence = primaryWrist.confidence,
            scaleConf = scaleConf
        )
        if (captureToken == CAPTURE_SKIP) return

        val (normX, normY) = computeShiftedWristNorm(primaryWrist, primaryElbow, effW, effH)
        val (rawX, rawY) = mapUprightNormToRawBitmap(normX, normY, wBmp, hBmp, rotationDegrees)

        val patch = cropSquareRgbU8(
            bmp = unrotatedBmp,
            cx = rawX,
            cy = rawY,
            sidePx = sidePx,
            outSize = CROP_SIZE,
            rotationDegrees = rotationDegrees
        ) ?: return

        val primaryCommitted = commitCapturedCrop(captureToken, patch, scaleConf)
        if (primaryCommitted && secondaryWrist != null && needsMoreCrops()) {
            val (secNormX, secNormY) = computeShiftedWristNorm(secondaryWrist, secondaryElbow, effW, effH)
            val (secRawX, secRawY) = mapUprightNormToRawBitmap(secNormX, secNormY, wBmp, hBmp, rotationDegrees)
            val secPatch = cropSquareRgbU8(
                bmp = unrotatedBmp,
                cx = secRawX,
                cy = secRawY,
                sidePx = sidePx,
                outSize = CROP_SIZE,
                rotationDegrees = rotationDegrees
            )
            if (secPatch != null) {
                commitSecondaryWristCrop(secPatch, scaleConf)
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
        if (!hadAudioTrack || !rmsPeak.isFinite() || !crestFactor.isFinite() || rmsPeak < 1e-3f) {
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

    fun needsMoreCrops(): Boolean = synchronized(lock) { cropsRgbU8.size < safeMaxCrops }

    fun audioWindowCount(): Int = synchronized(lock) { audioSpecs.size }

    companion object {
        const val CROP_SIZE = 96
        const val MAX_WRIST_CROPS = 100
        const val DEFAULT_SAMPLE_STRIDE_FRAMES = 6
        const val MIN_WRIST_CONFIDENCE = 0.25f
        const val MIN_ELBOW_CONFIDENCE_FOR_SHIFT = 0.15f
        const val FOREARM_SHIFT_RATIO = 0.15f
        internal const val CAPTURE_SKIP = -1
        internal const val CAPTURE_STRIDE = -2

        internal fun computeCropSidePx(torsoPxInBmp: Float, wBmp: Int, hBmp: Int): Float {
            val maxSide = (min(wBmp, hBmp) * 0.45f).coerceAtLeast(36f)
            return (torsoPxInBmp * 0.55f).coerceIn(36f, maxSide)
        }

        internal fun computeShiftedWristNorm(
            wrist: com.jumpropeai.ai.LandmarkPoint,
            elbow: com.jumpropeai.ai.LandmarkPoint?,
            effW: Float,
            effH: Float
        ): Pair<Float, Float> {
            var cx = wrist.x
            var cy = wrist.y
            val validElbow = elbow?.takeIf {
                it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() &&
                    it.confidence >= MIN_ELBOW_CONFIDENCE_FOR_SHIFT
            }
            if (validElbow != null) {
                cx += FOREARM_SHIFT_RATIO * (wrist.x - validElbow.x)
                cy += FOREARM_SHIFT_RATIO * (wrist.y - validElbow.y)
            }
            val safeW = max(1f, effW)
            val safeH = max(1f, effH)
            return Pair((cx / safeW).coerceIn(0f, 1f), (cy / safeH).coerceIn(0f, 1f))
        }

        const val AUDIO_SR = 16000
        const val AUDIO_WINDOW_SAMPLES = 32000 // 2.0s matching jgt_referee3_audio_whip.py
        const val AUDIO_N_FFT = 512
        const val AUDIO_HOP = 256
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

        internal fun computeEyeScaleConfidence(torsoPx: Float, frameHeightPx: Float): Float =
            JumpvexNativeBridge.computeEyeScaleConfidence(torsoPx, frameHeightPx)

        /**
         * [AI-21] Guards Eyes strong-override confidence against heavily downsampled pose bitmaps
         * (e.g., 180x320 where a 2-3 px rope handle blurs out when upscaled to 96x96).
         * Preserves full Eyes authority on native >= 360p-short-edge frames while capping blurry
         * low-res pose bitmaps below `miniVarStrongEyesOverrideMinScale` (0.40f).
         */
        internal fun computeResolutionAwareEyeScaleConfidence(
            torsoPx: Float,
            frameHeightPx: Float,
            rawBitmapMinDimPx: Int,
            rawCropSidePx: Float
        ): Float = JumpvexNativeBridge.computeResolutionAwareEyeScaleConfidence(
            torsoPx,
            frameHeightPx,
            rawBitmapMinDimPx,
            rawCropSidePx
        )

        internal fun estimateTorsoPx(
            lSh: com.jumpropeai.ai.LandmarkPoint?,
            rSh: com.jumpropeai.ai.LandmarkPoint?,
            lHip: com.jumpropeai.ai.LandmarkPoint?,
            rHip: com.jumpropeai.ai.LandmarkPoint?,
            effW: Float,
            effH: Float
        ): Float {
            val vLSh = lSh?.takeIf { it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() && it.confidence >= 0.30f }
            val vRSh = rSh?.takeIf { it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() && it.confidence >= 0.30f }
            val vLHip = lHip?.takeIf { it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() && it.confidence >= 0.30f }
            val vRHip = rHip?.takeIf { it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() && it.confidence >= 0.30f }
            val shY = when {
                vLSh != null && vRSh != null -> 0.5f * (vLSh.y + vRSh.y)
                vLSh != null -> vLSh.y
                vRSh != null -> vRSh.y
                else -> effH * 0.25f
            }
            val hipY = when {
                vLHip != null && vRHip != null -> 0.5f * (vLHip.y + vRHip.y)
                vLHip != null -> vLHip.y
                vRHip != null -> vRHip.y
                else -> effH * 0.55f
            }
            val shSpan = if (vLSh != null && vRSh != null) abs(vLSh.x - vRSh.x) else effW * 0.18f
            val minFloor = (effH * (32f / 720f)).coerceAtLeast(8f)
            val raw = max(abs(hipY - shY), shSpan * 1.15f)
            return if (raw.isFinite()) raw.coerceAtLeast(minFloor) else minFloor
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
            outSize: Int,
            rotationDegrees: Int = 0
        ): ByteArray? {
            if (!cx.isFinite() || !cy.isFinite() || !sidePx.isFinite() || sidePx <= 0f) return null
            val w = bmp.width
            val h = bmp.height
            if (w <= 0 || h <= 0 || outSize <= 0) return null
            val half = sidePx * 0.5f
            val x0 = cx - half
            val y0 = cy - half

            val minX = kotlin.math.floor(x0.toDouble()).toInt().coerceIn(0, w - 1)
            val minY = kotlin.math.floor(y0.toDouble()).toInt().coerceIn(0, h - 1)
            val maxX = (kotlin.math.ceil((x0 + sidePx).toDouble()).toInt() + 1).coerceIn(minX + 1, w)
            val maxY = (kotlin.math.ceil((y0 + sidePx).toDouble()).toInt() + 1).coerceIn(minY + 1, h)
            val roiW = maxX - minX
            val roiH = maxY - minY
            if (roiW <= 0 || roiH <= 0) return null

            val roiPixels = IntArray(roiW * roiH)
            try {
                bmp.getPixels(roiPixels, 0, roiW, minX, minY, roiW, roiH)
            } catch (_: Exception) {
                return null
            }

            return JumpvexNativeBridge.cropSquareRgbU8FromArgb(
                roiPixels = roiPixels,
                roiW = roiW,
                roiH = roiH,
                minX = minX,
                minY = minY,
                cx = cx,
                cy = cy,
                sidePx = sidePx,
                outSize = outSize,
                rotationDegrees = rotationDegrees
            )
        }

        internal fun fft512InPlace(re: FloatArray, im: FloatArray) {
            JumpvexNativeBridge.fftRadix2InPlace(re, im)
        }

        internal fun extractAudioSpecsAndConfidence(pcm16k: FloatArray): Pair<List<FloatArray>, Float> {
            var sumSq = 0.0
            var peak = 0f
            var finiteCount = 0
            for (raw in pcm16k) {
                val v = if (raw.isFinite()) raw.coerceIn(-1f, 1f) else 0f
                if (raw.isFinite()) finiteCount++
                val a = abs(v)
                if (a > peak) peak = a
                sumSq += v.toDouble() * v.toDouble()
            }
            if (finiteCount == 0) return Pair(emptyList(), 0f)
            val rms = sqrt(sumSq / pcm16k.size.coerceAtLeast(1)).toFloat()
            if (!rms.isFinite() || !peak.isFinite() || rms < 1e-4f || peak < 1e-3f) {
                return Pair(emptyList(), 0f)
            }
            val crest = peak / max(rms, 1e-5f)
            val audioConf = if (crest.isFinite()) ((crest - 2.0f) / 4.5f).coerceIn(0f, 1f) else 0f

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

        internal fun computeLogMel2Ch(pcm: FloatArray, offset: Int, length: Int): FloatArray {
            val out = FloatArray(2 * AUDIO_N_MELS * AUDIO_SPEC_TIME_BINS)
            JumpvexNativeBridge.computeRef3LogMel2ChInto(pcm, offset, length, out)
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
    const val REFEREE2_V4_ONNX_NAME = "jgt_v13_referee2_v4.onnx"
    const val REFEREE2_ONNX_NAME = "jgt_v13_referee2_v2.onnx"
    val REFEREE2_ONNX_CANDIDATES: Array<String> = arrayOf(REFEREE2_V4_ONNX_NAME, REFEREE2_ONNX_NAME)
    const val REFEREE3_ONNX_NAME = "jgt_v13_referee3.onnx"
    const val MAX_INFER_BATCH = 20

    internal fun resolveReferee2ModelName(isPresent: (String) -> Boolean): String? {
        for (candidate in REFEREE2_ONNX_CANDIDATES) {
            if (isPresent(candidate)) return candidate
        }
        return null
    }

    fun hasAnyModelAsset(context: Context): Boolean {
        val names = arrayOf(REFEREE2_V4_ONNX_NAME, REFEREE2_ONNX_NAME, REFEREE3_ONNX_NAME)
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

    private fun readReferee2ModelBytes(context: Context): Pair<String, ByteArray>? {
        for (candidate in REFEREE2_ONNX_CANDIDATES) {
            val bytes = readOptionalModelBytes(context, candidate)
            if (bytes != null && bytes.isNotEmpty()) {
                return candidate to bytes
            }
        }
        return null
    }

    internal fun inferChunkedProbs(
        totalCrops: Int,
        maxBatch: Int = MAX_INFER_BATCH,
        runChunk: (startIdx: Int, count: Int, dst: FloatArray) -> Int
    ): FloatArray? {
        if (totalCrops <= 0) return null
        val safeBatch = maxBatch.coerceAtLeast(1)
        val allProbs = FloatArray(totalCrops)
        var written = 0
        var start = 0
        while (start < totalCrops) {
            val count = min(safeBatch, totalCrops - start)
            val n = runChunk(start, count, allProbs)
            if (n <= 0) return null
            written += n
            start += count
        }
        return if (written == totalCrops) allProbs else allProbs.copyOf(written)
    }

    fun inferHandleProb(
        context: Context,
        cropsRgbU8: List<ByteArray>,
        intraOpThreads: Int = 2
    ): Float? {
        if (cropsRgbU8.isEmpty()) return null
        val loadedRef2 = readReferee2ModelBytes(context) ?: return null
        val ref2ModelName = loadedRef2.first
        val modelBytes = loadedRef2.second
        return runCatching {
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(intraOpThreads.coerceIn(1, 4))
                setInterOpNumThreads(1)
                setMemoryPatternOptimization(true)
                setCPUArenaAllocator(false)
            }
            opts.use { sessionOpts ->
                env.createSession(modelBytes, sessionOpts).use { session ->
                    val inputTensorName = session.inputNames.firstOrNull() ?: "wrist_crop_rgb01"
                    val totalCrops = cropsRgbU8.size
                    val perCrop = 3 * MiniVarEvidenceCollector.CROP_SIZE * MiniVarEvidenceCollector.CROP_SIZE
                    val chunkCap = min(totalCrops, MAX_INFER_BATCH)
                    val flat = FloatArray(chunkCap * perCrop)
                    val probs = inferChunkedProbs(totalCrops, MAX_INFER_BATCH) { startIdx, count, dst ->
                        for (i in 0 until count) {
                            val src = cropsRgbU8[startIdx + i]
                            val off = i * perCrop
                            val len = min(src.size, perCrop)
                            for (k in 0 until len) {
                                flat[off + k] = (src[k].toInt() and 0xFF) * (1f / 255f)
                            }
                            if (len < perCrop) {
                                java.util.Arrays.fill(flat, off + len, off + perCrop, 0f)
                            }
                        }
                        val shape = longArrayOf(
                            count.toLong(),
                            3L,
                            MiniVarEvidenceCollector.CROP_SIZE.toLong(),
                            MiniVarEvidenceCollector.CROP_SIZE.toLong()
                        )
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(flat, 0, count * perCrop), shape).use { tensor ->
                            session.run(mapOf(inputTensorName to tensor)).use { res ->
                                val outTensor = res[0] as? OnnxTensor ?: return@inferChunkedProbs 0
                                val outBuf = outTensor.floatBuffer ?: return@inferChunkedProbs 0
                                val outCount = min(outBuf.remaining(), count)
                                if (outCount <= 0) return@inferChunkedProbs 0
                                outBuf.get(dst, startIdx, outCount)
                                outCount
                            }
                        }
                    } ?: return@use null

                    val topK = topKMeanProb(probs)
                    if (DevBlackBox.isEnabled && probs.isNotEmpty()) {
                        val trimmed = trimmedMeanProb(probs)
                        var pMin = 1f
                        var pMax = 0f
                        val sb = StringBuilder(probs.size * 6)
                        for (idx in probs.indices) {
                            val v = if (probs[idx].isFinite()) probs[idx].coerceIn(0f, 1f) else -1f
                            if (v >= 0f) {
                                if (v < pMin) pMin = v
                                if (v > pMax) pMax = v
                            }
                            if (idx > 0) sb.append(',')
                            sb.append(String.format(java.util.Locale.US, "%.3f", v))
                        }
                        DevBlackBox.log(
                            pipe = "AI",
                            event = "minivar_eyes_crops",
                            details = mapOf(
                                "model" to ref2ModelName,
                                "count" to probs.size,
                                "min" to pMin,
                                "max" to pMax,
                                "topKMean" to (topK ?: -1f),
                                "trimmedMean" to (trimmed ?: -1f),
                                "probs" to sb.toString()
                            )
                        )
                    }
                    topK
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
                            val trimmed = trimmedMeanProb(probs)
                            if (DevBlackBox.isEnabled && probs.isNotEmpty()) {
                                var pMin = 1f
                                var pMax = 0f
                                val sb = StringBuilder(probs.size * 6)
                                for (idx in probs.indices) {
                                    val v = if (probs[idx].isFinite()) probs[idx].coerceIn(0f, 1f) else -1f
                                    if (v >= 0f) {
                                        if (v < pMin) pMin = v
                                        if (v > pMax) pMax = v
                                    }
                                    if (idx > 0) sb.append(',')
                                    sb.append(String.format(java.util.Locale.US, "%.3f", v))
                                }
                                DevBlackBox.log(
                                    pipe = "AI",
                                    event = "minivar_ears_windows",
                                    details = mapOf(
                                        "count" to probs.size,
                                        "min" to pMin,
                                        "max" to pMax,
                                        "trimmedMean" to (trimmed ?: -1f),
                                        "probs" to sb.toString()
                                    )
                                )
                            }
                            trimmed
                        }
                    }
                }
            }
        }.getOrNull()
    }

    internal fun topKMeanProb(
        values: FloatArray,
        topKFrac: Float = 0.35f,
        minK: Int = 2
    ): Float? = JumpvexNativeBridge.topKMeanProb(values, topKFrac, minK)

    internal fun trimmedMeanProb(values: FloatArray): Float? =
        JumpvexNativeBridge.trimmedMeanProb(values)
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

        val gate = JumpvexNativeBridge.evaluateMiniVarGate(
            poseProb = pPose,
            handleProb = handleProb,
            eyeScaleConfidence = cEyes,
            whipProb = whipProb,
            audioConfidence = cEars,
            globalGateProb = validGate,
            miniVarEnabled = meta.miniVarEnabled,
            ropelessVetoThreshold = meta.miniVarRopelessVetoThreshold,
            minEyeScaleConfidence = meta.miniVarMinEyeScaleConfidence,
            maxEarsForVeto = meta.miniVarMaxEarsForVeto,
            strongEyesOverrideThreshold = meta.miniVarStrongEyesOverrideThreshold,
            strongEyesOverrideMinScale = meta.miniVarStrongEyesOverrideMinScale,
            studioGlobalGateThreshold = meta.studioGlobalGateThreshold,
            strongEyesPositiveShield = meta.miniVarStrongEyesPositiveShield,
            strongEyesPositiveShieldMinScale = meta.miniVarStrongEyesPositiveShieldMinScale,
            strongEyesPositiveShieldMinGate = meta.miniVarStrongEyesPositiveShieldMinGate
        )
        val status = when (gate.statusCode) {
            JumpvexNativeBridge.MINIVAR_STATUS_ROPELESS_VETO -> MiniVarStatus.ROPELESS_VETO
            JumpvexNativeBridge.MINIVAR_STATUS_VERIFIED -> MiniVarStatus.VERIFIED
            else -> MiniVarStatus.POSE_ONLY
        }
        val reason = when (gate.reasonCode) {
            JumpvexNativeBridge.MINIVAR_REASON_DUAL_VETO ->
                "Dual Veto: clip-level gatekeeper and wrist vision confirm non-skipping clip"
            JumpvexNativeBridge.MINIVAR_REASON_GLOBAL_GATE_VETO ->
                "Global Gatekeeper Veto: clip-level motion does not match active jump rope"
            JumpvexNativeBridge.MINIVAR_REASON_EYES_STRONG_OVERRIDE ->
                "Ropeless Veto: strong close-up eyes confirm no handle (overrides audio)"
            JumpvexNativeBridge.MINIVAR_REASON_EYES_EARS_VETO ->
                "Ropeless Veto: no handle visible and no rope whip audio"
            JumpvexNativeBridge.MINIVAR_REASON_EYES_ONLY_VETO ->
                "Ropeless Veto: no rope handle visible at wrists"
            else -> ""
        }
        if (!meta.miniVarEnabled || (!hasEyes && !hasAudibleEars)) {
            if (DevBlackBox.isEnabled) {
                DevBlackBox.log(
                    pipe = "AI",
                    event = "minivar_formula_eval",
                    details = mapOf(
                        "path" to "POSE_ONLY",
                        "status" to status.name,
                        "miniVarEnabled" to meta.miniVarEnabled,
                        "triggerVeto" to gate.ropelessVeto,
                        "pPose" to pPose,
                        "cEyes" to cEyes,
                        "cEars" to cEars,
                        "fused" to gate.fusedFinal,
                        "globalGateProb" to (validGate ?: -1f),
                        "globalGateThr" to meta.studioGlobalGateThreshold,
                        "globalGateVeto" to gate.globalGateVeto,
                        "crops" to cropsSampled,
                        "audioWins" to audioWindowsSampled,
                        "usedCache" to usedCache,
                        "reason" to reason
                    )
                )
            }
            return MiniVarSummary(
                status = status,
                poseProb = pPose,
                handleProb = handleProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f),
                eyeScaleConfidence = cEyes,
                whipProb = whipProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f),
                audioConfidence = cEars,
                fusedProb = gate.fusedFinal,
                activeReferees = gate.activeRefs,
                ropelessVeto = gate.ropelessVeto,
                cropsSampled = cropsSampled,
                audioWindowsSampled = audioWindowsSampled,
                usedCache = usedCache,
                vetoReason = reason,
                globalGateProb = validGate
            )
        }
        val pEyes = if (hasEyes) handleProb!!.coerceIn(0f, 1f) else 0.5f
        val pEars = if (hasAudibleEars) whipProb!!.coerceIn(0f, 1f) else 0.5f
        val activeRefs = gate.activeRefs
        val wPose = gate.wPose
        val wEyes = gate.wEyes
        val wEars = gate.wEars
        val totalW = gate.totalW
        val fused = gate.fusedRaw
        val finalFused = gate.fusedFinal
        val triggerVeto = gate.ropelessVeto
        val eyesClearRopeless = gate.eyesClearRopeless
        val earsAgreeOrUnavailable = gate.earsAgreeOrUnavail
        val strongEyesOverride = gate.strongEyesOverride
        val eyesVeto = gate.eyesVeto
        if (DevBlackBox.isEnabled) {
            DevBlackBox.log(
                pipe = "AI",
                event = "minivar_formula_eval",
                details = mapOf(
                    "path" to "FUSED_PANEL",
                    "status" to status.name,
                    "triggerVeto" to triggerVeto,
                    "pPose" to pPose,
                    "pEyes" to pEyes,
                    "cEyes" to cEyes,
                    "pEars" to pEars,
                    "cEars" to cEars,
                    "wPose" to wPose,
                    "wEyes" to wEyes,
                    "wEars" to wEars,
                    "totalW" to totalW,
                    "fusedRaw" to fused,
                    "fusedFinal" to finalFused,
                    "globalGateProb" to (validGate ?: -1f),
                    "globalGateThr" to meta.studioGlobalGateThreshold,
                    "globalGateVeto" to globalGateVeto,
                    "eyesClearRopeless" to eyesClearRopeless,
                    "earsAgreeOrUnavail" to earsAgreeOrUnavailable,
                    "strongEyesOverride" to strongEyesOverride,
                    "strongEyesPositiveShield" to gate.strongEyesPositiveShield,
                    "eyesVeto" to eyesVeto,
                    "crops" to cropsSampled,
                    "audioWins" to audioWindowsSampled,
                    "usedCache" to usedCache,
                    "reason" to reason
                )
            )
        }
        return MiniVarSummary(
            status = status,
            poseProb = pPose,
            handleProb = if (hasEyes) pEyes else null,
            eyeScaleConfidence = cEyes,
            whipProb = if (hasAudibleEars) pEars else null,
            audioConfidence = cEars,
            fusedProb = finalFused,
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
    private const val CACHE_VERSION = 3
    internal const val ACTIVE_REF2_VERSION = "v4_emov2_5m_fp32_shield015"
    internal const val ACTIVE_CEYES_FORMULA_VERSION = "ceyes_v2_python_parity"

    fun cacheFileForVideo(directory: File, videoFileName: String): File {
        val cleanName = File(videoFileName).name
        val base = cleanName.substringBeforeLast('.').ifBlank { cleanName }
        return File(directory, "$base.jvxvar")
    }

    private fun currentSchemaHex(): String =
        FeatureFrame.CHANNEL_SCHEMA_SHA256_PREFIX.joinToString("") { "%02x".format(it) }

    fun isValidForFingerprint(
        file: File,
        expectedFingerprint: VideoContentFingerprint? = null
    ): Boolean {
        if (!file.isFile || file.length() <= 0L) return false
        return runCatching {
            val map = HashMap<String, String>()
            file.readLines(Charsets.UTF_8).forEach { line ->
                val idx = line.indexOf('=')
                if (idx > 0) {
                    map[line.substring(0, idx).trim()] = line.substring(idx + 1).trim()
                }
            }
            if (map["version"]?.toIntOrNull() != CACHE_VERSION) return@runCatching false
            if (map["schema"] != currentSchemaHex()) return@runCatching false
            if (map["ref2Version"] != ACTIVE_REF2_VERSION) return@runCatching false
            if (map["cEyesFormulaVersion"] != ACTIVE_CEYES_FORMULA_VERSION) return@runCatching false
            val storedFp = VideoContentFingerprint(
                fileSizeBytes = map["fpSize"]?.toLongOrNull() ?: 0L,
                durationMs = map["fpDur"]?.toLongOrNull() ?: 0L,
                sampleHash64 = map["fpHash"]?.toLongOrNull() ?: 0L
            )
            if (expectedFingerprint != null && expectedFingerprint.isPopulated) {
                if (!storedFp.isPopulated || storedFp != expectedFingerprint) {
                    return@runCatching false
                }
            }
            true
        }.getOrDefault(false)
    }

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
                append("ref2Version=").append(ACTIVE_REF2_VERSION).append('\n')
                append("cEyesFormulaVersion=").append(ACTIVE_CEYES_FORMULA_VERSION).append('\n')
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
            val bytes = content.toByteArray(Charsets.UTF_8)
            RandomAccessFile(tmp, "rw").use { raf ->
                raf.setLength(0L)
                raf.write(bytes)
                raf.fd.sync()
            }
            runCatching {
                Files.move(
                    tmp.toPath(),
                    file.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING
                )
            }.onFailure {
                if (!tmp.renameTo(file)) {
                    tmp.copyTo(file, overwrite = true)
                    tmp.delete()
                }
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
            if (map["ref2Version"] != ACTIVE_REF2_VERSION) return@runCatching null
            if (map["cEyesFormulaVersion"] != ACTIVE_CEYES_FORMULA_VERSION) return@runCatching null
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
