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
import com.jumpropeai.video.VideoContentFingerprint
import java.io.File
import java.io.RandomAccessFile
import java.nio.FloatBuffer
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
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
    private val safeSampleStride: Int = sampleStrideFrames.coerceAtLeast(1)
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

        val validLWr = lWr?.takeIf { it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() }
        val validRWr = rWr?.takeIf { it.x.isFinite() && it.y.isFinite() && it.confidence.isFinite() }
        val bestWrist = when {
            validLWr != null && validRWr != null -> if (validLWr.confidence >= validRWr.confidence) validLWr else validRWr
            validLWr != null -> validLWr
            validRWr != null -> validRWr
            else -> null
        } ?: return
        if (!(bestWrist.confidence >= 0.35f)) return

        val effW = max(1, poseFrame.imageWidth).toFloat()
        val effH = max(1, poseFrame.imageHeight).toFloat()
        val torsoPx = estimateTorsoPx(lSh, rSh, lHip, rHip, effW, effH)
        val scaleToBmp = min(wBmp.toFloat() / effW, hBmp.toFloat() / effH).coerceAtLeast(0.25f)
        val sidePx = (torsoPx * scaleToBmp * 0.42f).coerceIn(24f, min(wBmp, hBmp) * 0.45f)
        val scaleConf = computeResolutionAwareEyeScaleConfidence(
            torsoPx = torsoPx,
            frameHeightPx = effH,
            rawBitmapMinDimPx = min(wBmp, hBmp),
            rawCropSidePx = sidePx
        )
        if (!torsoPx.isFinite() || !scaleConf.isFinite()) return

        val shouldCapture: Boolean
        synchronized(lock) {
            observedActiveFrames++
            sumScaleConf += scaleConf
            scaleConfCount++
            shouldCapture = cropsRgbU8.size < maxCrops &&
                (observedActiveFrames == 1 || (observedActiveFrames % safeSampleStride) == 0)
        }
        if (!shouldCapture) return

        val normX = (bestWrist.x / effW).coerceIn(0f, 1f)
        val normY = (bestWrist.y / effH).coerceIn(0f, 1f)
        val (rawX, rawY) = mapUprightNormToRawBitmap(normX, normY, wBmp, hBmp, rotationDegrees)

        val patch = cropSquareRgbU8(
            bmp = unrotatedBmp,
            cx = rawX,
            cy = rawY,
            sidePx = sidePx,
            outSize = CROP_SIZE,
            rotationDegrees = rotationDegrees
        ) ?: return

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

    fun audioWindowCount(): Int = synchronized(lock) { audioSpecs.size }

    companion object {
        const val CROP_SIZE = 96
        const val MAX_WRIST_CROPS = 16
        const val DEFAULT_SAMPLE_STRIDE_FRAMES = 6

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

        internal fun computeEyeScaleConfidence(torsoPx: Float, frameHeightPx: Float): Float {
            if (!torsoPx.isFinite() || !frameHeightPx.isFinite() || frameHeightPx <= 0f || torsoPx <= 0f) {
                return 0f
            }
            // Normalize torso height relative to 720p calibration baseline so 180x320 Heavy VAR
            // downsampled frames preserve identical Wide-Shot Protection thresholds.
            val refScale = (frameHeightPx / 720f).coerceIn(0.25f, 3.0f)
            val normTorsoPx = torsoPx / refScale
            return ((normTorsoPx - 48f) / 140f).coerceIn(0f, 1f)
        }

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
        ): Float {
            val geomConf = computeEyeScaleConfidence(torsoPx, frameHeightPx)
            if (geomConf <= 0f || !rawCropSidePx.isFinite() || rawBitmapMinDimPx <= 0) return 0f
            val cropClarity = (rawCropSidePx / 64f).coerceIn(0.35f, 1.0f)
            val scaled = (geomConf * cropClarity).coerceIn(0f, 1f)
            return if (rawBitmapMinDimPx < 360) min(scaled, 0.36f) else scaled
        }

        internal fun estimateTorsoPx(
            lSh: com.jumpropeai.ai.LandmarkPoint?,
            rSh: com.jumpropeai.ai.LandmarkPoint?,
            lHip: com.jumpropeai.ai.LandmarkPoint?,
            rHip: com.jumpropeai.ai.LandmarkPoint?,
            effW: Float,
            effH: Float
        ): Float {
            val vLSh = lSh?.takeIf { it.x.isFinite() && it.y.isFinite() }
            val vRSh = rSh?.takeIf { it.x.isFinite() && it.y.isFinite() }
            val vLHip = lHip?.takeIf { it.x.isFinite() && it.y.isFinite() }
            val vRHip = rHip?.takeIf { it.x.isFinite() && it.y.isFinite() }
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

            val rot = ((rotationDegrees % 360) + 360) % 360
            val maxRoiX = (roiW - 1).toFloat()
            val maxRoiY = (roiH - 1).toFloat()
            val invOut = 1f / outSize.toFloat()
            val plane = outSize * outSize
            val out = ByteArray(3 * plane)
            for (oy in 0 until outSize) {
                val v = ((oy + 0.5f) * invOut - 0.5f) * sidePx
                val dstRow = oy * outSize
                for (ox in 0 until outSize) {
                    val u = ((ox + 0.5f) * invOut - 0.5f) * sidePx
                    val rawSampleX: Float
                    val rawSampleY: Float
                    when (rot) {
                        90 -> {
                            rawSampleX = cx + v
                            rawSampleY = cy - u
                        }
                        180 -> {
                            rawSampleX = cx - u
                            rawSampleY = cy - v
                        }
                        270 -> {
                            rawSampleX = cx - v
                            rawSampleY = cy + u
                        }
                        else -> {
                            rawSampleX = cx + u
                            rawSampleY = cy + v
                        }
                    }
                    val fx = (rawSampleX - minX).coerceIn(0f, maxRoiX)
                    val fy = (rawSampleY - minY).coerceIn(0f, maxRoiY)
                    val ix0 = fx.toInt()
                    val iy0 = fy.toInt()
                    val ix1 = min(ix0 + 1, roiW - 1)
                    val iy1 = min(iy0 + 1, roiH - 1)
                    val wx = fx - ix0
                    val wy = fy - iy0
                    val w00 = (1f - wx) * (1f - wy)
                    val w10 = wx * (1f - wy)
                    val w01 = (1f - wx) * wy
                    val w11 = wx * wy

                    val row0 = iy0 * roiW
                    val row1 = iy1 * roiW
                    val p00 = roiPixels[row0 + ix0]
                    val p10 = roiPixels[row0 + ix1]
                    val p01 = roiPixels[row1 + ix0]
                    val p11 = roiPixels[row1 + ix1]

                    val r = (((p00 ushr 16) and 0xFF) * w00 + ((p10 ushr 16) and 0xFF) * w10 +
                        ((p01 ushr 16) and 0xFF) * w01 + ((p11 ushr 16) and 0xFF) * w11).roundToInt().coerceIn(0, 255)
                    val g = (((p00 ushr 8) and 0xFF) * w00 + ((p10 ushr 8) and 0xFF) * w10 +
                        ((p01 ushr 8) and 0xFF) * w01 + ((p11 ushr 8) and 0xFF) * w11).roundToInt().coerceIn(0, 255)
                    val b = ((p00 and 0xFF) * w00 + (p10 and 0xFF) * w10 +
                        (p01 and 0xFF) * w01 + (p11 and 0xFF) * w11).roundToInt().coerceIn(0, 255)

                    val idx = dstRow + ox
                    out[idx] = r.toByte()
                    out[plane + idx] = g.toByte()
                    out[2 * plane + idx] = b.toByte()
                }
            }
            return out
        }

        private val HANN_512 = FloatArray(AUDIO_N_FFT) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / (AUDIO_N_FFT - 1)))).toFloat()
        }

        private val FFT_BIT_REV_512 = IntArray(AUDIO_N_FFT) { i ->
            var x = i
            var rev = 0
            for (b in 0 until 9) {
                rev = (rev shl 1) or (x and 1)
                x = x ushr 1
            }
            rev
        }

        private val FFT_COS_512 = FloatArray(AUDIO_N_FFT / 2) { k ->
            cos(2.0 * PI * k / AUDIO_N_FFT).toFloat()
        }

        private val FFT_SIN_512 = FloatArray(AUDIO_N_FFT / 2) { k ->
            (-sin(2.0 * PI * k / AUDIO_N_FFT)).toFloat()
        }

        // 2nd-order Butterworth 60 Hz high-pass filter at 16 kHz (matches scipy.signal.butter(2, 60/8000, 'highpass', output='sos'))
        private const val HPF_B0 = 0.9834772f
        private const val HPF_B1 = -1.9669544f
        private const val HPF_B2 = 0.9834772f
        private const val HPF_A1 = -1.9666814f
        private const val HPF_A2 = 0.9672274f

        // Exact continuous triangular Mel filterbank [AUDIO_N_MELS, AUDIO_N_FFT/2 + 1] matching jgt_referee3_audio_whip.build_mel_filterbank()
        private val MEL_FILTERBANK: Array<FloatArray> = run {
            val nBins = AUDIO_N_FFT / 2 + 1
            val nyq = AUDIO_SR * 0.5
            val melLow = 2595.0 * ln(1.0 + 60.0 / 700.0) / ln(10.0)
            val melHigh = 2595.0 * ln(1.0 + nyq / 700.0) / ln(10.0)
            val hzPts = DoubleArray(AUDIO_N_MELS + 2) { m ->
                val mel = melLow + (melHigh - melLow) * m / (AUDIO_N_MELS + 1)
                700.0 * (10.0.pow(mel / 2595.0) - 1.0)
            }
            Array(AUDIO_N_MELS) { m ->
                val fL = hzPts[m]
                val fC = hzPts[m + 1]
                val fR = hzPts[m + 2]
                val denomL = max(1e-6, fC - fL)
                val denomR = max(1e-6, fR - fC)
                FloatArray(nBins) { k ->
                    val freq = nyq * k / (nBins - 1)
                    val up = (freq - fL) / denomL
                    val down = (fR - freq) / denomR
                    max(0.0, min(up, down)).toFloat()
                }
            }
        }

        internal fun fft512InPlace(re: FloatArray, im: FloatArray) {
            for (i in 0 until AUDIO_N_FFT) {
                val j = FFT_BIT_REV_512[i]
                if (j > i) {
                    val tr = re[i]; re[i] = re[j]; re[j] = tr
                    val ti = im[i]; im[i] = im[j]; im[j] = ti
                }
            }
            var len = 2
            while (len <= AUDIO_N_FFT) {
                val halfLen = len ushr 1
                val step = AUDIO_N_FFT / len
                var i = 0
                while (i < AUDIO_N_FFT) {
                    var twIdx = 0
                    for (j in 0 until halfLen) {
                        val uIdx = i + j
                        val vIdx = uIdx + halfLen
                        val wr = FFT_COS_512[twIdx]
                        val wi = FFT_SIN_512[twIdx]
                        val vr = re[vIdx] * wr - im[vIdx] * wi
                        val vi = re[vIdx] * wi + im[vIdx] * wr
                        val ur = re[uIdx]
                        val ui = im[uIdx]
                        re[uIdx] = ur + vr
                        im[uIdx] = ui + vi
                        re[vIdx] = ur - vr
                        im[vIdx] = ui - vi
                        twIdx += step
                    }
                    i += len
                }
                len = len shl 1
            }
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
            val safeLen = min(length, (pcm.size - offset).coerceAtLeast(0))
            if (safeLen <= 0) return out

            // 1. Apply 2nd-order Butterworth 60 Hz HPF (exact parity with scipy.signal.sosfilt(_HPF_SOS, wav))
            val hpf = FloatArray(safeLen)
            var z1 = 0f
            var z2 = 0f
            for (i in 0 until safeLen) {
                val raw = pcm[offset + i]
                val x = if (raw.isFinite()) raw.coerceIn(-1f, 1f) else 0f
                val y = HPF_B0 * x + z1
                z1 = HPF_B1 * x - HPF_A1 * y + z2
                z2 = HPF_B2 * x - HPF_A2 * y
                hpf[i] = y
            }

            // 2. Full STFT power spectrum + continuous Mel filterbank + log1p(1000 * mel)
            val rawFrames = max(1, (safeLen - AUDIO_N_FFT) / AUDIO_HOP + 1)
            val nBins = AUDIO_N_FFT / 2 + 1
            val rawMel = FloatArray(AUDIO_N_MELS * rawFrames)
            val reBuf = FloatArray(AUDIO_N_FFT)
            val imBuf = FloatArray(AUDIO_N_FFT)
            val powerSpec = FloatArray(nBins)
            val invNfft = 1f / AUDIO_N_FFT.toFloat()

            for (t in 0 until rawFrames) {
                val base = t * AUDIO_HOP
                for (i in 0 until AUDIO_N_FFT) {
                    val s = if (base + i < safeLen) hpf[base + i] else 0f
                    reBuf[i] = s * HANN_512[i]
                    imBuf[i] = 0f
                }
                fft512InPlace(reBuf, imBuf)
                for (k in 0 until nBins) {
                    val r = reBuf[k] * invNfft
                    val im = imBuf[k] * invNfft
                    powerSpec[k] = r * r + im * im
                }
                for (m in 0 until AUDIO_N_MELS) {
                    val fbRow = MEL_FILTERBANK[m]
                    var melPower = 0f
                    for (k in 0 until nBins) {
                        val w = fbRow[k]
                        if (w > 0f) melPower += w * powerSpec[k]
                    }
                    rawMel[m * rawFrames + t] = ln(1f + 1000f * max(0f, melPower))
                }
            }

            // 3. Positive temporal flux on raw STFT grid (before time-axis resize, matching Python)
            val rawFlux = FloatArray(AUDIO_N_MELS * rawFrames)
            for (m in 0 until AUDIO_N_MELS) {
                val mOff = m * rawFrames
                rawFlux[mOff] = 0f
                for (t in 1 until rawFrames) {
                    rawFlux[mOff + t] = max(0f, rawMel[mOff + t] - rawMel[mOff + t - 1])
                }
            }

            // 4. Resize time axis to 64 columns when rawFrames > 64 (full 2.0s window -> 124 to 64 linear interp);
            //    keep neutral 0f trailing padding for short clips (< 1.0s) so short-clip contract is preserved.
            val activeTime = min(AUDIO_SPEC_TIME_BINS, rawFrames)
            val activeCount = AUDIO_N_MELS * activeTime
            val ch0 = FloatArray(activeCount)
            val ch1 = FloatArray(activeCount)
            if (rawFrames > AUDIO_SPEC_TIME_BINS) {
                val scale = (rawFrames - 1).toFloat() / (AUDIO_SPEC_TIME_BINS - 1).toFloat()
                for (m in 0 until AUDIO_N_MELS) {
                    val srcOff = m * rawFrames
                    val dstOff = m * AUDIO_SPEC_TIME_BINS
                    for (t in 0 until AUDIO_SPEC_TIME_BINS) {
                        val pos = t * scale
                        val lo = pos.toInt().coerceIn(0, rawFrames - 1)
                        val hi = (lo + 1).coerceAtMost(rawFrames - 1)
                        val frac = pos - lo
                        val invFrac = 1f - frac
                        ch0[dstOff + t] = rawMel[srcOff + lo] * invFrac + rawMel[srcOff + hi] * frac
                        ch1[dstOff + t] = rawFlux[srcOff + lo] * invFrac + rawFlux[srcOff + hi] * frac
                    }
                }
            } else {
                for (m in 0 until AUDIO_N_MELS) {
                    val off = m * activeTime
                    System.arraycopy(rawMel, off, ch0, off, activeTime)
                    System.arraycopy(rawFlux, off, ch1, off, activeTime)
                }
            }

            // 5. Per-window standardization matching Python `(ch - mean) / (std + 1e-5)`
            var sum0 = 0.0
            var sum1 = 0.0
            for (i in 0 until activeCount) {
                sum0 += ch0[i]
                sum1 += ch1[i]
            }
            val mean0 = (sum0 / activeCount.coerceAtLeast(1)).toFloat()
            val mean1 = (sum1 / activeCount.coerceAtLeast(1)).toFloat()
            var var0 = 0.0
            var var1 = 0.0
            for (i in 0 until activeCount) {
                val d0 = ch0[i] - mean0
                val d1 = ch1[i] - mean1
                var0 += d0 * d0
                var1 += d1 * d1
            }
            val denom0 = sqrt(var0 / activeCount.coerceAtLeast(1)).toFloat() + 1e-5f
            val denom1 = sqrt(var1 / activeCount.coerceAtLeast(1)).toFloat() + 1e-5f

            val plane = AUDIO_N_MELS * AUDIO_SPEC_TIME_BINS
            for (m in 0 until AUDIO_N_MELS) {
                val srcOff = m * activeTime
                val dstOff = m * AUDIO_SPEC_TIME_BINS
                for (t in 0 until activeTime) {
                    val v0 = (ch0[srcOff + t] - mean0) / denom0
                    val v1 = (ch1[srcOff + t] - mean1) / denom1
                    out[dstOff + t] = if (v0.isFinite()) v0 else 0f
                    out[plane + dstOff + t] = if (v1.isFinite()) v1 else 0f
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
    ): Float? {
        val valid = values.filter { it.isFinite() }.map { it.coerceIn(0f, 1f) }.sortedDescending()
        if (valid.isEmpty()) return null
        val frac = if (topKFrac.isFinite()) topKFrac.coerceIn(0.01f, 1f) else 0.35f
        val k = max(1, min(valid.size, max(minK.coerceAtLeast(1), kotlin.math.ceil(valid.size * frac.toDouble()).toInt())))
        var sum = 0.0
        for (i in 0 until k) {
            sum += valid[i]
        }
        return (sum / k.toDouble()).toFloat().coerceIn(0f, 1f)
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
            val earlyStatus = if (globalGateVeto) MiniVarStatus.ROPELESS_VETO else MiniVarStatus.POSE_ONLY
            val earlyFused = if (globalGateVeto) min(pPose, validGate!!) else pPose
            val earlyReason = if (globalGateVeto) {
                "Global Gatekeeper Veto: clip-level motion does not match active jump rope"
            } else {
                ""
            }
            if (DevBlackBox.isEnabled) {
                DevBlackBox.log(
                    pipe = "AI",
                    event = "minivar_formula_eval",
                    details = mapOf(
                        "path" to "POSE_ONLY",
                        "status" to earlyStatus.name,
                        "miniVarEnabled" to meta.miniVarEnabled,
                        "triggerVeto" to globalGateVeto,
                        "pPose" to pPose,
                        "cEyes" to cEyes,
                        "cEars" to cEars,
                        "fused" to earlyFused,
                        "globalGateProb" to (validGate ?: -1f),
                        "globalGateThr" to meta.studioGlobalGateThreshold,
                        "globalGateVeto" to globalGateVeto,
                        "crops" to cropsSampled,
                        "audioWins" to audioWindowsSampled,
                        "usedCache" to usedCache,
                        "reason" to earlyReason
                    )
                )
            }
            return MiniVarSummary(
                status = earlyStatus,
                poseProb = pPose,
                handleProb = handleProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f),
                eyeScaleConfidence = cEyes,
                whipProb = whipProb?.takeIf { it.isFinite() }?.coerceIn(0f, 1f),
                audioConfidence = cEars,
                fusedProb = earlyFused,
                activeReferees = 1,
                ropelessVeto = globalGateVeto,
                cropsSampled = cropsSampled,
                audioWindowsSampled = audioWindowsSampled,
                usedCache = usedCache,
                vetoReason = earlyReason,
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
        val strongEyesPositiveShield = hasEyes &&
            pEyes >= meta.miniVarStrongEyesPositiveShield &&
            cEyes >= meta.miniVarStrongEyesPositiveShieldMinScale &&
            validGate != null &&
            validGate >= meta.miniVarStrongEyesPositiveShieldMinGate
        val effectiveGlobalGateVeto = globalGateVeto && !strongEyesPositiveShield
        val triggerVeto = effectiveGlobalGateVeto || eyesVeto

        val status = if (triggerVeto) MiniVarStatus.ROPELESS_VETO else MiniVarStatus.VERIFIED
        val reason = if (triggerVeto) {
            when {
                effectiveGlobalGateVeto && eyesVeto ->
                    "Dual Veto: clip-level gatekeeper and wrist vision confirm non-skipping clip"
                effectiveGlobalGateVeto ->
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
        val finalFused = if (effectiveGlobalGateVeto) min(fused, validGate!!) else fused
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
    private const val CACHE_VERSION = 2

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
