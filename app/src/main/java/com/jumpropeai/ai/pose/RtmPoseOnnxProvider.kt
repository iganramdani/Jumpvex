package com.jumpropeai.ai.pose

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import java.io.File
import java.nio.FloatBuffer
import java.util.EnumMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * [UI-15] Paket 2 — RTMPose-m ONNX Pose Provider with SimCC Sub-Pixel Decoding and Flip-TTA.
 *
 * - Discovers optional `rtmpose_m.onnx` weights from `filesDir/models/rtmpose_m.onnx`,
 *   `assets/models/rtmpose_m.onnx`, or `assets/rtmpose_m.onnx`.
 * - If weights are absent on device, `isAvailable()` returns `false` with zero exceptions so
 *   `StudioPoseProvider` falls back cleanly to MediaPipe Full.
 * - Pre-allocates NCHW input and pixel buffers for Zero-GC inference loops.
 */
class RtmPoseOnnxProvider(
    context: Context?,
    private val flipTtaEnabled: Boolean = false,
    private val intraOpThreads: Int = 2,
    private val modelFileOverride: File? = null
) : PoseProvider {

    data class SimCcKeypoint(
        val x: Float,
        val y: Float,
        val confidence: Float
    )

    companion object {
        private const val TAG = "RtmPoseOnnxProvider"
        const val MODEL_FILENAME = "rtmpose_m.onnx"
        const val FILES_DIR_REL_PATH = "models/$MODEL_FILENAME"
        const val ASSETS_REL_PATH_PRIMARY = "models/$MODEL_FILENAME"
        const val ASSETS_REL_PATH_FALLBACK = MODEL_FILENAME

        const val NUM_COCO_KEYPOINTS = 17
        const val DEFAULT_INPUT_WIDTH = 192
        const val DEFAULT_INPUT_HEIGHT = 256
        const val DEFAULT_SIMCC_SPLIT_RATIO = 2.0f
        const val DEFAULT_SOFT_ARGMAX_RADIUS = 4
        const val DEFAULT_SOFT_ARGMAX_TEMP = 1.0f

        // ImageNet RGB normalization constants used by MMPose RTMPose-m
        private const val MEAN_R = 123.675f
        private const val MEAN_G = 116.28f
        private const val MEAN_B = 103.53f
        private const val INV_STD_R = 1.0f / 58.395f
        private const val INV_STD_G = 1.0f / 57.12f
        private const val INV_STD_B = 1.0f / 57.375f

        /**
         * Canonical COCO-17 left-right symmetric swap pairs for Horizontal Flip-TTA.
         * Index 0 (nose) is self-symmetric.
         */
        val COCO_FLIP_PAIRS: Array<Pair<Int, Int>> = arrayOf(
            1 to 2,
            3 to 4,
            5 to 6,
            7 to 8,
            9 to 10,
            11 to 12,
            13 to 14,
            15 to 16
        )

        /**
         * COCO-17 keypoint index -> Jumpvex BodyLandmark mapping.
         */
        val COCO_TO_BODY_LANDMARK: Array<Pair<Int, BodyLandmark>> = arrayOf(
            0 to BodyLandmark.NOSE,
            5 to BodyLandmark.LEFT_SHOULDER,
            6 to BodyLandmark.RIGHT_SHOULDER,
            7 to BodyLandmark.LEFT_ELBOW,
            8 to BodyLandmark.RIGHT_ELBOW,
            9 to BodyLandmark.LEFT_WRIST,
            10 to BodyLandmark.RIGHT_WRIST,
            11 to BodyLandmark.LEFT_HIP,
            12 to BodyLandmark.RIGHT_HIP,
            13 to BodyLandmark.LEFT_KNEE,
            14 to BodyLandmark.RIGHT_KNEE,
            15 to BodyLandmark.LEFT_ANKLE,
            16 to BodyLandmark.RIGHT_ANKLE
        )

        private val COCO_SWAP_LUT: IntArray = IntArray(NUM_COCO_KEYPOINTS) { it }.apply {
            for ((a, b) in COCO_FLIP_PAIRS) {
                this[a] = b
                this[b] = a
            }
        }

        private fun sigmoid(x: Float): Float {
            if (!x.isFinite()) return 0f
            val clamped = x.coerceIn(-20f, 20f).toDouble()
            return (1.0 / (1.0 + exp(-clamped))).toFloat()
        }

        /**
         * Decodes 1D SimCC X and Y logit vectors (`[1, K, numBinsX]`, `[1, K, numBinsY]`)
         * using temperature-scaled local soft-argmax around the peak bin for sub-pixel precision.
         */
        fun decodeSimCc(
            simccX: FloatArray,
            simccY: FloatArray,
            numKeypoints: Int = NUM_COCO_KEYPOINTS,
            numBinsX: Int = (DEFAULT_INPUT_WIDTH * DEFAULT_SIMCC_SPLIT_RATIO).toInt(),
            numBinsY: Int = (DEFAULT_INPUT_HEIGHT * DEFAULT_SIMCC_SPLIT_RATIO).toInt(),
            splitRatio: Float = DEFAULT_SIMCC_SPLIT_RATIO,
            windowRadius: Int = DEFAULT_SOFT_ARGMAX_RADIUS,
            temperature: Float = DEFAULT_SOFT_ARGMAX_TEMP
        ): Array<SimCcKeypoint> {
            val kCount = numKeypoints.coerceAtLeast(0)
            if (kCount == 0 || numBinsX <= 0 || numBinsY <= 0 ||
                !splitRatio.isFinite() || splitRatio <= 0f ||
                simccX.size < kCount * numBinsX || simccY.size < kCount * numBinsY
            ) {
                return Array(kCount) { SimCcKeypoint(0f, 0f, 0f) }
            }

            val safeTemp = if (temperature.isFinite() && temperature > 1e-4f) temperature else DEFAULT_SOFT_ARGMAX_TEMP
            val safeRadius = windowRadius.coerceIn(1, 16)
            val invSplit = 1f / splitRatio

            return Array(kCount) { k ->
                val xOff = k * numBinsX
                val yOff = k * numBinsY

                val (peakBinX, maxValX, spanX) = findPeak1D(simccX, xOff, numBinsX)
                val (peakBinY, maxValY, spanY) = findPeak1D(simccY, yOff, numBinsY)

                if (peakBinX < 0 || peakBinY < 0) {
                    SimCcKeypoint(0f, 0f, 0f)
                } else {
                    val subBinX = localSoftArgmax1D(simccX, xOff, numBinsX, peakBinX, maxValX, safeRadius, safeTemp)
                    val subBinY = localSoftArgmax1D(simccY, yOff, numBinsY, peakBinY, maxValY, safeRadius, safeTemp)
                    val xPx = subBinX * invSplit
                    val yPx = subBinY * invSplit
                    val conf = if (spanX < 1e-5f || spanY < 1e-5f) {
                        0f
                    } else {
                        (0.5f * (sigmoid(maxValX) + sigmoid(maxValY))).coerceIn(0f, 1f)
                    }
                    SimCcKeypoint(
                        x = if (xPx.isFinite()) xPx else 0f,
                        y = if (yPx.isFinite()) yPx else 0f,
                        confidence = if (conf.isFinite()) conf else 0f
                    )
                }
            }
        }

        private data class Peak1D(val index: Int, val maxVal: Float, val span: Float)

        private fun findPeak1D(buf: FloatArray, offset: Int, len: Int): Peak1D {
            var bestIdx = -1
            var maxVal = Float.NEGATIVE_INFINITY
            var minVal = Float.POSITIVE_INFINITY
            for (i in 0 until len) {
                val v = buf[offset + i]
                if (!v.isFinite()) continue
                if (v > maxVal) {
                    maxVal = v
                    bestIdx = i
                }
                if (v < minVal) {
                    minVal = v
                }
            }
            val span = if (bestIdx >= 0 && minVal.isFinite()) maxVal - minVal else 0f
            return Peak1D(bestIdx, if (bestIdx >= 0) maxVal else 0f, span)
        }

        private fun localSoftArgmax1D(
            buf: FloatArray,
            offset: Int,
            len: Int,
            peakIdx: Int,
            maxVal: Float,
            radius: Int,
            temperature: Float
        ): Float {
            val lo = (peakIdx - radius).coerceAtLeast(0)
            val hi = (peakIdx + radius).coerceAtMost(len - 1)
            var sumW = 0.0
            var sumPos = 0.0
            val invTemp = 1.0 / temperature.toDouble()
            for (i in lo..hi) {
                val v = buf[offset + i]
                if (!v.isFinite()) continue
                val scaled = ((v - maxVal).toDouble() * invTemp).coerceIn(-40.0, 0.0)
                val w = exp(scaled)
                sumW += w
                sumPos += w * i.toDouble()
            }
            return if (sumW > 1e-12) (sumPos / sumW).toFloat() else peakIdx.toFloat()
        }

        /**
         * Test-Time Horizontal Flip Averaging (Flip-TTA) over SimCC outputs.
         *
         * Decodes both normal and horizontally flipped SimCC logits, un-flips X coordinates,
         * applies COCO-17 left-right channel swapping `(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16)`,
         * and performs confidence-weighted fusion.
         */
        fun decodeSimCcWithFlipTta(
            normalSimccX: FloatArray,
            normalSimccY: FloatArray,
            flippedSimccX: FloatArray,
            flippedSimccY: FloatArray,
            numKeypoints: Int = NUM_COCO_KEYPOINTS,
            numBinsX: Int = (DEFAULT_INPUT_WIDTH * DEFAULT_SIMCC_SPLIT_RATIO).toInt(),
            numBinsY: Int = (DEFAULT_INPUT_HEIGHT * DEFAULT_SIMCC_SPLIT_RATIO).toInt(),
            splitRatio: Float = DEFAULT_SIMCC_SPLIT_RATIO,
            windowRadius: Int = DEFAULT_SOFT_ARGMAX_RADIUS,
            temperature: Float = DEFAULT_SOFT_ARGMAX_TEMP
        ): Array<SimCcKeypoint> {
            val normKps = decodeSimCc(
                simccX = normalSimccX,
                simccY = normalSimccY,
                numKeypoints = numKeypoints,
                numBinsX = numBinsX,
                numBinsY = numBinsY,
                splitRatio = splitRatio,
                windowRadius = windowRadius,
                temperature = temperature
            )
            val flipKps = decodeSimCc(
                simccX = flippedSimccX,
                simccY = flippedSimccY,
                numKeypoints = numKeypoints,
                numBinsX = numBinsX,
                numBinsY = numBinsY,
                splitRatio = splitRatio,
                windowRadius = windowRadius,
                temperature = temperature
            )
            if (normKps.isEmpty()) return normKps

            val safeSplit = if (splitRatio.isFinite() && splitRatio > 0f) splitRatio else DEFAULT_SIMCC_SPLIT_RATIO
            val maxCoordX = (numBinsX - 1).toFloat() / safeSplit

            return Array(normKps.size) { k ->
                val norm = normKps[k]
                val swapIdx = if (k < COCO_SWAP_LUT.size && COCO_SWAP_LUT[k] < flipKps.size) {
                    COCO_SWAP_LUT[k]
                } else {
                    k
                }
                val swapped = flipKps[swapIdx]
                val unflippedX = maxCoordX - swapped.x

                val wNorm = norm.confidence.coerceAtLeast(0f)
                val wFlip = swapped.confidence.coerceAtLeast(0f)
                val wSum = wNorm + wFlip
                if (wSum <= 1e-6f) {
                    SimCcKeypoint(0f, 0f, 0f)
                } else {
                    val fusedX = (wNorm * norm.x + wFlip * unflippedX) / wSum
                    val fusedY = (wNorm * norm.y + wFlip * swapped.y) / wSum
                    val fusedConf = (0.5f * (wNorm + wFlip)).coerceIn(0f, 1f)
                    SimCcKeypoint(
                        x = if (fusedX.isFinite()) fusedX else norm.x,
                        y = if (fusedY.isFinite()) fusedY else norm.y,
                        confidence = fusedConf
                    )
                }
            }
        }

        /**
         * Maps decoded 17 COCO keypoints from model input space (`inputWidth` x `inputHeight`)
         * into a Jumpvex `PoseFrame` in `(imageWidth` x `imageHeight)` pixel & normalized space.
         */
        fun mapCocoKeypointsToPoseFrame(
            keypoints: Array<SimCcKeypoint>,
            timestampMs: Long,
            imageWidth: Int,
            imageHeight: Int,
            isMirrored: Boolean,
            capabilities: PoseCapabilities,
            inputWidth: Int = DEFAULT_INPUT_WIDTH,
            inputHeight: Int = DEFAULT_INPUT_HEIGHT,
            inferenceMs: Float = 0f
        ): PoseFrame {
            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            if (keypoints.size < NUM_COCO_KEYPOINTS || imageWidth <= 0 || imageHeight <= 0) {
                return PoseFrame(map, timestampMs, imageWidth, imageHeight, isMirrored, capabilities, false, inferenceMs)
            }
            val scaleX = imageWidth.toFloat() / max(inputWidth, 1).toFloat()
            val scaleY = imageHeight.toFloat() / max(inputHeight, 1).toFloat()
            val wF = imageWidth.toFloat()
            val hF = imageHeight.toFloat()

            for ((cocoIdx, bodyLm) in COCO_TO_BODY_LANDMARK) {
                val kp = keypoints[cocoIdx]
                if (!kp.x.isFinite() || !kp.y.isFinite() || !kp.confidence.isFinite()) continue
                val px = (kp.x * scaleX).coerceIn(-0.2f * wF, 1.2f * wF)
                val py = (kp.y * scaleY).coerceIn(-0.2f * hF, 1.2f * hF)
                val nx = (px / wF).coerceIn(-0.2f, 1.2f)
                val ny = (py / hF).coerceIn(-0.2f, 1.2f)
                map[bodyLm] = LandmarkPoint(
                    x = px,
                    y = py,
                    confidence = kp.confidence.coerceIn(0f, 1f),
                    z = 0f,
                    normalizedX = nx,
                    normalizedY = ny,
                    torsoNormalizedZ = 0f
                )
            }

            return PoseFrame(
                landmarks = map,
                timestampMs = timestampMs,
                imageWidth = imageWidth,
                imageHeight = imageHeight,
                isMirrored = isMirrored,
                capabilities = capabilities,
                isIdleSkipped = false,
                inferenceMs = inferenceMs
            )
        }
    }

    private val sessionLock = Any()
    private val closed = AtomicBoolean(false)

    @Volatile
    private var env: OrtEnvironment? = null

    @Volatile
    private var session: OrtSession? = null

    @Volatile
    private var inputName: String = "input"

    @Volatile
    private var inputWidth: Int = DEFAULT_INPUT_WIDTH

    @Volatile
    private var inputHeight: Int = DEFAULT_INPUT_HEIGHT

    @Volatile
    private var available: Boolean = false

    @Volatile
    private var loadFailureReason: String? = null

    // Pre-allocated Zero-GC inference scratch buffers
    private var pixelScratch: IntArray = IntArray(0)
    private var nchwNormal: FloatArray = FloatArray(0)
    private var nchwFlipped: FloatArray = FloatArray(0)
    private var inputShape: LongArray = longArrayOf(
        1L, 3L, DEFAULT_INPUT_HEIGHT.toLong(), DEFAULT_INPUT_WIDTH.toLong()
    )
    private var normalOutXScratch: FloatArray = FloatArray(0)
    private var normalOutYScratch: FloatArray = FloatArray(0)
    private var flippedOutXScratch: FloatArray = FloatArray(0)
    private var flippedOutYScratch: FloatArray = FloatArray(0)

    override val capabilities: PoseCapabilities
        get() = PoseCapabilities(
            hasFootTriangle = false,
            hasWorld3D = false,
            maxFpsTarget = 60,
            backendName = if (flipTtaEnabled) "RTMPOSE_M_ONNX_SIMCC_TTA" else "RTMPOSE_M_ONNX_SIMCC",
            fallbackReason = if (available) null else loadFailureReason
        )

    init {
        tryInitialize(context)
    }

    fun isAvailable(): Boolean = available && !closed.get() && session != null

    fun unavailabilityReason(): String? = if (isAvailable()) null else loadFailureReason

    private fun tryInitialize(context: Context?) {
        val modelBytes: ByteArray? = discoverModelBytes(context)
        if (modelBytes == null || modelBytes.isEmpty()) {
            available = false
            loadFailureReason = "rtmpose_model_not_installed"
            return
        }
        var ortSession: OrtSession? = null
        try {
            val ortEnv = OrtEnvironment.getEnvironment()
            ortSession = OrtSession.SessionOptions().use { opts ->
                opts.setIntraOpNumThreads(intraOpThreads.coerceIn(1, 4))
                opts.setInterOpNumThreads(1)
                opts.setMemoryPatternOptimization(true)
                opts.setCPUArenaAllocator(false)
                ortEnv.createSession(modelBytes, opts)
            }
            val firstInput = ortSession.inputInfo.entries.firstOrNull()
            if (firstInput != null) {
                inputName = firstInput.key
                val shape = (firstInput.value.info as? TensorInfo)?.shape
                if (shape != null && shape.size == 4) {
                    val h = shape[2].toInt()
                    val w = shape[3].toInt()
                    if (h in 64..1024 && w in 64..1024) {
                        inputHeight = h
                        inputWidth = w
                    }
                }
            }
            val planeSize = inputWidth * inputHeight
            pixelScratch = IntArray(planeSize)
            nchwNormal = FloatArray(3 * planeSize)
            if (flipTtaEnabled) {
                nchwFlipped = FloatArray(3 * planeSize)
            }
            inputShape = longArrayOf(1L, 3L, inputHeight.toLong(), inputWidth.toLong())
            env = ortEnv
            session = ortSession
            available = true
            loadFailureReason = null
        } catch (t: Throwable) {
            Log.w(TAG, "RTMPose-m ONNX init failed; MediaPipe fallback will be used: ${t.javaClass.simpleName}: ${t.message}")
            available = false
            loadFailureReason = "rtmpose_init_failed:${t.javaClass.simpleName}"
            runCatching { ortSession?.close() }
            if (session != null && session !== ortSession) {
                runCatching { session?.close() }
            }
            session = null
            env = null
        }
    }

    private fun discoverModelBytes(context: Context?): ByteArray? {
        val overrideFile = modelFileOverride
        if (overrideFile != null && overrideFile.exists() && overrideFile.length() > 0L) {
            return runCatching { overrideFile.readBytes() }.getOrNull()
        }
        if (context == null) return null
        val appCtx = context.applicationContext ?: context
        val filesModel = File(appCtx.filesDir, FILES_DIR_REL_PATH)
        if (filesModel.exists() && filesModel.length() > 0L) {
            val bytes = runCatching { filesModel.readBytes() }.getOrNull()
            if (bytes != null && bytes.isNotEmpty()) return bytes
        }
        for (assetPath in arrayOf(ASSETS_REL_PATH_PRIMARY, ASSETS_REL_PATH_FALLBACK)) {
            val bytes = runCatching {
                appCtx.assets.open(assetPath).use { it.readBytes() }
            }.getOrNull()
            if (bytes != null && bytes.isNotEmpty()) return bytes
        }
        return null
    }

    private fun fillNchwBuffers(bitmap: Bitmap, normRot: Int) {
        val w = inputWidth
        val h = inputHeight
        val planeSize = w * h
        val swapDims = normRot == 90 || normRot == 270
        val scaledW = if (swapDims) h else w
        val scaledH = if (swapDims) w else h
        val scaled = if (bitmap.width == scaledW && bitmap.height == scaledH) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, scaledW, scaledH, true)
        }
        try {
            scaled.getPixels(pixelScratch, 0, scaledW, 0, 0, scaledW, scaledH)
        } finally {
            if (scaled !== bitmap) {
                scaled.recycle()
            }
        }

        val gOff = planeSize
        val bOff = 2 * planeSize
        for (row in 0 until h) {
            val rowBase = row * w
            for (col in 0 until w) {
                val srcIdx = when (normRot) {
                    90 -> (w - 1 - col) * scaledW + row
                    180 -> (h - 1 - row) * scaledW + (w - 1 - col)
                    270 -> col * scaledW + (h - 1 - row)
                    else -> rowBase + col
                }
                val p = rowBase + col
                val argb = pixelScratch[srcIdx]
                val r = (((argb ushr 16) and 0xFF).toFloat() - MEAN_R) * INV_STD_R
                val g = (((argb ushr 8) and 0xFF).toFloat() - MEAN_G) * INV_STD_G
                val b = ((argb and 0xFF).toFloat() - MEAN_B) * INV_STD_B
                nchwNormal[p] = r
                nchwNormal[gOff + p] = g
                nchwNormal[bOff + p] = b
                if (flipTtaEnabled) {
                    val fp = rowBase + (w - 1 - col)
                    nchwFlipped[fp] = r
                    nchwFlipped[gOff + fp] = g
                    nchwFlipped[bOff + fp] = b
                }
            }
        }
    }

    private fun runSimCcInference(
        ortEnv: OrtEnvironment,
        ortSession: OrtSession,
        nchwData: FloatArray,
        isFlipped: Boolean
    ): Pair<FloatArray, FloatArray>? {
        return OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(nchwData), inputShape).use { inputTensor ->
            ortSession.run(mapOf(inputName to inputTensor)).use { results ->
                if (results.size() < 2) return null
                val outXTensor = results[0] as? OnnxTensor ?: return null
                val outYTensor = results[1] as? OnnxTensor ?: return null
                val xBuf = outXTensor.floatBuffer
                val yBuf = outYTensor.floatBuffer
                val xLen = xBuf.remaining()
                val yLen = yBuf.remaining()
                if (xLen <= 0 || yLen <= 0) return null
                val xArr: FloatArray
                val yArr: FloatArray
                if (isFlipped) {
                    if (flippedOutXScratch.size != xLen) flippedOutXScratch = FloatArray(xLen)
                    if (flippedOutYScratch.size != yLen) flippedOutYScratch = FloatArray(yLen)
                    xArr = flippedOutXScratch
                    yArr = flippedOutYScratch
                } else {
                    if (normalOutXScratch.size != xLen) normalOutXScratch = FloatArray(xLen)
                    if (normalOutYScratch.size != yLen) normalOutYScratch = FloatArray(yLen)
                    xArr = normalOutXScratch
                    yArr = normalOutYScratch
                }
                xBuf.get(xArr, 0, xLen)
                yBuf.get(yArr, 0, yLen)
                xArr to yArr
            }
        }
    }

    override fun detect(frame: FrameInput): PoseFrame {
        val tsMs = frame.timestampNs / 1_000_000L
        val bmp = frame.bitmap
        if (!isAvailable() || bmp == null) {
            return PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
        }
        val t0 = System.nanoTime()
        return synchronized(sessionLock) {
            val ortEnv = env
            val ortSession = session
            if (closed.get() || ortEnv == null || ortSession == null) {
                return@synchronized PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
            }
            try {
                val normRot = ((frame.rotationDegrees % 360) + 360) % 360
                fillNchwBuffers(bmp, normRot)
                val normPair = runSimCcInference(ortEnv, ortSession, nchwNormal, isFlipped = false)
                    ?: return@synchronized PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
                val numBinsX = normPair.first.size / NUM_COCO_KEYPOINTS
                val numBinsY = normPair.second.size / NUM_COCO_KEYPOINTS
                if (numBinsX <= 0 || numBinsY <= 0) {
                    return@synchronized PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
                }
                val splitRatio = numBinsX.toFloat() / max(inputWidth, 1).toFloat()

                val keypoints = if (flipTtaEnabled) {
                    val flipPair = runSimCcInference(ortEnv, ortSession, nchwFlipped, isFlipped = true)
                    if (flipPair != null &&
                        flipPair.first.size == normPair.first.size &&
                        flipPair.second.size == normPair.second.size
                    ) {
                        decodeSimCcWithFlipTta(
                            normalSimccX = normPair.first,
                            normalSimccY = normPair.second,
                            flippedSimccX = flipPair.first,
                            flippedSimccY = flipPair.second,
                            numKeypoints = NUM_COCO_KEYPOINTS,
                            numBinsX = numBinsX,
                            numBinsY = numBinsY,
                            splitRatio = splitRatio
                        )
                    } else {
                        decodeSimCc(
                            simccX = normPair.first,
                            simccY = normPair.second,
                            numKeypoints = NUM_COCO_KEYPOINTS,
                            numBinsX = numBinsX,
                            numBinsY = numBinsY,
                            splitRatio = splitRatio
                        )
                    }
                } else {
                    decodeSimCc(
                        simccX = normPair.first,
                        simccY = normPair.second,
                        numKeypoints = NUM_COCO_KEYPOINTS,
                        numBinsX = numBinsX,
                        numBinsY = numBinsY,
                        splitRatio = splitRatio
                    )
                }

                val dtMs = (System.nanoTime() - t0) / 1_000_000f
                mapCocoKeypointsToPoseFrame(
                    keypoints = keypoints,
                    timestampMs = tsMs,
                    imageWidth = frame.width,
                    imageHeight = frame.height,
                    isMirrored = frame.isMirrored,
                    capabilities = capabilities,
                    inputWidth = inputWidth,
                    inputHeight = inputHeight,
                    inferenceMs = dtMs
                )
            } catch (t: Throwable) {
                Log.w(TAG, "RTMPose-m inference failed: ${t.javaClass.simpleName}: ${t.message}")
                PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
            }
        }
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            synchronized(sessionLock) {
                available = false
                runCatching { session?.close() }
                session = null
                env = null
            }
        }
    }
}
