package com.jumpropeai.ai.pose

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.media.Image
import android.util.Log
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.LandmarkPoint
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.EnumMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max

/**
 * Unified RTMPose ONNX Pose Provider for v10 Halpe26 RTMPose-t (`rtmpose_t_halpe26.onnx`,
 * 26 keypoints with Rust JNI self-bootstrap PoseRoi + SimCC unprojection, `bgrOrder = false`).
 *
 * - Sole on-device pose engine for both Live Camera (`PoseAnalyzer`) and Video Studio (`VideoJumpAnalyzer`).
 * - Discovers `"rtmpose_t_halpe26.onnx"` across `filesDir/models/`, `assets/models/`, and `assets/`.
 * - Supports Zero-GC `Bitmap`, CameraX `YUV_420_888` `Image`, and `NV21` byte arrays directly into
 *   pre-allocated direct NCHW/ARGB/SimCC buffers.
 * - If weights are absent on device, `isAvailable()` returns `false` with zero exceptions.
 */
class RtmPoseOnnxProvider(
    context: Context?,
    @Suppress("UNUSED_PARAMETER") flipTtaEnabled: Boolean = false,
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
        const val HALPE26_MODEL_FILENAME = "rtmpose_t_halpe26.onnx"
        val MODEL_CANDIDATES: Array<String> = arrayOf(HALPE26_MODEL_FILENAME)

        const val FILES_DIR_REL_PATH = "models/$HALPE26_MODEL_FILENAME"
        const val ASSETS_REL_PATH_PRIMARY = "models/$HALPE26_MODEL_FILENAME"
        const val ASSETS_REL_PATH_FALLBACK = HALPE26_MODEL_FILENAME

        const val NUM_HALPE26_KEYPOINTS = JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS
        const val DEFAULT_INPUT_WIDTH = 192
        const val DEFAULT_INPUT_HEIGHT = 256
        const val DEFAULT_SIMCC_SPLIT_RATIO = 2.0f
        const val DEFAULT_SOFT_ARGMAX_RADIUS = 4
        const val DEFAULT_SOFT_ARGMAX_TEMP = 1.0f
        const val HALPE26_BGR_ORDER = false

        /**
         * Complete 26-keypoint Halpe26 index -> Jumpvex BodyLandmark mapping.
         */
        val HALPE26_TO_BODY_LANDMARK: Array<Pair<Int, BodyLandmark>> = arrayOf(
            JumpvexNativeBridge.HALPE26_NOSE to BodyLandmark.NOSE,
            JumpvexNativeBridge.HALPE26_LEFT_EYE to BodyLandmark.LEFT_EYE,
            JumpvexNativeBridge.HALPE26_RIGHT_EYE to BodyLandmark.RIGHT_EYE,
            JumpvexNativeBridge.HALPE26_LEFT_EAR to BodyLandmark.LEFT_EAR,
            JumpvexNativeBridge.HALPE26_RIGHT_EAR to BodyLandmark.RIGHT_EAR,
            JumpvexNativeBridge.HALPE26_LEFT_SHOULDER to BodyLandmark.LEFT_SHOULDER,
            JumpvexNativeBridge.HALPE26_RIGHT_SHOULDER to BodyLandmark.RIGHT_SHOULDER,
            JumpvexNativeBridge.HALPE26_LEFT_ELBOW to BodyLandmark.LEFT_ELBOW,
            JumpvexNativeBridge.HALPE26_RIGHT_ELBOW to BodyLandmark.RIGHT_ELBOW,
            JumpvexNativeBridge.HALPE26_LEFT_WRIST to BodyLandmark.LEFT_WRIST,
            JumpvexNativeBridge.HALPE26_RIGHT_WRIST to BodyLandmark.RIGHT_WRIST,
            JumpvexNativeBridge.HALPE26_LEFT_HIP to BodyLandmark.LEFT_HIP,
            JumpvexNativeBridge.HALPE26_RIGHT_HIP to BodyLandmark.RIGHT_HIP,
            JumpvexNativeBridge.HALPE26_LEFT_KNEE to BodyLandmark.LEFT_KNEE,
            JumpvexNativeBridge.HALPE26_RIGHT_KNEE to BodyLandmark.RIGHT_KNEE,
            JumpvexNativeBridge.HALPE26_LEFT_ANKLE to BodyLandmark.LEFT_ANKLE,
            JumpvexNativeBridge.HALPE26_RIGHT_ANKLE to BodyLandmark.RIGHT_ANKLE,
            JumpvexNativeBridge.HALPE26_HEAD to BodyLandmark.HEAD,
            JumpvexNativeBridge.HALPE26_NECK to BodyLandmark.NECK,
            JumpvexNativeBridge.HALPE26_HIP_CENTER to BodyLandmark.HIP_CENTER,
            JumpvexNativeBridge.HALPE26_LEFT_BIG_TOE to BodyLandmark.LEFT_BIG_TOE,
            JumpvexNativeBridge.HALPE26_RIGHT_BIG_TOE to BodyLandmark.RIGHT_BIG_TOE,
            JumpvexNativeBridge.HALPE26_LEFT_SMALL_TOE to BodyLandmark.LEFT_SMALL_TOE,
            JumpvexNativeBridge.HALPE26_RIGHT_SMALL_TOE to BodyLandmark.RIGHT_SMALL_TOE,
            JumpvexNativeBridge.HALPE26_LEFT_HEEL to BodyLandmark.LEFT_HEEL,
            JumpvexNativeBridge.HALPE26_RIGHT_HEEL to BodyLandmark.RIGHT_HEEL
        )

        /**
         * Resolves the highest-priority Halpe26 RTMPose model filename given an availability predicate.
         */
        fun resolvePreferredModelName(isPresent: (String) -> Boolean): String? {
            for (candidate in MODEL_CANDIDATES) {
                if (isPresent(candidate)) return candidate
            }
            return null
        }

        /**
         * Lightweight existence probe for `rtmpose_t_halpe26.onnx` without loading ONNX bytes into heap.
         */
        fun hasHalpe26Asset(context: Context?): Boolean {
            if (context == null) return false
            val appCtx = context.applicationContext ?: context
            val filesModel = File(appCtx.filesDir, "models/$HALPE26_MODEL_FILENAME")
            if (filesModel.isFile && filesModel.length() > 1024L) return true
            for (assetPath in arrayOf("models/$HALPE26_MODEL_FILENAME", HALPE26_MODEL_FILENAME)) {
                val exists = runCatching {
                    appCtx.assets.open(assetPath).use { true }
                }.getOrDefault(false)
                if (exists) return true
            }
            return false
        }

        /**
         * Decodes 1D SimCC X and Y logit vectors (`[1, K, numBinsX]`, `[1, K, numBinsY]`)
         * using temperature-scaled local soft-argmax around the peak bin for sub-pixel precision.
         * Delegates pure math to Rust JNI (`JumpvexNativeBridge.decodeSimCcInto`) with exact JVM fallback.
         */
        fun decodeSimCc(
            simccX: FloatArray,
            simccY: FloatArray,
            numKeypoints: Int = NUM_HALPE26_KEYPOINTS,
            numBinsX: Int = (DEFAULT_INPUT_WIDTH * DEFAULT_SIMCC_SPLIT_RATIO).toInt(),
            numBinsY: Int = (DEFAULT_INPUT_HEIGHT * DEFAULT_SIMCC_SPLIT_RATIO).toInt(),
            splitRatio: Float = DEFAULT_SIMCC_SPLIT_RATIO,
            windowRadius: Int = DEFAULT_SOFT_ARGMAX_RADIUS,
            temperature: Float = DEFAULT_SOFT_ARGMAX_TEMP
        ): Array<SimCcKeypoint> {
            val kCount = numKeypoints.coerceAtLeast(0)
            if (kCount == 0) return emptyArray()
            val outXyc = FloatArray(kCount * 3)
            val ok = JumpvexNativeBridge.decodeSimCcInto(
                simccX = simccX,
                simccY = simccY,
                numKeypoints = kCount,
                numBinsX = numBinsX,
                numBinsY = numBinsY,
                splitRatio = splitRatio,
                windowRadius = windowRadius,
                temperature = temperature,
                outXyc = outXyc
            )
            if (!ok) return Array(kCount) { SimCcKeypoint(0f, 0f, 0f) }
            return Array(kCount) { k ->
                val o = k * 3
                SimCcKeypoint(
                    x = outXyc[o],
                    y = outXyc[o + 1],
                    confidence = outXyc[o + 2]
                )
            }
        }

        /**
         * Maps 26 unprojected Halpe26 `[x_px, y_px, conf]` keypoints (already in upright frame
         * pixel space) into a Jumpvex `PoseFrame` for skeleton overlay, JumpDetector, and Ref 2 crops.
         * Raw 26-keypoint coordinates remain preserved separately for lossless Halpe26 feature extraction.
         */
        fun mapHalpe26KeypointsToPoseFrame(
            keypointsXyc78: FloatArray,
            timestampMs: Long,
            imageWidth: Int,
            imageHeight: Int,
            isMirrored: Boolean,
            capabilities: PoseCapabilities,
            inferenceMs: Float = 0f
        ): PoseFrame {
            val map = EnumMap<BodyLandmark, LandmarkPoint>(BodyLandmark::class.java)
            if (keypointsXyc78.size < JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS ||
                imageWidth <= 0 || imageHeight <= 0
            ) {
                return PoseFrame(map, timestampMs, imageWidth, imageHeight, isMirrored, capabilities, false, inferenceMs)
            }
            val wF = imageWidth.toFloat()
            val hF = imageHeight.toFloat()

            fun putPoint(lm: BodyLandmark, rawX: Float, rawY: Float, rawC: Float) {
                if (!rawX.isFinite() || !rawY.isFinite() || !rawC.isFinite() || rawC <= 0f) return
                val px = rawX.coerceIn(-0.2f * wF, 1.2f * wF)
                val py = rawY.coerceIn(-0.2f * hF, 1.2f * hF)
                map[lm] = LandmarkPoint(
                    x = px,
                    y = py,
                    confidence = rawC.coerceIn(0f, 1f),
                    z = 0f,
                    normalizedX = (px / wF).coerceIn(-0.2f, 1.2f),
                    normalizedY = (py / hF).coerceIn(-0.2f, 1.2f),
                    torsoNormalizedZ = 0f
                )
            }

            for ((hIdx, bodyLm) in HALPE26_TO_BODY_LANDMARK) {
                val o = hIdx * 3
                putPoint(bodyLm, keypointsXyc78[o], keypointsXyc78[o + 1], keypointsXyc78[o + 2])
            }

            fun putFootIndex(lm: BodyLandmark, bigIdx: Int, smallIdx: Int) {
                val bo = bigIdx * 3
                val so = smallIdx * 3
                val bx = keypointsXyc78[bo]; val by = keypointsXyc78[bo + 1]; val bc = keypointsXyc78[bo + 2]
                val sx = keypointsXyc78[so]; val sy = keypointsXyc78[so + 1]; val sc = keypointsXyc78[so + 2]
                val hasBig = bx.isFinite() && by.isFinite() && bc.isFinite() && bc > 0f
                val hasSmall = sx.isFinite() && sy.isFinite() && sc.isFinite() && sc > 0f
                when {
                    hasBig && hasSmall -> putPoint(lm, 0.5f * (bx + sx), 0.5f * (by + sy), 0.5f * (bc + sc))
                    hasBig -> putPoint(lm, bx, by, bc)
                    hasSmall -> putPoint(lm, sx, sy, sc)
                }
            }

            putFootIndex(
                BodyLandmark.LEFT_FOOT_INDEX,
                JumpvexNativeBridge.HALPE26_LEFT_BIG_TOE,
                JumpvexNativeBridge.HALPE26_LEFT_SMALL_TOE
            )
            putFootIndex(
                BodyLandmark.RIGHT_FOOT_INDEX,
                JumpvexNativeBridge.HALPE26_RIGHT_BIG_TOE,
                JumpvexNativeBridge.HALPE26_RIGHT_SMALL_TOE
            )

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

    @Volatile
    var loadedModelName: String? = null
        private set

    @Volatile
    var isHalpe26Mode: Boolean = false
        private set

    private var inputShape: LongArray = longArrayOf(
        1L, 3L, DEFAULT_INPUT_HEIGHT.toLong(), DEFAULT_INPUT_WIDTH.toLong()
    )

    // Pre-allocated Zero-GC direct buffers for Halpe26 Rust PoseRoi + SimCC pipeline
    private var poseRoiStateDirect: ByteBuffer? = null
    private var poseRoiOutDirect: ByteBuffer? = null
    private var halpe26XycDirect: ByteBuffer? = null
    private var halpe26NchwDirect: ByteBuffer? = null
    private var halpe26NchwFloatView: FloatBuffer? = null
    private var halpe26SimccXDirect: ByteBuffer? = null
    private var halpe26SimccXFloatView: FloatBuffer? = null
    private var halpe26SimccYDirect: ByteBuffer? = null
    private var halpe26SimccYFloatView: FloatBuffer? = null
    private val singleInputMap: HashMap<String, OnnxTensor> = HashMap(2)
    private var uprightArgbDirect: ByteBuffer? = null
    private var nv21DirectScratch: ByteBuffer? = null
    private var rawArgbScratch: IntArray = IntArray(0)
    private val lastHalpe26KeypointsXyc: FloatArray = FloatArray(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS)
    private var lastHalpe26PresentMask: Int = 0

    override val capabilities: PoseCapabilities
        get() = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = false,
            maxFpsTarget = 60,
            backendName = "RTMPOSE_T_HALPE26_ONNX_SIMCC",
            fallbackReason = if (available) null else loadFailureReason
        )

    init {
        tryInitialize(context)
    }

    fun isAvailable(): Boolean = available && !closed.get() && session != null

    fun unavailabilityReason(): String? = if (isAvailable()) null else loadFailureReason

    /**
     * Copies the most recently decoded 26 Halpe26 `[x, y, conf]` keypoints (78 floats, upright
     * frame pixel coordinates) into caller-owned `dst78` with zero heap allocations.
     *
     * @return 26-bit present mask (`0` if not in Halpe26 mode or no valid keypoints).
     */
    fun copyLastHalpe26Keypoints(dst78: FloatArray): Int {
        if (!isHalpe26Mode || dst78.size < JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS) return 0
        synchronized(sessionLock) {
            System.arraycopy(lastHalpe26KeypointsXyc, 0, dst78, 0, JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS)
            return lastHalpe26PresentMask
        }
    }

    /**
     * Resets the Rust PoseRoi tracker state (e.g., on timeline discontinuity or worker seek).
     */
    fun resetRoiTracker() {
        synchronized(sessionLock) {
            val st = poseRoiStateDirect
            if (st != null) {
                for (off in 0 until JumpvexNativeBridge.POSE_ROI_STATE_BYTES step 4) {
                    st.putInt(off, 0)
                }
            }
            java.util.Arrays.fill(lastHalpe26KeypointsXyc, 0f)
            lastHalpe26PresentMask = 0
        }
    }

    private fun tryInitialize(context: Context?) {
        val discovered = discoverModelBytesWithName(context)
        if (discovered == null || discovered.second.isEmpty()) {
            available = false
            loadFailureReason = "rtmpose_model_not_installed"
            return
        }
        val discoveredName = discovered.first
        val modelBytes = discovered.second
        var ortSession: OrtSession? = null
        try {
            val ortEnv = OrtEnvironment.getEnvironment()
            ortSession = OrtSession.SessionOptions().use { opts ->
                opts.setIntraOpNumThreads(intraOpThreads.coerceIn(1, 4))
                opts.setInterOpNumThreads(1)
                opts.setMemoryPatternOptimization(true)
                opts.setCPUArenaAllocator(true)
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
            var detectedKeypoints = 0
            for (outEntry in ortSession.outputInfo.values) {
                val outShape = (outEntry.info as? TensorInfo)?.shape
                if (outShape != null && outShape.size >= 3) {
                    val kDim = outShape[1].toInt()
                    if (kDim == NUM_HALPE26_KEYPOINTS) {
                        detectedKeypoints = kDim
                        break
                    }
                }
            }
            val halpe26Detected = detectedKeypoints == NUM_HALPE26_KEYPOINTS ||
                discoveredName.equals(HALPE26_MODEL_FILENAME, ignoreCase = true) ||
                discoveredName.contains("halpe26", ignoreCase = true)

            if (!halpe26Detected) {
                runCatching { ortSession.close() }
                available = false
                isHalpe26Mode = false
                loadedModelName = null
                loadFailureReason = "rtmpose_non_halpe26_model_unsupported"
                return
            }

            isHalpe26Mode = true
            loadedModelName = discoveredName
            inputShape = longArrayOf(1L, 3L, inputHeight.toLong(), inputWidth.toLong())

            poseRoiStateDirect = JumpvexNativeBridge.allocatePoseRoiStateDirect()
            poseRoiOutDirect = JumpvexNativeBridge.allocatePoseRoiOutDirect()
            halpe26XycDirect = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_BYTES)
                .order(ByteOrder.LITTLE_ENDIAN)
            halpe26NchwDirect = ByteBuffer.allocateDirect(JumpvexNativeBridge.POSE_ROI_TENSOR_BYTES)
                .order(ByteOrder.LITTLE_ENDIAN)
            val defaultBinsX = (inputWidth * DEFAULT_SIMCC_SPLIT_RATIO).toInt().coerceAtLeast(1)
            val defaultBinsY = (inputHeight * DEFAULT_SIMCC_SPLIT_RATIO).toInt().coerceAtLeast(1)
            halpe26SimccXDirect = ByteBuffer.allocateDirect(NUM_HALPE26_KEYPOINTS * defaultBinsX * 4)
                .order(ByteOrder.LITTLE_ENDIAN)
            halpe26SimccYDirect = ByteBuffer.allocateDirect(NUM_HALPE26_KEYPOINTS * defaultBinsY * 4)
                .order(ByteOrder.LITTLE_ENDIAN)

            env = ortEnv
            session = ortSession
            available = true
            loadFailureReason = null
        } catch (t: Throwable) {
            Log.w(TAG, "RTMPose ONNX init failed ($discoveredName): ${t.javaClass.simpleName}: ${t.message}")
            available = false
            isHalpe26Mode = false
            loadedModelName = null
            loadFailureReason = "rtmpose_init_failed:${t.javaClass.simpleName}"
            runCatching { ortSession?.close() }
            if (session != null && session !== ortSession) {
                runCatching { session?.close() }
            }
            session = null
            env = null
        }
    }

    private fun discoverModelBytesWithName(context: Context?): Pair<String, ByteArray>? {
        val overrideFile = modelFileOverride
        if (overrideFile != null) {
            if (overrideFile.exists() && overrideFile.length() > 0L) {
                val bytes = runCatching { overrideFile.readBytes() }.getOrNull()
                if (bytes != null && bytes.isNotEmpty()) {
                    return overrideFile.name to bytes
                }
            }
            return null
        }
        if (context == null) return null
        val appCtx = context.applicationContext ?: context
        for (fileName in MODEL_CANDIDATES) {
            val filesModel = File(appCtx.filesDir, "models/$fileName")
            if (filesModel.exists() && filesModel.length() > 0L) {
                val bytes = runCatching { filesModel.readBytes() }.getOrNull()
                if (bytes != null && bytes.isNotEmpty()) return fileName to bytes
            }
            for (assetPath in arrayOf("models/$fileName", fileName)) {
                val bytes = runCatching {
                    appCtx.assets.open(assetPath).use { it.readBytes() }
                }.getOrNull()
                if (bytes != null && bytes.isNotEmpty()) return fileName to bytes
            }
        }
        return null
    }

    private fun acquireUprightArgbDirect(effPixels: Int): ByteBuffer {
        val neededBytes = effPixels * 4
        var direct = uprightArgbDirect
        if (direct == null || direct.capacity() < neededBytes) {
            direct = ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.LITTLE_ENDIAN)
            uprightArgbDirect = direct
        }
        return direct
    }

    private fun acquireNv21Direct(neededBytes: Int): ByteBuffer {
        var direct = nv21DirectScratch
        if (direct == null || direct.capacity() < neededBytes) {
            direct = ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.LITTLE_ENDIAN)
            nv21DirectScratch = direct
        }
        return direct
    }

    private fun yuvToArgb(yVal: Int, uVal: Int, vVal: Int): Int {
        val c = (yVal - 16).coerceAtLeast(0)
        val d = uVal - 128
        val e = vVal - 128
        val r = ((298 * c + 409 * e + 128) shr 8).coerceIn(0, 255)
        val g = ((298 * c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
        val b = ((298 * c + 516 * d + 128) shr 8).coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun fillUprightArgbDirect(bitmap: Bitmap, effW: Int, effH: Int, normRot: Int): ByteBuffer? {
        val rawW = bitmap.width
        val rawH = bitmap.height
        if (rawW <= 0 || rawH <= 0 || effW <= 0 || effH <= 0) return null
        val rawPixels = rawW * rawH
        val effPixels = effW * effH
        if (rawPixels != effPixels) return null
        if (rawArgbScratch.size < rawPixels) {
            rawArgbScratch = IntArray(rawPixels)
        }
        bitmap.getPixels(rawArgbScratch, 0, rawW, 0, 0, rawW, rawH)

        val direct = acquireUprightArgbDirect(effPixels)

        if (normRot == 0 && rawW == effW && rawH == effH) {
            direct.clear()
            direct.asIntBuffer().put(rawArgbScratch, 0, effPixels)
            return direct
        }

        for (row in 0 until effH) {
            val rowBase = row * effW
            for (col in 0 until effW) {
                val srcIdx = when (normRot) {
                    90 -> (effW - 1 - col) * rawW + row
                    180 -> (effH - 1 - row) * rawW + (effW - 1 - col)
                    270 -> col * rawW + (effH - 1 - row)
                    else -> rowBase + col
                }
                direct.putInt((rowBase + col) * 4, rawArgbScratch[srcIdx])
            }
        }
        return direct
    }

    private fun fillUprightArgbDirectFromMediaImage(
        mediaImage: Image,
        rawW: Int,
        rawH: Int,
        effW: Int,
        effH: Int,
        normRot: Int
    ): ByteBuffer? {
        if (rawW <= 0 || rawH <= 0 || effW <= 0 || effH <= 0) return null
        if (rawW * rawH != effW * effH) return null
        val planes = mediaImage.planes
        if (planes.size < 3) return null
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRowStride = yPlane.rowStride
        val yPixStride = yPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixStride = vPlane.pixelStride
        val yCap = yBuf.capacity()
        val uCap = uBuf.capacity()
        val vCap = vBuf.capacity()

        val direct = acquireUprightArgbDirect(effW * effH)
        for (row in 0 until effH) {
            val rowBase = row * effW
            for (col in 0 until effW) {
                val srcRow: Int
                val srcCol: Int
                when (normRot) {
                    90 -> {
                        srcRow = effW - 1 - col
                        srcCol = row
                    }
                    180 -> {
                        srcRow = effH - 1 - row
                        srcCol = effW - 1 - col
                    }
                    270 -> {
                        srcRow = col
                        srcCol = effH - 1 - row
                    }
                    else -> {
                        srcRow = row
                        srcCol = col
                    }
                }
                val yIdx = srcRow * yRowStride + srcCol * yPixStride
                val uvRow = srcRow ushr 1
                val uvCol = srcCol ushr 1
                val uIdx = uvRow * uRowStride + uvCol * uPixStride
                val vIdx = uvRow * vRowStride + uvCol * vPixStride
                val yVal = if (yIdx in 0 until yCap) (yBuf.get(yIdx).toInt() and 0xFF) else 16
                val uVal = if (uIdx in 0 until uCap) (uBuf.get(uIdx).toInt() and 0xFF) else 128
                val vVal = if (vIdx in 0 until vCap) (vBuf.get(vIdx).toInt() and 0xFF) else 128
                direct.putInt((rowBase + col) * 4, yuvToArgb(yVal, uVal, vVal))
            }
        }
        return direct
    }

    private fun detectHalpe26Locked(
        ortEnv: OrtEnvironment,
        ortSession: OrtSession,
        frame: FrameInput,
        tsMs: Long,
        t0: Long
    ): PoseFrame {
        val normRot = ((frame.rotationDegrees % 360) + 360) % 360
        val swapDims = normRot == 90 || normRot == 270
        val bmp = frame.bitmap
        val mediaImg = frame.mediaImage
        val nv21 = frame.nv21
        val rawW = when {
            mediaImg != null -> mediaImg.width
            nv21 != null && frame.rawWidth > 0 -> frame.rawWidth
            bmp != null -> bmp.width
            else -> frame.rawWidth
        }
        val rawH = when {
            mediaImg != null -> mediaImg.height
            nv21 != null && frame.rawHeight > 0 -> frame.rawHeight
            bmp != null -> bmp.height
            else -> frame.rawHeight
        }
        val effW = if (swapDims) rawH else rawW
        val effH = if (swapDims) rawW else rawH
        val stateBuf = poseRoiStateDirect
        val roiOutBuf = poseRoiOutDirect
        val xycOutBuf = halpe26XycDirect
        val nchwBuf = halpe26NchwDirect
        if (stateBuf == null || roiOutBuf == null || xycOutBuf == null || nchwBuf == null ||
            rawW <= 0 || rawH <= 0 || effW <= 0 || effH <= 0
        ) {
            lastHalpe26PresentMask = 0
            return PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
        }

        val roiRc = JumpvexNativeBridge.poseRoiUpdateDirect(
            stateDirect = stateBuf,
            keypointsDirect = null,
            hasKeypoints = false,
            frameW = effW,
            frameH = effH,
            outRoiDirect = roiOutBuf
        )
        if (roiRc < 0) {
            lastHalpe26PresentMask = 0
            return PoseFrame(emptyMap(), tsMs, effW, effH, frame.isMirrored, capabilities)
        }
        val roiX = roiOutBuf.getFloat(0)
        val roiY = roiOutBuf.getFloat(4)
        val roiW = roiOutBuf.getFloat(8)
        val roiH = roiOutBuf.getFloat(12)

        val cropOk: Boolean = when {
            mediaImg != null && mediaImg.planes.size >= 3 -> {
                val planes = mediaImg.planes
                val yPlane = planes[0]
                val uPlane = planes[1]
                val vPlane = planes[2]
                val yBuf = yPlane.buffer
                val uBuf = uPlane.buffer
                val vBuf = vPlane.buffer
                if (yBuf.isDirect && uBuf.isDirect && vBuf.isDirect) {
                    JumpvexNativeBridge.poseRoiCropNormalizeYuvDirect(
                        yDirect = yBuf,
                        uDirect = uBuf,
                        vDirect = vBuf,
                        yRowStride = yPlane.rowStride,
                        yPixelStride = yPlane.pixelStride,
                        uRowStride = uPlane.rowStride,
                        uPixelStride = uPlane.pixelStride,
                        vRowStride = vPlane.rowStride,
                        vPixelStride = vPlane.pixelStride,
                        rawW = rawW,
                        rawH = rawH,
                        rotationDegrees = normRot,
                        roiX = roiX,
                        roiY = roiY,
                        roiW = roiW,
                        roiH = roiH,
                        bgrOrder = HALPE26_BGR_ORDER,
                        outNchwDirect = nchwBuf
                    )
                } else {
                    val argbDirect = fillUprightArgbDirectFromMediaImage(mediaImg, rawW, rawH, effW, effH, normRot)
                    argbDirect != null && JumpvexNativeBridge.poseRoiCropNormalizeArgbDirect(
                        argbDirect = argbDirect,
                        frameW = effW,
                        frameH = effH,
                        roiX = roiX,
                        roiY = roiY,
                        roiW = roiW,
                        roiH = roiH,
                        bgrOrder = HALPE26_BGR_ORDER,
                        outNchwDirect = nchwBuf
                    )
                }
            }
            nv21 != null && rawW > 0 && rawH > 0 -> {
                val ySize = rawW * rawH
                val reqBytes = ySize + (ySize ushr 1)
                if (nv21.size >= reqBytes) {
                    val nv21Direct = acquireNv21Direct(reqBytes)
                    nv21Direct.clear()
                    nv21Direct.put(nv21, 0, reqBytes)
                    JumpvexNativeBridge.poseRoiCropNormalizeNv21Direct(
                        nv21Direct = nv21Direct,
                        rawW = rawW,
                        rawH = rawH,
                        rotationDegrees = normRot,
                        roiX = roiX,
                        roiY = roiY,
                        roiW = roiW,
                        roiH = roiH,
                        bgrOrder = HALPE26_BGR_ORDER,
                        outNchwDirect = nchwBuf
                    )
                } else {
                    false
                }
            }
            bmp != null -> {
                val argbDirect = fillUprightArgbDirect(bmp, effW, effH, normRot)
                argbDirect != null && JumpvexNativeBridge.poseRoiCropNormalizeArgbDirect(
                    argbDirect = argbDirect,
                    frameW = effW,
                    frameH = effH,
                    roiX = roiX,
                    roiY = roiY,
                    roiW = roiW,
                    roiH = roiH,
                    bgrOrder = HALPE26_BGR_ORDER,
                    outNchwDirect = nchwBuf
                )
            }
            else -> false
        }
        if (!cropOk) {
            lastHalpe26PresentMask = 0
            return PoseFrame(emptyMap(), tsMs, effW, effH, frame.isMirrored, capabilities)
        }

        nchwBuf.clear()
        val nchwFloatView = halpe26NchwFloatView ?: nchwBuf.asFloatBuffer().also {
            halpe26NchwFloatView = it
        }
        nchwFloatView.clear()
        nchwFloatView.limit(JumpvexNativeBridge.POSE_ROI_TENSOR_FLOATS)

        var numBinsX = 0
        var numBinsY = 0
        var simXBuf: ByteBuffer? = null
        var simYBuf: ByteBuffer? = null

        OnnxTensor.createTensor(ortEnv, nchwFloatView, inputShape).use { inputTensor ->
            singleInputMap[inputName] = inputTensor
            try {
                ortSession.run(singleInputMap).use { results ->
                    if (results.size() < 2) {
                        lastHalpe26PresentMask = 0
                        return PoseFrame(emptyMap(), tsMs, effW, effH, frame.isMirrored, capabilities)
                    }
                    val outXTensor = results[0] as? OnnxTensor
                    val outYTensor = results[1] as? OnnxTensor
                    val xFb = outXTensor?.floatBuffer
                    val yFb = outYTensor?.floatBuffer
                    if (xFb == null || yFb == null) {
                        lastHalpe26PresentMask = 0
                        return PoseFrame(emptyMap(), tsMs, effW, effH, frame.isMirrored, capabilities)
                    }
                    val xLen = xFb.remaining()
                    val yLen = yFb.remaining()
                    numBinsX = xLen / NUM_HALPE26_KEYPOINTS
                    numBinsY = yLen / NUM_HALPE26_KEYPOINTS
                    if (numBinsX <= 0 || numBinsY <= 0) {
                        lastHalpe26PresentMask = 0
                        return PoseFrame(emptyMap(), tsMs, effW, effH, frame.isMirrored, capabilities)
                    }
                    val reqXBytes = xLen * 4
                    val reqYBytes = yLen * 4
                    var sx = halpe26SimccXDirect
                    var sxFloat = halpe26SimccXFloatView
                    if (sx == null || sxFloat == null || sx.capacity() < reqXBytes) {
                        sx = ByteBuffer.allocateDirect(reqXBytes).order(ByteOrder.LITTLE_ENDIAN)
                        halpe26SimccXDirect = sx
                        sxFloat = sx.asFloatBuffer()
                        halpe26SimccXFloatView = sxFloat
                    }
                    var sy = halpe26SimccYDirect
                    var syFloat = halpe26SimccYFloatView
                    if (sy == null || syFloat == null || sy.capacity() < reqYBytes) {
                        sy = ByteBuffer.allocateDirect(reqYBytes).order(ByteOrder.LITTLE_ENDIAN)
                        halpe26SimccYDirect = sy
                        syFloat = sy.asFloatBuffer()
                        halpe26SimccYFloatView = syFloat
                    }
                    sx.clear()
                    sxFloat.clear()
                    sxFloat.put(xFb)
                    sy.clear()
                    syFloat.clear()
                    syFloat.put(yFb)
                    simXBuf = sx
                    simYBuf = sy
                }
            } finally {
                singleInputMap.clear()
            }
        }

        val splitRatio = if (numBinsX == inputWidth * 2) {
            DEFAULT_SIMCC_SPLIT_RATIO
        } else {
            numBinsX.toFloat() / max(inputWidth, 1).toFloat()
        }
        val decodeOk = JumpvexNativeBridge.decodeSimCcHalpe26UnprojectDirect(
            simccXDirect = simXBuf,
            simccYDirect = simYBuf,
            numBinsX = numBinsX,
            numBinsY = numBinsY,
            splitRatio = splitRatio,
            windowRadius = DEFAULT_SOFT_ARGMAX_RADIUS,
            temperature = DEFAULT_SOFT_ARGMAX_TEMP,
            roiX = roiX,
            roiY = roiY,
            roiW = roiW,
            roiH = roiH,
            outXycDirect = xycOutBuf
        )
        if (!decodeOk) {
            lastHalpe26PresentMask = 0
            return PoseFrame(emptyMap(), tsMs, effW, effH, frame.isMirrored, capabilities)
        }

        JumpvexNativeBridge.poseRoiUpdateDirect(
            stateDirect = stateBuf,
            keypointsDirect = xycOutBuf,
            hasKeypoints = true,
            frameW = effW,
            frameH = effH,
            outRoiDirect = roiOutBuf
        )

        var presentMask = 0
        for (k in 0 until NUM_HALPE26_KEYPOINTS) {
            val bOff = k * 12
            val fOff = k * 3
            val kx = xycOutBuf.getFloat(bOff)
            val ky = xycOutBuf.getFloat(bOff + 4)
            val kc = xycOutBuf.getFloat(bOff + 8)
            lastHalpe26KeypointsXyc[fOff] = kx
            lastHalpe26KeypointsXyc[fOff + 1] = ky
            lastHalpe26KeypointsXyc[fOff + 2] = kc
            if (kx.isFinite() && ky.isFinite() && kc.isFinite() && kc > 0f) {
                presentMask = presentMask or (1 shl k)
            }
        }
        lastHalpe26PresentMask = presentMask

        val dtMs = (System.nanoTime() - t0) / 1_000_000f
        return mapHalpe26KeypointsToPoseFrame(
            keypointsXyc78 = lastHalpe26KeypointsXyc,
            timestampMs = tsMs,
            imageWidth = effW,
            imageHeight = effH,
            isMirrored = frame.isMirrored,
            capabilities = capabilities,
            inferenceMs = dtMs
        )
    }

    override fun detect(frame: FrameInput): PoseFrame {
        val tsMs = frame.timestampNs / 1_000_000L
        if (!isAvailable() || (frame.bitmap == null && frame.mediaImage == null && frame.nv21 == null)) {
            return PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
        }
        val t0 = System.nanoTime()
        return synchronized(sessionLock) {
            val ortEnv = env
            val ortSession = session
            if (closed.get() || ortEnv == null || ortSession == null || !isHalpe26Mode) {
                return@synchronized PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
            }
            try {
                detectHalpe26Locked(ortEnv, ortSession, frame, tsMs, t0)
            } catch (t: Throwable) {
                Log.w(TAG, "RTMPose ONNX inference failed: ${t.javaClass.simpleName}: ${t.message}")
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
                poseRoiStateDirect = null
                poseRoiOutDirect = null
                halpe26XycDirect = null
                halpe26NchwDirect = null
                halpe26NchwFloatView = null
                halpe26SimccXDirect = null
                halpe26SimccXFloatView = null
                halpe26SimccYDirect = null
                halpe26SimccYFloatView = null
                singleInputMap.clear()
                uprightArgbDirect = null
                nv21DirectScratch = null
                lastHalpe26PresentMask = 0
            }
        }
    }
}
